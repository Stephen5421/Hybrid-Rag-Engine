import argparse
import json
from pathlib import Path
import re
import sys
import pymupdf

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from corpus_config import (
    CHUNKS_PATH,
    MANIFEST_PATH,
    PDF_DIR,
    infer_domain_metadata,
)


def clean_text(raw_text: str) -> str:
  """Clean OCR artifacts from multi-column historical scans."""
  text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", raw_text)
  text = re.sub(r"[ \t]+", " ", text)
  text = re.sub(r"\n{3,}", "\n\n", text)
  return text.strip()


def recursive_split(
    text: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
  """Split text recursively by semantic boundaries and merge with overlap."""
  text = text.strip()
  if not text:
    return []
  if len(text) <= chunk_size:
    return [text]

  chosen_sep = ""
  for sep in separators:
    if sep in text:
      chosen_sep = sep
      break

  if chosen_sep:
    raw_pieces = text.split(chosen_sep)
    pieces = [
        p + chosen_sep if i < len(raw_pieces) - 1 else p
        for i, p in enumerate(raw_pieces)
        if p.strip()
    ]
  else:
    pieces = [
        text[i : i + chunk_size] for i in range(0, len(text), chunk_size)
    ]

  fine_pieces: list[str] = []
  next_seps = (
      separators[separators.index(chosen_sep) + 1 :] if chosen_sep else ()
  )

  for piece in pieces:
    if len(piece) > chunk_size and next_seps:
      fine_pieces.extend(
          recursive_split(piece, chunk_size, chunk_overlap, next_seps)
      )
    elif len(piece) > chunk_size:
      step = max(1, chunk_size - chunk_overlap)
      for i in range(0, len(piece), step):
        fine_pieces.append(piece[i : i + chunk_size])
    else:
      fine_pieces.append(piece)

  chunks: list[str] = []
  current_parts: list[str] = []
  current_len = 0

  for piece in fine_pieces:
    piece_len = len(piece)
    if current_len + piece_len > chunk_size and current_parts:
      chunk_text = "".join(current_parts).strip()
      if chunk_text:
        chunks.append(chunk_text)

      overlap_parts: list[str] = []
      overlap_len = 0
      for prev in reversed(current_parts):
        if overlap_len + len(prev) <= chunk_overlap:
          overlap_parts.insert(0, prev)
          overlap_len += len(prev)
        else:
          break

      current_parts = overlap_parts
      current_len = overlap_len

    current_parts.append(piece)
    current_len += piece_len

  if current_parts:
    chunk_text = "".join(current_parts).strip()
    if chunk_text:
      chunks.append(chunk_text)

  return chunks


def _parse_single_pdf(
    pdf_path: Path,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    min_page_chars: int = 80,
) -> list[dict]:
  """Extract and chunk a single PDF with inferred domain metadata."""
  domain_meta = infer_domain_metadata(pdf_path.name)
  pdf_chunks: list[dict] = []
  skipped_pages = 0

  with pymupdf.open(pdf_path) as doc:
    total_pages = len(doc)
    print(
        f"\nReading '{pdf_path.name}' ({total_pages} pages,"
        f" domain={domain_meta['domain']})..."
    )

    for page_idx, page in enumerate(doc):
      page_num = page_idx + 1
      if page_num % 250 == 0:
        print(f"  ...parsed {page_num}/{total_pages} pages")

      cleaned = clean_text(page.get_text("text"))
      if len(cleaned) < min_page_chars:
        skipped_pages += 1
        continue

      page_chunks = recursive_split(
          cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap
      )

      for chunk_idx, text in enumerate(page_chunks):
        pdf_chunks.append({
            "chunk_id": f"{pdf_path.stem}_p{page_num}_c{chunk_idx}",
            "text": text,
            "metadata": {
                "source_file": pdf_path.name,
                "page_number": page_num,
                "chunk_index": chunk_idx,
                "char_count": len(text),
                **domain_meta,
            },
        })

  print(
      f"Finished '{pdf_path.name}': {total_pages} pages "
      f"({skipped_pages} blank/plate pages skipped) -> {len(pdf_chunks)} chunks."
  )
  return pdf_chunks


def ingest_pdfs(
    pdf_dir: Path = PDF_DIR,
    output_path: Path = CHUNKS_PATH,
    manifest_path: Path = MANIFEST_PATH,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    min_page_chars: int = 80,
    force_rebuild: bool = False,
) -> list[dict]:
  """Incrementally parse new or modified PDFs and tag chunks with domain metadata."""
  pdf_files = sorted(pdf_dir.glob("*.pdf"))
  if not pdf_files:
    raise FileNotFoundError(
        f"No PDF files found in {pdf_dir}. Add your PDFs first."
    )

  existing_by_file: dict[str, list[dict]] = {}
  if not force_rebuild and output_path.exists():
    existing_chunks = json.loads(output_path.read_text(encoding="utf-8"))
    for chunk in existing_chunks:
      src = chunk["metadata"]["source_file"]
      existing_by_file.setdefault(src, []).append(chunk)

  manifest: dict[str, dict] = {}
  if not force_rebuild and manifest_path.exists():
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

  all_chunks: list[dict] = []
  new_manifest: dict[str, dict] = {}
  changed = force_rebuild or not manifest_path.exists()

  for pdf_path in pdf_files:
    stat = pdf_path.stat()
    domain_meta = infer_domain_metadata(pdf_path.name)
    prev_entry = manifest.get(pdf_path.name)
    existing_file_chunks = existing_by_file.get(pdf_path.name)

    is_unchanged = (
        prev_entry is not None
        and prev_entry.get("size") == stat.st_size
        and prev_entry.get("mtime_ns") == stat.st_mtime_ns
        and prev_entry.get("domain") == domain_meta["domain"]
        and existing_file_chunks is not None
    )
    # Bootstrap existing processed_chunks.json once without re-parsing old PDFs.
    is_bootstrap = (
        not manifest
        and not force_rebuild
        and existing_file_chunks is not None
        and len(existing_file_chunks) > 0
    )

    if is_unchanged or is_bootstrap:
      for chunk in existing_file_chunks:
        for k, v in domain_meta.items():
          if chunk["metadata"].get(k) != v:
            chunk["metadata"][k] = v
            changed = True
      file_chunks = existing_file_chunks
      status_label = "bootstrapped" if is_bootstrap else "cached"
      print(
          f"Skipping '{pdf_path.name}' ({status_label}:"
          f" {len(file_chunks)} chunks, domain={domain_meta['domain']})."
      )
    else:
      file_chunks = _parse_single_pdf(
          pdf_path,
          chunk_size=chunk_size,
          chunk_overlap=chunk_overlap,
          min_page_chars=min_page_chars,
      )
      changed = True

    all_chunks.extend(file_chunks)
    new_manifest[pdf_path.name] = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "domain": domain_meta["domain"],
        "chunk_count": len(file_chunks),
    }

  current_names = {p.name for p in pdf_files}
  if set(existing_by_file.keys()) - current_names:
    changed = True

  if changed or not output_path.exists():
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest_path.write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {len(all_chunks)} total chunks to:\n{output_path}")
  else:
    print(f"\nNo PDF changes detected. Total chunks: {len(all_chunks)}")

  return all_chunks


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Incremental PDF chunker")
  parser.add_argument(
      "--force",
      action="store_true",
      help="Force full re-parse of all PDFs in data/raw_pdfs",
  )
  args = parser.parse_args()
  ingest_pdfs(force_rebuild=args.force)
