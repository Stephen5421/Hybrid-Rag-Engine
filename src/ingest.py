import json
from pathlib import Path
import re
import pymupdf

PROJECT_ROOT = Path(r"C:\Users\steph\Desktop\Interview Practice Projects\RAG")
PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed_chunks.json"


def clean_text(raw_text: str) -> str:
  """Clean OCR artifacts from multi-column historical scans."""
  # 1. Rejoin words hyphenated across line breaks (e.g., "govern-\nment" -> "government")
  text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", raw_text)
  # 2. Collapse multiple spaces/tabs on the same line
  text = re.sub(r"[ \t]+", " ", text)
  # 3. Normalize excessive newlines while keeping paragraph breaks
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


def ingest_pdfs(
    pdf_dir: Path = PDF_DIR,
    output_path: Path = OUTPUT_PATH,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    min_page_chars: int = 80,
) -> list[dict]:
  """Extract text page-by-page from Britannica PDFs and save structured chunks."""
  pdf_files = sorted(pdf_dir.glob("*.pdf"))
  if not pdf_files:
    raise FileNotFoundError(
        f"No PDF files found in {pdf_dir}. Add your Britannica PDFs first."
    )

  all_chunks: list[dict] = []

  for pdf_path in pdf_files:
    skipped_pages = 0
    with pymupdf.open(pdf_path) as doc:
      total_pages = len(doc)
      print(f"\nReading '{pdf_path.name}' ({total_pages} pages)...")

      for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        if page_num % 250 == 0:
          print(f"  ...parsed {page_num}/{total_pages} pages")

        cleaned = clean_text(page.get_text("text"))

        # Skip blank pages, cover sheets, and full-page plates with minimal OCR text
        if len(cleaned) < min_page_chars:
          skipped_pages += 1
          continue

        page_chunks = recursive_split(
            cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        for chunk_idx, text in enumerate(page_chunks):
          all_chunks.append({
              "chunk_id": f"{pdf_path.stem}_p{page_num}_c{chunk_idx}",
              "text": text,
              "metadata": {
                  "source_file": pdf_path.name,
                  "page_number": page_num,
                  "chunk_index": chunk_idx,
                  "char_count": len(text),
              },
          })

    print(
        f"Finished '{pdf_path.name}': {total_pages} pages "
        f"({skipped_pages} blank/plate pages skipped)."
    )

  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(
      json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  print(f"\nSaved {len(all_chunks)} total chunks to:\n{output_path}")
  return all_chunks


if __name__ == "__main__":
  ingest_pdfs()