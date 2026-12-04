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
    PDF_DIR,
    STAGE2_CHILDREN_PATH,
    STAGE2_PARENTS_PATH,
    infer_domain_metadata,
)
from ingest import clean_text, recursive_split


def _extract_zoology_sections(
    page: pymupdf.Page, page_num: int
) -> list[tuple[str, str]]:
  """Group DK Animal Encyclopedia page blocks by >=13pt species/topic headings."""
  page_dict = page.get_text("dict")
  sections: list[tuple[str, list[str]]] = []
  current_title = f"Zoology Page {page_num}"
  current_parts: list[str] = []

  for block in page_dict.get("blocks", []):
    if block.get("type") != 0:
      continue
    y0 = block["bbox"][1]
    block_lines: list[str] = []
    max_size = 0.0
    for line in block.get("lines", []):
      spans = [s for s in line.get("spans", []) if s["text"].strip()]
      if not spans:
        continue
      line_text = "".join(s["text"] for s in spans).strip()
      if not line_text:
        continue
      block_lines.append(line_text)
      max_size = max(max_size, max(s["size"] for s in spans))

    if not block_lines:
      continue

    block_text = clean_text("\n".join(block_lines))
    if not block_text or "vetbooks.ir" in block_text.lower():
      continue
    # Skip tiny top running headers like "CATS 207" or standalone page numbers
    if y0 < 35 and (len(block_text) < 35 or block_text.isdigit()):
      continue

    # Major species or section heading (>= 13pt)
    if max_size >= 13.0 and len(block_text) <= 120:
      if current_parts:
        sections.append((current_title, current_parts))
      # Flatten multi-line title e.g. "Panthera leo\nLion" -> "Lion (Panthera leo)"
      title_lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
      if len(title_lines) == 2 and not title_lines[1].isupper():
        current_title = f"{title_lines[1]} ({title_lines[0]})"
      else:
        current_title = " — ".join(title_lines)
      current_parts = [block_text]
    else:
      current_parts.append(block_text)

  if current_parts:
    sections.append((current_title, current_parts))

  return [
      (title, clean_text("\n\n".join(parts)))
      for title, parts in sections
      if parts
  ]


def _extract_astronomy_entries(
    page: pymupdf.Page, page_num: int
) -> list[tuple[str, str]]:
  """Segment A-Z Astronomy Encyclopedia pages at bold >=8pt entry headwords."""
  page_dict = page.get_text("dict")
  entries: list[tuple[str, list[str]]] = []
  current_headword = f"Astronomy Page {page_num}"
  current_lines: list[str] = []

  for block in page_dict.get("blocks", []):
    if block.get("type") != 0:
      continue
    for line_idx, line in enumerate(block.get("lines", [])):
      spans = [s for s in line.get("spans", []) if s["text"].strip()]
      if not spans:
        continue

      line_text = "".join(s["text"] for s in spans).strip()
      if not line_text:
        continue

      first = spans[0]
      first_txt = first["text"].strip()
      first_bold = bool(first["flags"] & 16)
      first_size = first["size"]

      # Skip 18pt single-letter alphabet headers ("A", "D") and bare page numbers
      if (first_size >= 16.0 and len(line_text) <= 3) or line_text.isdigit():
        continue

      # Headword: starts a block with >=8pt bold span (not 6.4pt ALL-CAPS cross-ref)
      is_headword = (
          line_idx == 0
          and first_bold
          and first_size >= 8.0
          and len(first_txt) >= 2
          and not re.fullmatch(r"[A-Z\s]{1,2}", first_txt)
      )

      if is_headword:
        if current_lines:
          entries.append((current_headword, current_lines))
        current_headword = first_txt.rstrip(".,:;")
        current_lines = [line_text]
      else:
        current_lines.append(line_text)

  if current_lines:
    entries.append((current_headword, current_lines))

  # Merge very short adjacent entries (e.g., cross-ref stubs) up to ~1200 chars
  grouped: list[tuple[str, str]] = []
  buf_heads: list[str] = []
  buf_texts: list[str] = []
  buf_len = 0

  for head, lines in entries:
    body = clean_text("\n".join(lines))
    if not body:
      continue
    if buf_texts and buf_len + len(body) > 1200:
      grouped.append(
          (" · ".join(dict.fromkeys(buf_heads)), "\n\n".join(buf_texts))
      )
      buf_heads, buf_texts, buf_len = [], [], 0
    buf_heads.append(head)
    buf_texts.append(body)
    buf_len += len(body)

  if buf_texts:
    grouped.append(
        (" · ".join(dict.fromkeys(buf_heads)), "\n\n".join(buf_texts))
    )
  return grouped


def _extract_generic_sections(
    page: pymupdf.Page, page_num: int
) -> list[tuple[str, str]]:
  cleaned = clean_text(page.get_text("text"))
  if not cleaned:
    return []
  return [(f"Page {page_num}", cleaned)]


def build_stage2_chunks(
    pdf_dir: Path = PDF_DIR,
    parents_path: Path = STAGE2_PARENTS_PATH,
    children_path: Path = STAGE2_CHILDREN_PATH,
    domains: tuple[str, ...] = ("zoology", "astronomy"),
    parent_size: int = 1400,
    parent_overlap: int = 150,
    child_size: int = 450,
    child_overlap: int = 80,
    min_page_chars: int = 80,
) -> tuple[list[dict], list[dict]]:
  """Build structure-aware parent chunks and contextual child chunks."""
  pdf_files = sorted(pdf_dir.glob("*.pdf"))
  parents: list[dict] = []
  children: list[dict] = []

  for pdf_path in pdf_files:
    domain_meta = infer_domain_metadata(pdf_path.name)
    domain = domain_meta["domain"]
    if domain not in domains:
      print(f"Skipping '{pdf_path.name}' (domain={domain} not in {domains}).")
      continue

    pdf_parents = 0
    pdf_children = 0
    skipped_pages = 0

    with pymupdf.open(pdf_path) as doc:
      total_pages = len(doc)
      print(
          f"\nStructure-parsing '{pdf_path.name}' ({total_pages} pages,"
          f" domain={domain})..."
      )

      for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        raw_len = len(clean_text(page.get_text("text")))
        if raw_len < min_page_chars:
          skipped_pages += 1
          continue

        if domain == "zoology":
          raw_sections = _extract_zoology_sections(page, page_num)
        elif domain == "astronomy":
          raw_sections = _extract_astronomy_entries(page, page_num)
        else:
          raw_sections = _extract_generic_sections(page, page_num)

        parent_idx = 0
        for sec_title, sec_text in raw_sections:
          if len(sec_text.strip()) < 40:
            continue

          parent_pieces = recursive_split(
              sec_text, chunk_size=parent_size, chunk_overlap=parent_overlap
          )
          for p_text in parent_pieces:
            parent_id = f"{pdf_path.stem}_s2_p{page_num}_par{parent_idx}"
            parent_idx += 1
            parent_meta = {
                "source_file": pdf_path.name,
                "page_number": page_num,
                "section_title": sec_title[:120],
                "char_count": len(p_text),
                **domain_meta,
            }
            parents.append({
                "parent_id": parent_id,
                "text": p_text,
                "metadata": parent_meta,
            })
            pdf_parents += 1

            child_pieces = recursive_split(
                p_text, chunk_size=child_size, chunk_overlap=child_overlap
            )
            prefix = (
                f"[{domain_meta['domain_label']} | {sec_title[:80]} |"
                f" p.{page_num}]\n"
            )
            for c_idx, c_text in enumerate(child_pieces):
              contextual_text = prefix + c_text
              children.append({
                  "chunk_id": f"{parent_id}_c{c_idx}",
                  "text": contextual_text,
                  "metadata": {
                      "parent_id": parent_id,
                      "source_file": pdf_path.name,
                      "page_number": page_num,
                      "chunk_index": c_idx,
                      "section_title": sec_title[:120],
                      "char_count": len(contextual_text),
                      **domain_meta,
                  },
              })
              pdf_children += 1

    print(
        f"Finished '{pdf_path.name}': {skipped_pages} blank/plate pages skipped"
        f" -> {pdf_parents} parent sections, {pdf_children} contextual child"
        " chunks."
    )

  parents_path.parent.mkdir(parents=True, exist_ok=True)
  parents_path.write_text(
      json.dumps(parents, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  children_path.write_text(
      json.dumps(children, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  print(
      f"\nSaved {len(parents)} parents -> {parents_path}\nSaved"
      f" {len(children)} children -> {children_path}"
  )
  return parents, children


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Stage 2 structure-aware parent-child chunker"
  )
  parser.add_argument(
      "--include-history",
      action="store_true",
      help="Also generate parent-child chunks for history_1926 Britannica PDFs",
  )
  args = parser.parse_args()
  target_domains = (
      ("zoology", "astronomy", "history_1926")
      if args.include_history
      else ("zoology", "astronomy")
  )
  build_stage2_chunks(domains=target_domains)
