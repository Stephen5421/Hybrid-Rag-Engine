import json
from pathlib import Path
import re
import sqlite3
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from corpus_config import (
    CHUNKS_PATH,
    DOMAIN_INFO,
    FACTS_DB_PATH,
    MANIFEST_PATH,
    STAGE2_PARENTS_PATH,
)

STATUS_MAP = {
    "least cocnern": "Least concern",
    "least concern": "Least concern",
    "vulnerable": "Vulnerable",
    "near threatened": "Near threatened",
    "endangered": "Endangered",
    "critically": "Critically endangered",
    "critically endangered": "Critically endangered",
    "data deficient": "Data deficient",
    "not evaluated": "Not evaluated",
    "extinct in the wild": "Extinct in the wild",
    "lower risk": "Lower risk",
}

BLOCKED_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|CREATE|REPLACE|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


def _parse_metric_weight_kg(raw_weight: str) -> tuple[float | None, float | None]:
  """Extract min/max weight in kg from DK factbox strings like '1 – 4 lb (0.5 – 2 kg)'."""
  if not raw_weight:
    return None, None
  text = raw_weight.replace(",", "")

  # Prefer the parenthetical metric value e.g. "(0.6 – 1.9 tonnes)" or "(125 – 250 kg)" or "(15 – 30 g)"
  m_metric = re.search(
      r"\(([\d.]+)(?:\s*[–\-]\s*([\d.]+))?\s*(kg|g|tonnes?)\b",
      text,
      re.IGNORECASE,
  )
  if m_metric:
    lo = float(m_metric.group(1))
    hi = float(m_metric.group(2)) if m_metric.group(2) else lo
    unit = m_metric.group(3).lower()
    mult = 1000.0 if unit.startswith("tonne") else (0.001 if unit == "g" else 1.0)
    return round(lo * mult, 4), round(hi * mult, 4)

  # Fallback to direct kg / tonnes / lb outside parentheses
  m_direct = re.search(
      r"([\d.]+)(?:\s*[–\-]\s*([\d.]+))?\s*(kg|tonnes?|tons?|lb)\b",
      text,
      re.IGNORECASE,
  )
  if m_direct:
    lo = float(m_direct.group(1))
    hi = float(m_direct.group(2)) if m_direct.group(2) else lo
    unit = m_direct.group(3).lower()
    if unit.startswith("tonne"):
      mult = 1000.0
    elif unit.startswith("ton"):
      mult = 907.185
    elif unit == "lb":
      mult = 0.453592
    else:
      mult = 1.0
    return round(lo * mult, 4), round(hi * mult, 4)

  return None, None


def _parse_metric_length_cm(raw_length: str) -> float | None:
  """Extract max length in cm from DK Length factbox strings."""
  if not raw_length:
    return None
  text = raw_length.replace(",", "")
  m = re.search(
      r"\(([\d.]+)(?:\s*[–\-]\s*([\d.]+))?\s*(mm|cm|m)\b",
      text,
      re.IGNORECASE,
  )
  if not m:
    return None
  hi = float(m.group(2) or m.group(1))
  unit = m.group(3).lower()
  mult = 100.0 if unit == "m" else (0.1 if unit == "mm" else 1.0)
  return round(hi * mult, 2)


def _extract_species_row(parent: dict) -> dict | None:
  """Parse a DK Animal Encyclopedia parent section into a structured species row."""
  meta = parent["metadata"]
  if meta.get("domain") != "zoology":
    return None

  text = parent["text"]
  title = meta.get("section_title", "")
  # Skip intro/overview pages (like p.13) unless they have a proper species heading
  if title.startswith("Zoology Page ") or meta.get("page_number", 0) >= 608:
    return None

  # Require at least 2 factbox markers so general habitat/glossary sections aren't misparsed
  has_status = re.search(r"\bStatus\s+([A-Za-z][A-Za-z \-/]+)", text)
  has_weight = re.search(
      r"\bWeight\s+([^\n]+(?:\n\s*\([^\n]+\))?)", text
  )
  has_length = re.search(
      r"\bLength\s+([^\n]+(?:\n\s*\([^\n]+\))?)", text
  )
  has_social = re.search(r"\bSocial unit\s+([^\n]+)", text)
  has_loc = re.search(
      r"\bLocation\s+([^\n]+(?:\n(?![A-Z][a-z]+ [a-z]+|\b(?:Length|Tail|Weight|Social unit|Status)\b)[^\n]{1,35})?)",
      text,
  )

  if sum(bool(x) for x in (has_status, has_weight, has_length, has_social)) < 2:
    return None

  common_name = title
  scientific_name = ""
  m_sci = re.match(r"^(.*?)\s*\(([^)]+)\)$", title)
  if m_sci:
    common_name = m_sci.group(1).strip()
    scientific_name = m_sci.group(2).strip()

  status = None
  if has_status:
    raw_st = re.sub(r"\s+", " ", has_status.group(1)).strip()
    raw_st = re.split(
        r"\b(?:Location|Length|Tail|Weight|Social unit)\b", raw_st
    )[0].strip()
    status = STATUS_MAP.get(raw_st.lower(), raw_st)

  weight_raw = (
      re.sub(r"\s+", " ", has_weight.group(1)).strip() if has_weight else None
  )
  w_min, w_max = _parse_metric_weight_kg(weight_raw or "")

  length_raw = (
      re.sub(r"\s+", " ", has_length.group(1)).strip() if has_length else None
  )
  l_max = _parse_metric_length_cm(length_raw or "")

  social_unit = (
      re.sub(r"\s+", " ", has_social.group(1)).strip() if has_social else None
  )
  location = (
      re.sub(r"\s+", " ", has_loc.group(1)).strip() if has_loc else None
  )

  # Strip factbox key-value labels from summary_snippet so prose keywords (like 'cat') don't collide with 'Location'
  prose = re.sub(
      r"\b(?:Length|Tail|Weight|Social unit|Status|Location)\b[^\n]*(?:\n\s*\([^)]+\))?",
      " ",
      text,
  )
  snippet = re.sub(r"\s+", " ", prose).strip()[:320]
  return {
      "common_name": common_name,
      "scientific_name": scientific_name,
      "status": status,
      "social_unit": social_unit,
      "location": location,
      "weight_raw": weight_raw,
      "weight_kg_min": w_min,
      "weight_kg_max": w_max,
      "length_raw": length_raw,
      "length_cm_max": l_max,
      "source_file": meta["source_file"],
      "page_number": int(meta["page_number"]),
      "parent_id": parent["parent_id"],
      "summary_snippet": snippet,
  }


def build_facts_db(
    db_path: Path = FACTS_DB_PATH,
    parents_path: Path = STAGE2_PARENTS_PATH,
    chunks_path: Path = CHUNKS_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, int]:
  """Build SQLite sidecar (species_facts, astronomy_glossary, corpus_catalog)."""
  if not parents_path.exists():
    raise FileNotFoundError(
        f"Missing {parents_path}. Run python src\\stage2_chunker.py first."
    )

  parents = json.loads(parents_path.read_text(encoding="utf-8"))
  stage1_chunks = (
      json.loads(chunks_path.read_text(encoding="utf-8"))
      if chunks_path.exists()
      else []
  )
  manifest = (
      json.loads(manifest_path.read_text(encoding="utf-8"))
      if manifest_path.exists()
      else {}
  )

  db_path.parent.mkdir(parents=True, exist_ok=True)
  if db_path.exists():
    db_path.unlink()

  con = sqlite3.connect(str(db_path))
  try:
    cur = con.cursor()
    cur.execute(
        """
        CREATE TABLE species_facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            common_name TEXT NOT NULL,
            scientific_name TEXT,
            status TEXT,
            social_unit TEXT,
            location TEXT,
            weight_raw TEXT,
            weight_kg_min REAL,
            weight_kg_max REAL,
            length_raw TEXT,
            length_cm_max REAL,
            source_file TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            parent_id TEXT NOT NULL UNIQUE,
            summary_snippet TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE astronomy_glossary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            headword TEXT NOT NULL,
            cross_refs TEXT,
            source_file TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            parent_id TEXT NOT NULL UNIQUE,
            summary_snippet TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE corpus_catalog (
            domain TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            era TEXT NOT NULL,
            valid_until INTEGER,
            doc_type TEXT NOT NULL,
            source_files TEXT NOT NULL,
            stage1_chunks INTEGER NOT NULL,
            stage2_parents INTEGER NOT NULL,
            notes TEXT
        )
        """
    )

    species_rows = []
    seen_species_names: set[str] = set()
    astro_rows = []
    parent_counts: dict[str, int] = {}

    for p in parents:
      dom = p["metadata"].get("domain", "general")
      parent_counts[dom] = parent_counts.get(dom, 0) + 1

      if dom == "zoology":
        row = _extract_species_row(p)
        if row:
          key = f"{row['common_name'].lower()}|{row['page_number']}"
          if key not in seen_species_names:
            seen_species_names.add(key)
            species_rows.append(row)
      elif dom == "astronomy":
        meta = p["metadata"]
        xrefs = sorted({
            re.sub(r"\s+", " ", m).strip()
            for m in re.findall(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,}){1,3}\b", p["text"])
            if len(m.strip()) >= 6
        })
        astro_rows.append({
            "headword": meta.get("section_title", ""),
            "cross_refs": ", ".join(xrefs[:8]),
            "source_file": meta["source_file"],
            "page_number": int(meta["page_number"]),
            "parent_id": p["parent_id"],
            "summary_snippet": re.sub(r"\s+", " ", p["text"]).strip()[:240],
        })

    cur.executemany(
        """
        INSERT INTO species_facts (
            common_name, scientific_name, status, social_unit, location,
            weight_raw, weight_kg_min, weight_kg_max, length_raw, length_cm_max,
            source_file, page_number, parent_id, summary_snippet
        ) VALUES (
            :common_name, :scientific_name, :status, :social_unit, :location,
            :weight_raw, :weight_kg_min, :weight_kg_max, :length_raw, :length_cm_max,
            :source_file, :page_number, :parent_id, :summary_snippet
        )
        """,
        species_rows,
    )
    cur.executemany(
        """
        INSERT INTO astronomy_glossary (
            headword, cross_refs, source_file, page_number, parent_id, summary_snippet
        ) VALUES (
            :headword, :cross_refs, :source_file, :page_number, :parent_id, :summary_snippet
        )
        """,
        astro_rows,
    )

    s1_counts: dict[str, int] = {}
    files_by_dom: dict[str, set[str]] = {}
    for c in stage1_chunks:
      dom = c["metadata"].get("domain", "general")
      s1_counts[dom] = s1_counts.get(dom, 0) + 1
      files_by_dom.setdefault(dom, set()).add(c["metadata"]["source_file"])
    for fname, minfo in manifest.items():
      files_by_dom.setdefault(minfo.get("domain", "general"), set()).add(fname)

    notes_map = {
        "history_1926": (
            "1926 Encyclopaedia Britannica Supplementary Volumes (1910-1926"
            " events). Hard temporal cutoff at 1926."
        ),
        "zoology": (
            "2017 DK Animal Encyclopedia. 42 blank/image-only pages skipped"
            " (incl. p.206). Structured species_facts extracted in facts.db."
        ),
        "astronomy": (
            "Philip's Astronomy Encyclopedia. 5 blank/plate pages skipped."
            " A-Z headwords & cross-refs indexed in astronomy_glossary."
        ),
    }

    catalog_rows = []
    for dom in ("history_1926", "zoology", "astronomy"):
      info = DOMAIN_INFO[dom]
      catalog_rows.append({
          "domain": dom,
          "label": info["label"],
          "era": info["era"],
          "valid_until": info["valid_until"],
          "doc_type": info["doc_type"],
          "source_files": ", ".join(sorted(files_by_dom.get(dom, set()))),
          "stage1_chunks": s1_counts.get(dom, 0),
          "stage2_parents": parent_counts.get(dom, 0),
          "notes": notes_map.get(dom, ""),
      })

    cur.executemany(
        """
        INSERT INTO corpus_catalog (
            domain, label, era, valid_until, doc_type, source_files,
            stage1_chunks, stage2_parents, notes
        ) VALUES (
            :domain, :label, :era, :valid_until, :doc_type, :source_files,
            :stage1_chunks, :stage2_parents, :notes
        )
        """,
        catalog_rows,
    )

    cur.execute("CREATE INDEX idx_species_status ON species_facts(status)")
    cur.execute("CREATE INDEX idx_species_weight ON species_facts(weight_kg_max)")
    cur.execute("CREATE INDEX idx_astro_headword ON astronomy_glossary(headword)")
    con.commit()

    stats = {
        "species_facts": len(species_rows),
        "astronomy_glossary": len(astro_rows),
        "corpus_catalog": len(catalog_rows),
    }
    print(f"Built Data-Aware SQLite store at {db_path}: {stats}")
    return stats
  finally:
    con.close()


def execute_readonly_sql(
    sql_query: str,
    db_path: Path = FACTS_DB_PATH,
    max_rows: int = 25,
) -> tuple[list[str], list[dict], str | None]:
  """Execute a strictly read-only SELECT query against facts.db."""
  if not db_path.exists():
    return [], [], f"Database not found at {db_path}."

  cleaned = sql_query.strip().rstrip(";").strip()
  if not cleaned:
    return [], [], "Empty SQL query."
  if ";" in cleaned:
    return [], [], "Multiple SQL statements are not allowed."
  if BLOCKED_SQL_PATTERN.search(cleaned):
    return [], [], "Only read-only SELECT queries are permitted."
  if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
    return [], [], "Query must start with SELECT or WITH."

  try:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
      cur = con.execute(cleaned)
      cols = [desc[0] for desc in (cur.description or [])]
      rows = [dict(r) for r in cur.fetchmany(max_rows)]
      return cols, rows, None
    finally:
      con.close()
  except sqlite3.Error as err:
    return [], [], f"SQLite error: {err}"


def get_catalog_summary(db_path: Path = FACTS_DB_PATH) -> list[dict]:
  """Return corpus_catalog rows for UI display and router context."""
  _, rows, err = execute_readonly_sql(
      "SELECT * FROM corpus_catalog ORDER BY domain", db_path=db_path
  )
  return [] if err else rows


if __name__ == "__main__":
  build_facts_db()
  cols, rows, err = execute_readonly_sql(
      "SELECT common_name, scientific_name, status, weight_kg_max, page_number"
      " FROM species_facts WHERE status IN ('Endangered', 'Vulnerable')"
      " AND (lower(summary_snippet) LIKE '%cat %' OR lower(summary_snippet) LIKE '%cats%' OR lower(summary_snippet) LIKE '%felid%' OR lower(scientific_name) LIKE '%panthera%' OR lower(common_name) IN ('lion', 'tiger', 'cheetah', 'leopard', 'jaguar', 'snow leopard'))"
      " ORDER BY weight_kg_max DESC LIMIT 10"
  )
  print("\nSample SQL (Endangered/Vulnerable big cats):", err or f"{len(rows)} rows")
  for r in rows:
    print(" ", r)
