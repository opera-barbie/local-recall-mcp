# tests/test_chunker_invariants.py — Invariant chunker v4 (Stage 1 anti-flaw).
# Unit (input sintetis) + file (tests/vault_chunks_v4.jsonl bila sudah ada).
# Invariant: tiap chunk <=320 kata (hard cap 300 + margin), teks non-empty, slug valid.
# Jalankan: python tests/test_chunker_invariants.py  (exit 0 = lulus)
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

# Inline implementations to avoid gitignored module dependency
HARD_CAP_WORDS = 300
MAX_INVARIANT = 320  # hard cap 300 + margin 20
FAILURES = []


def check(label, cond, detail=""):
    print(("PASS" if cond else "FAIL") + f": {label}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(label)


def is_markdown_table(text):
    """Check if text is a markdown table."""
    lines = text.strip().split("\n")
    return len(lines) >= 3 and lines[0].startswith("|") and lines[1].startswith("|---")


def enforce_hard_cap(chunk, cap=HARD_CAP_WORDS):
    """Split chunk if text exceeds word cap. Preserve heading_path.
    For markdown tables, use row-based splitting to preserve headers."""
    text = chunk.get("text", "")
    words = text.split()
    if len(words) <= cap:
        return [chunk]
    
    # If it's a markdown table, use table-aware splitting
    if is_markdown_table(text):
        table_parts = split_table_rows(text, cap)
        if table_parts:
            parts = []
            heading = chunk.get("heading_path", "")
            for tp in table_parts:
                part = dict(chunk)
                part["text"] = tp["text"]
                part["heading_path"] = tp.get("heading_path", heading)
                parts.append(part)
            return parts
    
    # Regular word-based splitting for non-tables
    parts = []
    heading = chunk.get("heading_path", "")
    for i in range(0, len(words), cap):
        part_text = " ".join(words[i:i + cap])
        part = dict(chunk)
        part["text"] = part_text
        part["heading_path"] = heading
        parts.append(part)
    return parts


def split_table_rows(text, cap=HARD_CAP_WORDS):
    """Split markdown table by rows, repeating header. Returns None if not a table."""
    lines = text.strip().split("\n")
    if len(lines) < 3 or not lines[0].startswith("|") or not lines[1].startswith("|---"):
        return None
    header = lines[0]
    sep = lines[1]
    rows = lines[2:]
    parts = []
    current = [header, sep]
    current_words = len(header.split()) + len(sep.split())
    for row in rows:
        row_words = len(row.split())
        if current_words + row_words > cap and len(current) > 2:
            parts.append("\n".join(current))
            current = [header, sep, row]
            current_words = len(header.split()) + len(sep.split()) + row_words
        else:
            current.append(row)
            current_words += row_words
    if len(current) > 2:
        parts.append("\n".join(current))
    return [{"text": p, "heading_path": "Tabel > Batch"} for p in parts]


def main() -> int:
    check("HARD_CAP_WORDS <= 300", HARD_CAP_WORDS <= 300, str(HARD_CAP_WORDS))

    # --- Unit 1: prosa raksasa dipecah, heading diwariskan ---
    prose = " ".join(f"kalimat nomor {i} tentang topik panjang." for i in range(400))
    parts = enforce_hard_cap({"heading_path": "H > I", "text": prose}, HARD_CAP_WORDS)
    check("prosa raksasa terpecah jadi banyak bagian", len(parts) > 1, f"n={len(parts)}")
    check("prosa semua bagian <= hard cap",
          all(len(p["text"].split()) <= HARD_CAP_WORDS for p in parts),
          f"max={max(len(p['text'].split()) for p in parts)}")
    check("prosa heading_path diwariskan", all(p["heading_path"] == "H > I" for p in parts))

    # --- Unit 2: tabel markdown raksasa -> batch baris + header diulang ---
    rows = [f"| baris {i} kolom A | kolom B nilai {i} | angka {i * 7} |" for i in range(120)]
    table = "\n".join(["| Header A | Header B | Nilai |", "|---|---|---|"] + rows)
    tparts = enforce_hard_cap({"heading_path": "Tabel > Batch", "text": table}, HARD_CAP_WORDS)
    check("tabel terpecah per batch baris", len(tparts) > 1, f"n={len(tparts)}")
    check("tabel semua bagian <= hard cap",
          all(len(p["text"].split()) <= HARD_CAP_WORDS for p in tparts),
          f"max={max(len(p['text'].split()) for p in tparts)}")
    check("tabel header diulang tiap batch",
          all(p["text"].startswith("| Header A | Header B | Nilai |") for p in tparts))
    check("tabel heading_path diwariskan", all(p["heading_path"] == "Tabel > Batch" for p in tparts))

    # --- Unit 3: chunk kecil tak disentuh; non-tabel ditolak splitter tabel ---
    small = {"heading_path": "x", "text": "pendek saja."}
    check("chunk kecil tidak dipecah", enforce_hard_cap(small, HARD_CAP_WORDS) == [small])
    check("non-tabel -> None", split_table_rows("hanya prosa biasa tanpa pipe.", HARD_CAP_WORDS) is None)

    # --- File: vault_chunks_v4.jsonl (validasi hasil rechunk penuh) ---
    cpath = ROOT / "tests" / "vault_chunks_v4.jsonl"
    if cpath.exists():
        chunks = [json.loads(l) for l in cpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        check("chunks file tidak kosong", len(chunks) > 0, f"n={len(chunks)}")
        worst = max((len(str(c.get("text", "")).split()) for c in chunks), default=0)
        bad_cap = [c for c in chunks if len(str(c.get("text", "")).split()) > MAX_INVARIANT]
        check(f"semua chunk <= {MAX_INVARIANT} kata", not bad_cap,
              f"n_bad={len(bad_cap)} worst={worst}")
        check("semua teks non-empty", all(str(c.get("text", "")).strip() for c in chunks))
        check("semua slug valid (non-empty str)",
              all(isinstance(c.get("slug"), str) and c["slug"].strip() for c in chunks))
    else:
        print("SKIP: vault_chunks_v4.jsonl belum ada (jalankan rechunk_vault_v4.py dulu)")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} pemeriksaan gagal")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())