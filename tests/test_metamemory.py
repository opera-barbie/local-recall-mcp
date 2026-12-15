# tests/test_metamemory.py — Fase 5: Metamemory (5A provenance, 5B budget/dedup, 5C batch triage)
# Isolasi WAJIB: semua tulis ke TAIJI_DATA_DIR tempdir (salinan data produksi), produksi tak tersentuh.
# Jalankan: python tests/test_metamemory.py  (exit 0 = lulus)
import json, os, shutil, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

# --- Isolasi: salin data sumber ke tempdir SEBELUM import taiji_vectordb (DATA_DIR modul-level) ---
# O6: hormati TAIJI_DATA_DIR kandidat bila di-set (run_checks pada corpus temp); default data produksi.
_prod = Path(os.environ["TAIJI_DATA_DIR"]) if os.environ.get("TAIJI_DATA_DIR") else ROOT / "data"
_tmp = Path(tempfile.mkdtemp(prefix="taiji_metamem_"))
for _item in _prod.iterdir():
    shutil.copy2(_item, _tmp / _item.name)
os.environ["TAIJI_DATA_DIR"] = str(_tmp)

from taiji_vectordb import TaijiVectorDB, read_json_maybe_gzip, resolve_metas_path, resolve_texts_path  # noqa: E402  (env harus terpasang dulu)

FAILURES = []


def check(label, cond, detail=""):
    mark = "PASS" if cond else "FAIL"
    print(f"{mark}: {label}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(label)


db = TaijiVectorDB()
n_prod = len(db.texts)
_n_disk = len(read_json_maybe_gzip(resolve_texts_path(str(_prod))))
check("DB produksi (salinan tempdir) dimuat utuh", n_prod == _n_disk, f"n={n_prod} disk={_n_disk}")

# =====================================================================
# 5A — Metamemory Freshness & Provenance
# =====================================================================
print("\n--- 5A: provenance (created_at/kind) ---")

# A1: learn() auto-populate created_at (ISO-8601 parseable) + kind default 'doc'
out = db.learn("METAMEM-5A probe chunk tentang verifikasi provenance metamemory.",
               {"slug": "tests/metamem-5a"}, save=True)
meta_new = out["metadata"]
created = meta_new.get("created_at")
check("A1 learn() mengisi created_at otomatis", isinstance(created, str) and bool(created), str(created))
try:
    datetime.fromisoformat(created.replace("Z", "+00:00"))
    ok_iso = True
except Exception:
    ok_iso = False
check("A1 created_at valid ISO-8601", ok_iso, created or "")
check("A1 learn() kind default 'doc'", meta_new.get("kind") == "doc", str(meta_new.get("kind")))

# A2: kind eksplisit dipertahankan; kind tak valid -> 'doc'
out_sol = db.learn("METAMEM-5A solution: Problem->Root Cause->Verified Fix.",
                   {"slug": "tests/metamem-5a-sol", "kind": "solution"}, save=False)
check("A2 kind='solution' dipertahankan", out_sol["metadata"].get("kind") == "solution",
      str(out_sol["metadata"].get("kind")))
out_bad = db.learn("METAMEM-5A kind tak valid.", {"slug": "tests/metamem-5a-bad", "kind": "banana"}, save=False)
check("A2 kind tak valid -> 'doc'", out_bad["metadata"].get("kind") == "doc",
      str(out_bad["metadata"].get("kind")))

# A3: created_at eksplisit TIDAK dioverwrite
fixed_iso = "2026-12-13T00:00:00+00:00"
out_fix = db.learn("METAMEM-5A created_at eksplisit.", {"slug": "tests/metamem-5a-fix", "created_at": fixed_iso},
                   save=False)
check("A3 created_at eksplisit dipertahankan", out_fix["metadata"].get("created_at") == fixed_iso,
      str(out_fix["metadata"].get("created_at")))

# A4: persistensi ke metas aktif (.json/.json.gz, save=True pada A1)
metas_disk = read_json_maybe_gzip(resolve_metas_path(os.environ["TAIJI_DATA_DIR"]))
last = metas_disk[-1]
check("A4 provenance tersimpan di metas.json",
      bool(last.get("created_at")) and last.get("kind") in ("doc", "note", "solution"),
      f"created_at={last.get('created_at')} kind={last.get('kind')}")

# A5: chunk LEGACY (meta tanpa created_at/kind) tetap valid saat dibaca.
# DB produksi kini ter-backfill created_at (ingest_vault.py), jadi legacy disimulasikan
# eksplisit: learn() menyimpan dict meta yang sama dengan yang dikembalikan -> hapus
# kunci provenance darinya, persis bentuk metas lama.
out_leg = db.learn("METAMEM-5A chunk legacy tanpa provenance sama sekali.",
                   {"slug": "tests/metamem-5a-legacy"}, save=False)
idx_leg = len(db.texts) - 1
out_leg["metadata"].pop("created_at", None)
out_leg["metadata"].pop("kind", None)
res_legacy = db.ask("METAMEM-5A chunk legacy tanpa provenance", top_k=5)
check("A5 ask() pada data legacy tetap menghasilkan hasil", len(res_legacy) > 0, f"n={len(res_legacy)}")
hit_leg = next((r for r in res_legacy if r.get("index") == idx_leg), None)
check("A5 legacy chunk ditemukan di hasil", hit_leg is not None, f"idx={idx_leg}")
if hit_leg is not None:
    check("A5 legacy: created_at=None (tanpa error)", hit_leg.get("created_at") is None, str(hit_leg.get("created_at")))
    check("A5 legacy: kind terbaca 'doc'", hit_leg.get("kind") == "doc", str(hit_leg.get("kind")))
    check("A5 legacy: age_days=None (tak parseable)", hit_leg.get("age_days") is None, str(hit_leg.get("age_days")))

# A6: age_days dihitung bila created_at parseable (probe A3 = 2 hari lalu, +-1 hari slack)
age = db._age_days(fixed_iso)
check("A6 age_days terhitung dari created_at", age is not None and 1.0 <= age <= 3.0, f"age={age}")
check("A6 age_days(None/invalid) -> None", db._age_days(None) is None and db._age_days("bukan-tanggal") is None)
res_age = db.ask("METAMEM-5A created_at eksplisit", top_k=5)
with_ca = [r for r in res_age if r.get("created_at")]
check("A6 ask() item dgn created_at punya age_days numerik",
      bool(with_ca) and all(isinstance(r.get("age_days"), (int, float)) for r in with_ca),
      f"n_with_ca={len(with_ca)} age contoh={with_ca[0].get('age_days') if with_ca else '-'}")

# A7: MCP taiji_ask output memuat created_at/kind/age_items per item (via sesi MCP, data salinan)
sys.path.insert(0, str(ROOT))
from test_server import MCPTestSession, extract_result, _has_error  # noqa: E402

with MCPTestSession() as s:
    resp, err = s.send_request("tools/call", {"name": "taiji_ask",
                                              "arguments": {"query": "three-tier SSOT memory architecture", "top_k": 3}})
    data = extract_result(resp)
    items = (data or {}).get("results") or []
    check("A7 MCP taiji_ask results ada", len(items) > 0, f"n={len(items)} err={err}")
    check("A7 tiap item punya field created_at/kind/age_days",
          all({"created_at", "kind", "age_days"} <= set(it) for it in items),
          f"keys contoh: {sorted(items[0].keys()) if items else '-'}")
    # learn via MCP: provenance ikut terisi di respons
    resp2, err2 = s.send_request("tools/call", {"name": "taiji_learn",
                                                "arguments": {"text": "METAMEM-5A learn via MCP.",
                                                              "metadata": {"slug": "tests/metamem-5a-mcp"}}})
    data2 = extract_result(resp2)
    md2 = (data2 or {}).get("metadata") or {}
    check("A7 MCP taiji_learn mengisi created_at+kind",
          bool(md2.get("created_at")) and md2.get("kind") == "doc", str(md2))

# =====================================================================
# 5B — Token-Budget & Solution Caching / Dedup
# =====================================================================
print("\n--- 5B: max_chars budget + dedup top_k ---")
import re as _re

def _word_boundary_ok(orig: str, trimmed: str) -> bool:
    """trimmed harus prefix orig dan berhenti di batas kata/kalimat (bukan tengah kata)."""
    if not orig.startswith(trimmed):
        return False
    if len(trimmed) >= len(orig):
        return True
    return orig[len(trimmed)] in " \n\t.,;!?:;"

# B1: MCP default budget 4500 total karakter
with MCPTestSession() as s:
    resp, _ = s.send_request("tools/call", {"name": "taiji_ask",
                                            "arguments": {"query": "three-tier SSOT memory architecture", "top_k": 5}})
    d1 = extract_result(resp) or {}
    items1 = d1.get("results") or []
    total1 = sum(len(it.get("text", "")) for it in items1)
    check("B1 MCP default max_chars=4500", d1.get("max_chars") == 4500, str(d1.get("max_chars")))
    check("B1 total teks <= 4500", total1 <= 4500, f"total={total1} n={len(items1)}")
    check("B1 hasil tetap >= 1", len(items1) >= 1, f"n={len(items1)}")

    # B2: budget kecil eksplisit -> trim di batas kata/kalimat, JSON tetap valid
    resp2, _ = s.send_request("tools/call", {"name": "taiji_ask",
                                             "arguments": {"query": "three-tier SSOT memory architecture",
                                                           "top_k": 5, "max_chars": 300}})
    d2 = extract_result(resp2) or {}
    items2 = d2.get("results") or []
    total2 = sum(len(it.get("text", "")) for it in items2)
    check("B2 max_chars=300 -> total <= 300", total2 <= 300, f"total={total2} n={len(items2)}")
    ok_json = True
    try:
        json.dumps(d2)
    except (TypeError, ValueError):
        ok_json = False
    check("B2 output tetap JSON-valid", ok_json)
    trunc = [it for it in items2 if it.get("truncated")]
    check("B2 ada chunk ter-trim (truncated=true)", len(trunc) >= 1, f"n_trunc={len(trunc)}")
    if trunc:
        idx_t = trunc[0].get("index")
        orig_full = db.texts[idx_t]
        check("B2 trim berhenti di batas kata/kalimat",
              _word_boundary_ok(orig_full, trunc[0].get("text", "")),
              f"akhir={trunc[0].get('text','')[-25:]!r}")

    # B3: max_chars invalid -> error terstruktur (isError), bukan crash
    resp3, _ = s.send_request("tools/call", {"name": "taiji_ask",
                                             "arguments": {"query": "test", "max_chars": 50}})
    err3 = _has_error(resp3)
    check("B3 max_chars<100 -> isError terstruktur", bool(err3))

# B4: env TAIJI_MAX_CHARS dihormati oleh ask() langsung
os.environ["TAIJI_MAX_CHARS"] = "500"
try:
    res_env = db.ask("three-tier SSOT memory architecture gbrain", top_k=5)
    total_env = sum(len(r.get("text", "")) for r in res_env)
    check("B4 env TAIJI_MAX_CHARS=500 dipakai ask()", total_env <= 500, f"total={total_env}")
finally:
    del os.environ["TAIJI_MAX_CHARS"]

# B5: dedup — teks identik tidak boleh muncul 2x di top_k
db.learn("METAMEM-5B dup probe alpha: pipeline ingest identik untuk pengujian dedup simhash.",
         {"slug": "tests/metamem-5b-dup"}, save=False)
db.learn("METAMEM-5B dup probe alpha: pipeline ingest identik untuk pengujian dedup simhash.",
         {"slug": "tests/metamem-5b-dup"}, save=False)
res_dup = db.ask("METAMEM-5B dup probe alpha pipeline ingest", top_k=5)
n_dup = sum(1 for r in res_dup if r.get("metadata", {}).get("slug") == "tests/metamem-5b-dup")
check("B5 teks identik ter-dedup (maks 1)", n_dup <= 1, f"n={n_dup}")

# B6: dedup source+heading — slug+heading sama, teks beda -> hanya 1 yang lolos
db.learn("METAMEM-5B section satu: isi bagian pertama untuk pengujian dedup source+heading.",
         {"slug": "tests/metamem-5b-src", "heading_path": "bagian/1"}, save=False)
db.learn("METAMEM-5B section dua: isi bagian kedua yang berbeda untuk pengujian source+heading.",
         {"slug": "tests/metamem-5b-src", "heading_path": "bagian/1"}, save=False)
res_src = db.ask("METAMEM-5B section isi bagian pengujian", top_k=5)
n_src = sum(1 for r in res_src if r.get("metadata", {}).get("slug") == "tests/metamem-5b-src")
check("B6 slug+heading sama ter-dedup (maks 1)", n_src <= 1, f"n={n_src}")

# B7: dedup TIDAK mengeringkan top_k pada korpus penuh (backfill dari kandidat berikut)
res_full = db.ask("three-tier SSOT memory architecture gbrain", top_k=3)
check("B7 top_k=3 tetap terpenuhi setelah dedup", len(res_full) == 3, f"n={len(res_full)}")

# B8: kind='solution' terdokumentasi di deskripsi tool taiji_learn (tools/list)
with MCPTestSession() as s:
    resp_l, _ = s.send_request("tools/list", {})
    tools = ((extract_result(resp_l) or {}).get("tools")) or []
    learn_doc = next((t.get("description", "") for t in tools if t.get("name") == "taiji_learn"), "")
    check("B8 deskripsi taiji_learn memuat konvensi kind='solution'",
          "solution" in learn_doc and "Problem" in learn_doc, learn_doc[:80])

# =====================================================================
# 5C — Batch Triage & Feedback Calibration
# =====================================================================
print("\n--- 5C: batch taiji_feel + evaluate.py --append-case ---")
import subprocess as _sp

with MCPTestSession() as s:
    # C1: batch 1 item -> compact [{query, status, feel_score}], tanpa teks chunk
    r1, _ = s.send_request("tools/call", {"name": "taiji_feel",
                                          "arguments": {"queries": ["three-tier SSOT memory architecture"]}})
    d1 = extract_result(r1) or {}
    b1 = d1.get("batch") or []
    check("C1 batch 1 item -> count=1", d1.get("count") == 1 and len(b1) == 1, f"count={d1.get('count')}")
    check("C1 item punya query/status/feel_score",
          bool(b1) and {"query", "status", "feel_score"} <= set(b1[0]), f"keys={sorted(b1[0]) if b1 else '-'}")
    check("C1 status valid", bool(b1) and b1[0]["status"] in ("MATCH_FOUND", "LOW_CONFIDENCE", "NO_CONFIDENT_MATCH"),
          b1[0]["status"] if b1 else "-")
    check("C1 tanpa teks chunk", bool(b1) and "text" not in b1[0] and "results" not in d1)

    # C2: batch maksimum 10 item -> OK
    q10 = [f"batch triage probe {i}" for i in range(10)]
    r2, _ = s.send_request("tools/call", {"name": "taiji_feel", "arguments": {"queries": q10}})
    d2 = extract_result(r2) or {}
    check("C2 batch 10 item -> count=10", d2.get("count") == 10 and len(d2.get("batch") or []) == 10,
          f"count={d2.get('count')}")

    # C3: 11 item -> error terstruktur (isError=true), bukan crash
    r3, _ = s.send_request("tools/call", {"name": "taiji_feel", "arguments": {"queries": q10 + ["extra"]}})
    check("C3 batch 11 item -> isError", bool(_has_error(r3)))

    # C4: backward-compatible — single query lama (text=) tetap berfungsi
    r4, _ = s.send_request("tools/call", {"name": "taiji_feel", "arguments": {"text": "three-tier SSOT"}})
    d4 = extract_result(r4) or {}
    check("C4 single text= lama tetap jalan", "feel_score" in d4 or "feel" in d4, str(sorted(d4)[:6]))
    r5, _ = s.send_request("tools/call", {"name": "taiji_feel", "arguments": {"text": ""}})
    d5 = extract_result(r5) or {}
    check("C4 text kosong (rata-rata DB) tetap jalan", "feel" in d5 or "resonance" in d5, str(sorted(d5)[:6]))

# C5: evaluate.py --append-case pada file TEMP (produksi tak tersentuh)
import tempfile as _tf
_g = Path(_tf.mkdtemp(prefix="taiji_golden_")) / "golden.jsonl"
_g.write_text(json.dumps({"query": "existing query", "gold": ["existing-doc"]}, ensure_ascii=False) + "\n",
              encoding="utf-8")

def _run_append(q, d):
    p = _sp.run([sys.executable, str(ROOT / "evaluate.py"), "--append-case", q, d, "--golden", str(_g)],
                capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode

def _load_lines():
    return [json.loads(l) for l in _g.read_text(encoding="utf-8").splitlines() if l.strip()]

rc_new = _run_append("brand new vault question", "docs/new-slug")
lines = _load_lines()
check("C5 append query baru -> 1 entry baru", rc_new == 0 and len(lines) == 2, f"rc={rc_new} n={len(lines)}")

rc_dup = _run_append("brand new vault question", "docs/new-slug")
lines = _load_lines()
check("C5 duplikat identik -> tidak menambah baris", rc_dup == 0 and len(lines) == 2, f"rc={rc_dup} n={len(lines)}")

rc_merge = _run_append("brand new vault question", "docs/second-slug")
lines = _load_lines()
merged = next((e for e in lines if e["query"] == "brand new vault question"), {})
check("C5 query sama + doc baru -> merge (n tetap, gold+1)",
      rc_merge == 0 and len(lines) == 2 and merged.get("gold") == ["docs/new-slug", "docs/second-slug"],
      f"rc={rc_merge} gold={merged.get('gold')}")

check("C5 file tetap valid JSONL", all(isinstance(json.loads(l), dict) for l in _g.read_text(encoding="utf-8").splitlines() if l.strip()))

rc_bad = _run_append("   ", "doc")
check("C5 input kosong -> exit 1", rc_bad == 1, f"rc={rc_bad}")

# =====================================================================
# Fase 6 (Path A Stage 2) — auto-reload mtime, replace-by-slug, denylist,
# gated-swap abort. Semua di tempdir; produksi tak tersentuh.
# =====================================================================
print("\n--- 6: Path A Stage2 auto-reload + gated-swap ---")
import hashlib as _hl
import taiji_vectordb as _tv
sys.path.insert(0, str(ROOT / "tests"))
import ingest_vault as _ing  # noqa: E402 (helper murni; tanpa side-effect env)

# D1: mtime auto-reload — instance kedua menulis marker ke disk yang sama,
# ask() instance pertama harus melihatnya TANPA respawn/reload manual.
db._save()  # sinkronkan mtime tersimpan dgn disk
db2 = TaijiVectorDB()
db2.learn("ZXQWRELOADPROBE zephyr quasar7402 marker unik auto reload mtime.",
          {"slug": "tests/metamem-reload"}, save=True)
res_reload = db.ask("ZXQWRELOADPROBE zephyr quasar7402", top_k=5)
check("D1 ask() auto-reload chunk eksternal (mtime)", any(
    (r.get("metadata") or {}).get("slug") == "tests/metamem-reload" for r in res_reload),
    f"n_db={len(db.texts)}")

# D2: replace-by-slug murni — chunk lama slug itu hilang total (anti-zombie)
_t = ["lama satu", "slug lain", "lama dua"]
_m = [{"slug": "docs/x"}, {"slug": "docs/y"}, {"slug": "docs/x"}]
_v = [0, 1, 2]
nt, nm, nv = _ing.replace_by_slug(_t, _m, _v, "docs/x", ["baru satu"], [{"slug": "docs/x"}], [9])
check("D2 replace-by-slug: teks zombie hilang", nt == ["slug lain", "baru satu"], str(nt))
check("D2 vektor tetap sejajar", nv == [1, 9] and len(nt) == len(nm) == len(nv), str(nv))
_rows = [{"slug": "docs/x", "text": "baru satu"}, {"slug": "docs/y", "text": "slug lain"}]
_cats, _man, _ = _ing.plan_updates({"docs/x", "docs/y"}, _rows, [], {"docs/x": "stale", "docs/y": _ing.slug_hash(["slug lain"])})
check("D2 plan: berubah vs tak-berubah terdeteksi hash", _cats == {"docs/x": "changed", "docs/y": "unchanged"}, str(_cats))

# D3: denylist eksternal (file) — slug proses/meta dilewati, slug biasa lolos
_deny = Path(_tf.mkdtemp(prefix="taiji_deny_")) / "ingest_ignore.txt"
_deny.write_text("# komentar\nAI-BRAIN-REPLAN\nbrain/test_sync\n", encoding="utf-8")
_pats = _ing.load_denylist(_deny)
check("D3 denylist memuat pola dari file", _pats == ["AI-BRAIN-REPLAN", "brain/test_sync"], str(_pats))
check("D3 is_denylisted REPLAN/test_sync", _ing.is_denylisted("AI-BRAIN-REPLAN", _pats) and _ing.is_denylisted("brain/test_sync", _pats))
check("D3 slug pengetahuan tidak terblokir", not _ing.is_denylisted("MEMORY/ssot-gbrain-access-pattern", _pats))
_cats3, _, _ = _ing.plan_updates(set(), [{"slug": "AI-BRAIN-REPLAN", "text": "meta"}], _pats, {})
check("D3 plan: slug denylist -> denied (tidak di-append)", _cats3.get("AI-BRAIN-REPLAN") == "denied", str(_cats3))

# D4: gated-swap abort bila gate staging gagal — prod palsu + manifest utuh.
_fake_root = Path(_tf.mkdtemp(prefix="taiji_fakeprod_"))
_fake_prod = _fake_root / "data"
_fake_prod.mkdir(parents=True)
_orig_dd = _tv.DATA_DIR
_tv.DATA_DIR = str(_fake_prod)
_prev_emb = os.environ.get("TAIJI_EMBEDDING")
os.environ["TAIJI_EMBEDDING"] = "hash"  # prod palsu deterministik hash seperti produksi asli
try:
    _fdb = TaijiVectorDB()
    _fdb.learn_batch([("chunk palsu alpha tentang kucing panggang.", {"slug": "docs/fake"}),
                      ("chunk palsu beta tentang protokol jaringan lokal.", {"slug": "docs/fake2"})])
finally:
    _tv.DATA_DIR = _orig_dd
    if _prev_emb is None:
        os.environ.pop("TAIJI_EMBEDDING", None)
    else:
        os.environ["TAIJI_EMBEDDING"] = _prev_emb
_tp_before = _tv.resolve_texts_path(str(_fake_prod))
_before = Path(_tp_before).read_bytes()
_before_hash = _hl.sha256(_before).hexdigest()
_manifest = _fake_root / "ingest_manifest.json"
_manifest.write_text('{"sentinel": 1}', encoding="utf-8")
_chunks = _fake_root / "chunks.jsonl"
_chunks.write_text(json.dumps({"slug": "docs/fake", "text": "versi baru palsu yang mengubah slug"}) + "\n"
                   + json.dumps({"slug": "AI-BRAIN-REPLAN", "text": "dokumen meta terlarang"}) + "\n",
                   encoding="utf-8")
_rc_abort = _ing.gated_swap(prod_dir=_fake_prod, chunks_path=_chunks, manifest_path=_manifest,
                            deny_path=_deny)
check("D4 gated-swap abort saat gate gagal (rc!=0)", _rc_abort != 0, f"rc={_rc_abort}")
check("D4 prod palsu tak berubah setelah abort",
      _hl.sha256(Path(_tv.resolve_texts_path(str(_fake_prod))).read_bytes()).hexdigest() == _before_hash)
check("D4 manifest tak berubah setelah abort", _manifest.read_text(encoding="utf-8") == '{"sentinel": 1}')

# D4b: fast no-op — manifest cocok konten prod palsu, tak ada added/changed (denied tak
# menghalangi) -> gated_swap return 0 tanpa staging/swap/eval; --force memaksa jalur penuh.
_manifest2_text = json.dumps({
    "docs/fake": _ing.slug_hash(["chunk palsu alpha tentang kucing panggang."]),
    "docs/fake2": _ing.slug_hash(["chunk palsu beta tentang protokol jaringan lokal."]),
})
_manifest2 = _fake_root / "ingest_manifest_noop.json"
_manifest2.write_text(_manifest2_text, encoding="utf-8")
_chunks2 = _fake_root / "chunks_noop.jsonl"
_chunks2.write_text(json.dumps({"slug": "docs/fake", "text": "chunk palsu alpha tentang kucing panggang."}) + "\n"
                   + json.dumps({"slug": "docs/fake2", "text": "chunk palsu beta tentang protokol jaringan lokal."}) + "\n"
                   + json.dumps({"slug": "AI-BRAIN-REPLAN", "text": "dokumen meta terlarang"}) + "\n",
                   encoding="utf-8")
_rc_noop = _ing.gated_swap(prod_dir=_fake_prod, chunks_path=_chunks2, manifest_path=_manifest2,
                           deny_path=_deny)
check("D4b gated-swap no-op saat unchanged (rc=0)", _rc_noop == 0, f"rc={_rc_noop}")
check("D4b prod palsu tak berubah saat no-op",
      _hl.sha256(Path(_tv.resolve_texts_path(str(_fake_prod))).read_bytes()).hexdigest() == _before_hash)
check("D4b manifest tak berubah saat no-op", _manifest2.read_text(encoding="utf-8") == _manifest2_text)
_rc_force = _ing.gated_swap(prod_dir=_fake_prod, chunks_path=_chunks2, manifest_path=_manifest2,
                            deny_path=_deny, force=True)
check("D4b --force melewati no-op (gate staging gagal -> rc!=0)", _rc_force != 0, f"rc={_rc_force}")
check("D4b prod palsu tetap tak berubah setelah force abort",
      _hl.sha256(Path(_tv.resolve_texts_path(str(_fake_prod))).read_bytes()).hexdigest() == _before_hash)

# D5: append-case tetap utuh (C5 di atas + satu putaran temp baru di sini)
_g5 = Path(_tf.mkdtemp(prefix="taiji_golden5_")) / "g.jsonl"
_p5 = _sp.run([sys.executable, str(ROOT / "evaluate.py"), "--append-case", "q5", "d5", "--golden", str(_g5)],
              capture_output=True, text=True, encoding="utf-8", errors="replace")
check("D5 evaluate.py --append-case tetap jalan", _p5.returncode == 0 and _g5.exists(), f"rc={_p5.returncode}")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} pemeriksaan gagal")
    sys.exit(1)
print("ALL CHECKS PASSED")
