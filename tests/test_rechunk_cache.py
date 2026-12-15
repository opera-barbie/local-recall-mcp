# tests/test_rechunk_cache.py — Cache inkremental rechunk_v4 (5 kasus paritas).
# Fixture tempdir terisolasi: hit/miss parity, dedup lintas-file berubah,
# pruning file terhapus, file ter-skip (miss=0 + zero-write), cache korup fallback.
# Jalankan: python tests/test_rechunk_cache.py  (exit 0 = lulus)
# CI: graceful skip (exit 0) if tests/rechunk_vault_v4.py is absent (gitignored).
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT / "tests"))

# Graceful skip if rechunk_vault_v4.py is not available (CI/gitignored)
try:
    import rechunk_vault_v4 as rv  # noqa: E402
except ImportError:
    print("SKIP: tests/rechunk_vault_v4.py not found (gitignored in CI), skipping cache parity tests")
    sys.exit(0)

FAILURES = []


def check(label, cond, detail=""):
    print(("PASS" if cond else "FAIL") + f": {label}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(label)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="rechunk_fixture_"))
    vault = tmp / "vault"
    vault.mkdir()
    out = tmp / "vault_chunks_v4.jsonl"
    cache = tmp / ".rechunk_v4_cache.json"

    def run(force=False):
        return rv.main(vault=str(vault), out=str(out), cache_path=str(cache), force=force)

    def rows():
        return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]

    a = vault / "aaa.md"
    b = vault / "bbb.md"
    # Paragraf identik di dua file -> chunk text identik -> simhash sama:
    # dedup global membuang salah satunya (pemenang = urutan walk legacy).
    a.write_text("# Alpha\n\nkucing panggang alpha unik satu dua tiga empat lima.\n", encoding="utf-8")
    b.write_text("# Beta\n\nkucing panggang alpha unik satu dua tiga empat lima.\n", encoding="utf-8")

    # (1) Hit/miss parity: force build, run kedua hit penuh + nol tulis + byte sama.
    r1 = run(force=True)
    check("force awal: 2 miss 0 hit", r1["miss"] == 2 and r1["hit"] == 0, str(r1))
    check("dedup awal: tepat satu chunk dari pasangan identik lolos", len(rows()) == 1)
    b_force = out.read_bytes()
    mtime1 = out.stat().st_mtime_ns
    r2 = run()
    check("run kedua: hit=2 miss=0 del=0", (r2["hit"], r2["miss"], r2["deleted"]) == (2, 0, 0), str(r2))
    check("run kedua zero-write (written=False)", r2["written"] is False)
    check("run kedua byte identik dengan force", out.read_bytes() == b_force)
    check("run kedua mtime jsonl tak berubah", out.stat().st_mtime_ns == mtime1)

    # (2) Dedup lintas-file: A berubah menghilangkan duplikat -> chunk B muncul.
    a.write_text("# Alpha\n\nrubah terbang beta beda sama sekali enam tujuh delapan sembilan.\n",
                 encoding="utf-8")
    r3 = run()
    check("edit A: miss=1 hit=1", (r3["miss"], r3["hit"]) == (1, 1), str(r3))
    check("kedua slug ter-emit setelah A berubah", {r["slug"] for r in rows()} == {"aaa", "bbb"})
    b_inc = out.read_bytes()
    run(force=True)
    check("inkremental == force (byte)", out.read_bytes() == b_inc)

    # (3) File terhapus di-prune dari cache dan output.
    b.unlink()
    r5 = run()
    check("hapus bbb: del=1", r5["deleted"] == 1, str(r5))
    check("slug bbb hilang dari output", all(r["slug"] != "bbb" for r in rows()))
    b_inc2 = out.read_bytes()
    run(force=True)
    check("setelah hapus: inkremental == force (byte)", out.read_bytes() == b_inc2)

    # (4) File ter-skip (kosong + >5000 baris) dicache: run berikut miss=0 zero-write.
    (vault / "empty.md").write_text("", encoding="utf-8")
    (vault / "big.md").write_text("\n".join(f"baris nomor {i} unik" for i in range(5002)),
                                  encoding="utf-8")
    r6 = run()
    check("file skip terproses sebagai miss pertama", r6["miss"] >= 2, str(r6))
    check("skipped menghitung kosong + raksasa", r6["skipped"] >= 2, str(r6))
    mtime4 = out.stat().st_mtime_ns
    r7 = run()
    check("run berikut: miss=0 (skip kena hit)", r7["miss"] == 0 and r7["deleted"] == 0, str(r7))
    check("run berikut zero-write", r7["written"] is False and out.stat().st_mtime_ns == mtime4)

    # (5) Cache korup -> fallback rebuild penuh tanpa crash, output tetap paritas.
    cache.write_text("{bukan json sama sekali!!!", encoding="utf-8")
    try:
        r8 = run()
        ok_corrupt = True
    except Exception as e:  # noqa: BLE001 — kegagalan = FAIL eksplisit di bawah
        r8, ok_corrupt = {}, False
        print(f"  exception: {e!r}")
    check("cache korup tak crash", ok_corrupt)
    check("cache korup -> semua miss", r8.get("miss") == 3, str(r8))
    b_inc3 = out.read_bytes()
    run(force=True)
    check("setelah korup: inkremental == force (byte)", out.read_bytes() == b_inc3)

    print()
    if FAILURES:
        print(f"GAGAL {len(FAILURES)}: {FAILURES}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
