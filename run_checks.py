# run_checks.py — SATU gerbang verifikasi (worldclass: satu perintah, exit code jujur).
# Urutan: (1) evaluate.py --gate  (2) test_server.py --verbose  (3) tests/test_semantic_rerank.py
#         (4) tests/test_metamemory.py (Fase 5)  (5) tests/test_compression.py (TAIJI_COMPRESS/gzip)  (6) chunker invariant
#         (7) tests/test_rechunk_cache.py (cache inkremental rechunk_v4)
# Exit 0 hanya bila SEMUA lulus. Jalankan: python run_checks.py
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CHECKS = [
    ("Gate metrik (golden set 20q)", [sys.executable, "evaluate.py", "--gate"]),
    ("Contract test MCP (11 kasus)", [sys.executable, "test_server.py", "--verbose"]),
    ("Adaptive semantic reranker", [sys.executable, os.path.join("tests", "test_semantic_rerank.py")]),
    ("Metamemory Fase 5 (provenance/budget/dedup/batch)", [sys.executable, os.path.join("tests", "test_metamemory.py")]),
    ("Penyimpanan berambang (gzip/TAIJI_COMPRESS)", [sys.executable, os.path.join("tests", "test_compression.py")]),
    ("Chunker invariant (cap/kosong/slug)", [sys.executable, os.path.join("tests", "test_chunker_invariants.py")]),
    ("Rechunk v4 incremental cache (paritas hit/miss/dedup/skip/korup)", [sys.executable, os.path.join("tests", "test_rechunk_cache.py")]),
]

def main() -> int:
    results = []
    for title, cmd in CHECKS:
        print(f"\n{'=' * 60}\n=== {title}\n{'=' * 60}", flush=True)
        rc = subprocess.run(cmd, cwd=HERE).returncode
        results.append((title, rc == 0))

    print(f"\n{'=' * 60}\nRINGKASAN\n{'=' * 60}")
    all_ok = True
    for title, ok in results:
        print(f"  [{'LULUS' if ok else 'GAGAL'}] {title}")
        all_ok = all_ok and ok
    print("\nSEMUA LULUS" if all_ok else "\nADA YANG GAGAL")
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
