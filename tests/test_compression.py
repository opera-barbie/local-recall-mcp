# -*- coding: utf-8 -*-
"""Stage B: penyimpanan berambang — plain .json default, .json.gz hanya lewat gerbang ambang/override.

Bukti: (a) auto plain di bawah ambang & gz di atasnya (5000 chunk / 50jt char),
(b) override TAIJI_COMPRESS=1/0, (c) determinisme byte mtime=0,
(d) invarian format-aktif-tunggal, (e) _maybe_reload lintas plain<->gz dua arah.
Env TAIJI_COMPRESS dibaca dinamis di _save; semua toggle di test ini direstore (Amendemen 2)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_prev_embed = os.environ.get("TAIJI_EMBEDDING")
os.environ["TAIJI_EMBEDDING"] = "hash"  # deterministik, hindari fastembed di proses test

import taiji_vectordb as tv  # DATA_DIR modul-level: dipatch per kasus, direstore di akhir

_orig_data_dir = tv.DATA_DIR
FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  <- {detail}" if detail and not cond else ""))
    if not cond:
        FAIL.append(name)


class _Env:
    """Set env sementara dengan restore terjamin (anti-polusi antar-check)."""
    def __init__(self, **kw):
        self.kw, self.prev = kw, {}

    def __enter__(self):
        for k in self.kw:
            self.prev[k] = os.environ.get(k)
        os.environ.update(self.kw)
        return self

    def __exit__(self, *exc):
        for k, v in self.prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _fresh_db(data_dir):
    tv.DATA_DIR = str(data_dir)
    return tv.TaijiVectorDB()


def _seed(db, label):
    db.learn_batch([(f"dokumen uji kompresi {label} satu dua tiga", {"slug": f"uji/{label}1"}),
                    (f"dokumen uji kompresi {label} empat lima enam", {"slug": f"uji/{label}2"})])


try:
    print("=== (a) auto: plain di bawah ambang, gz di atas ambang ===")
    with tempfile.TemporaryDirectory(prefix="taiji_gz_") as td:
        d = Path(td)
        with _Env(TAIJI_COMPRESS="auto"):
            db = _fresh_db(d)
            _seed(db, "a")
            check("a1 auto kecil -> texts.json ada", (d / "texts.json").exists())
            check("a2 auto kecil -> texts.json.gz TIDAK ada", not (d / "texts.json.gz").exists())
            check("a3 _use_gzip 10 chunk = False", tv._use_gzip(["x"] * 10) is False)
            check("a4 _use_gzip 5001 chunk = True", tv._use_gzip(["x"] * 5001) is True)
            check("a5 _use_gzip 50jt+1 char = True", tv._use_gzip(["a" * 50_000_001]) is True)
            # Lewati ambang chunk lewat _save langsung (tanpa embed 5001 teks)
            import numpy as _np
            db.texts = ["teks uji ambang"] * 5001
            db.metas = [{}] * 5001
            db.vectors = [_np.zeros((2, db.dim), dtype=_np.float32)] * 5001
            db.word_vecs = {}
            db._save()
            check("a6 auto >5000 chunk -> texts.json.gz ada", (d / "texts.json.gz").exists())
            check("a7 auto >5000 chunk -> plain hilang (invarian d)", not (d / "texts.json").exists())
            db2 = _fresh_db(d)
            check("a8 korpus gz termuat utuh 5001", len(db2.texts) == 5001)

    print("=== (b) override 1/0 + (d) invarian tunggal dua arah ===")
    with tempfile.TemporaryDirectory(prefix="taiji_gz_") as td:
        d = Path(td)
        with _Env(TAIJI_COMPRESS="0"):
            db = _fresh_db(d)
            _seed(db, "b")
        check("b1 env=0 -> plain ada, gz tidak", (d / "texts.json").exists() and not (d / "texts.json.gz").exists())
        with _Env(TAIJI_COMPRESS="1"):
            _seed(db, "b2")
        check("b2 env=1 -> gz ada, plain lenyap", (d / "texts.json.gz").exists() and not (d / "texts.json").exists())
        check("b3 pasangan metas ikut gz", (d / "metas.json.gz").exists() and not (d / "metas.json").exists())
        with _Env(TAIJI_COMPRESS="0"):
            _seed(db, "b3")
        check("b4 env=0 lagi -> plain ada, gz lenyap",
              (d / "texts.json").exists() and not (d / "texts.json.gz").exists())
        check("b5 env ter-restore setelah blok", "TAIJI_COMPRESS" not in os.environ)

    print("=== (c) determinisme byte (mtime=0) ===")
    with tempfile.TemporaryDirectory(prefix="taiji_gz_") as td:
        d = Path(td)
        with _Env(TAIJI_COMPRESS="1"):
            db = _fresh_db(d)
            _seed(db, "c")
            b1 = (d / "texts.json.gz").read_bytes()
            db._save()
            b2 = (d / "texts.json.gz").read_bytes()
            check("c1 dua save identik -> byte gz identik", b1 == b2)
            check("c2 isi gz terbaca = isi RAM",
                  tv.read_json_maybe_gzip(tv.resolve_texts_path(str(d))) == db.texts)

    print("=== (e) _maybe_reload lintas plain<->gz ===")
    with tempfile.TemporaryDirectory(prefix="taiji_gz_") as td:
        d = Path(td)
        with _Env(TAIJI_COMPRESS="0"):
            db1 = _fresh_db(d)
            _seed(db1, "e")
        with _Env(TAIJI_COMPRESS="1"):
            db2 = _fresh_db(d)  # instance kedua: penulis "swap" format gz
            db2.learn_batch([("penanda unik zeta gz satu", {"slug": "uji/gz"})])
        db1.ask("penanda unik zeta", top_k=3)  # memicu _maybe_reload
        check("e1 reload plain->gz memuat teks baru", any("zeta" in t for t in db1.texts))
        with _Env(TAIJI_COMPRESS="0"):
            db2.learn_batch([("penanda unik omega plain dua", {"slug": "uji/plain"})])
        db1.ask("penanda unik omega", top_k=3)
        check("e2 reload gz->plain memuat teks baru", any("omega" in t for t in db1.texts))
        check("e3 state path aktif = plain lagi", str(db1._texts_path).endswith("texts.json"))
finally:
    tv.DATA_DIR = _orig_data_dir
    if _prev_embed is None:
        os.environ.pop("TAIJI_EMBEDDING", None)
    else:
        os.environ["TAIJI_EMBEDDING"] = _prev_embed
    os.environ.pop("TAIJI_COMPRESS", None)

print()
if FAIL:
    print(f"FAILED: {FAIL}")
    sys.exit(1)
print("ALL CHECKS PASSED")
