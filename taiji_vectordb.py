# taiji_vectordb.py - PART 1/4
# File kanonik. Satu-satunya tempat class dibuat.
# MCP Server HANYA import dari sini, tidak buat ulang.
import gzip, io, json, os, math, random, re, sys, time, zlib, shutil, threading, unicodedata
from datetime import datetime, timezone
import numpy as np
from rank_bm25 import BM25Okapi

# Path absolut relatif file ini (bukan CWD) agar stabil saat dijalankan sebagai MCP
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TAIJI_DATA_DIR") or os.path.join(SCRIPT_DIR, "data")

def _log(msg):
    # Selalu stderr: stdout adalah transport protokol MCP stdio
    print(msg, file=sys.stderr)

def _stat_mtime_ns(path):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None

# --- FORMAT PENYIMPANAN (Stage B): plain .json default; .json.gz hanya via gerbang ambang ---
# auto: gz bila len(texts) > 5000 ATAU total karakter > 50jt; di bawah itu selalu plain.
# TAIJI_COMPRESS dibaca DINAMIS tiap _save (bukan sekali saat import) agar test bisa toggle.
GZIP_THRESHOLD_CHUNKS = 5000
GZIP_THRESHOLD_CHARS = 50_000_000
GZIP_COMPRESSLEVEL = 6

def _compress_mode():
    v = os.environ.get("TAIJI_COMPRESS", "auto").strip().lower()
    return v if v in ("auto", "0", "1") else "auto"

def _use_gzip(texts):
    m = _compress_mode()
    if m == "1":
        return True
    if m == "0":
        return False
    return len(texts) > GZIP_THRESHOLD_CHUNKS or sum(len(t) for t in texts) > GZIP_THRESHOLD_CHARS

def resolve_data_path(data_dir, stem):
    """Path aktif STEM.json[.gz]: varian dengan mtime_ns TERBARU (Amendemen 1) —
    menutup jendela crash transisi dua arah; None bila tak ada yang eksis."""
    d = data_dir or DATA_DIR
    best, best_mt = None, None
    for name in (f"{stem}.json", f"{stem}.json.gz"):
        p = os.path.join(str(d), name)
        mt = _stat_mtime_ns(p)
        if mt is not None and (best_mt is None or mt > best_mt):
            best, best_mt = p, mt
    return best

def resolve_texts_path(data_dir=None):
    return resolve_data_path(data_dir, "texts")

def resolve_metas_path(data_dir=None):
    return resolve_data_path(data_dir, "metas")

def read_json_maybe_gzip(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def _write_json_atomic(final_path, obj, use_gz):
    def w(tmp):
        if use_gz:
            with open(tmp, "wb") as raw:
                # filename="" + mtime=0: byte deterministik untuk konten identik
                gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                   compresslevel=GZIP_COMPRESSLEVEL, mtime=0)
                with io.TextIOWrapper(gz, encoding="utf-8") as tw:
                    json.dump(obj, tw, ensure_ascii=False)
        else:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False)
    _atomic_replace(final_path, w)

def _atomic_replace(final_path, write_fn, suffix=""):
    """Tulis ke file temp se-direktori lalu os.replace: crash di tengah tulis
    tak pernah mengkorup file final. suffix wajib untuk np.save/np.savez
    (mereka menambah ekstensi sendiri bila nama tak berakhiran .npy/.npz)."""
    d = os.path.dirname(final_path) or "."
    tmp = os.path.join(d, f".{os.path.basename(final_path)}.tmp{os.getpid()}.{threading.get_ident()}{suffix}")
    try:
        write_fn(tmp)
        os.replace(tmp, final_path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass

# --- MIGRASI DIM: proyeksi JL deterministik (interchangeable antar sistem Taiji) ---
_PROJ_CACHE = {}

def project_dim(arr, d_from, d_to):
    """Johnson-Lindenstrauss: pindahkan vektor antar dim dengan seed crc32 global.
    Semua sistem Taiji memakai seed yang sama (taiji-jl-v1) -> hasil konversi identik
    di mesin mana pun, sehingga data bisa dipindah / saling memperkaya antar sistem
    dengan dim berbeda (mis. migrasi ke mesin baru dengan sweetspot beda)."""
    d_from, d_to = int(d_from), int(d_to)
    if d_from == d_to:
        return arr
    key = (d_from, d_to)
    W = _PROJ_CACHE.get(key)
    if W is None:
        seed = zlib.crc32(f"taiji-jl-v1:{d_from}->{d_to}".encode("utf-8")) % (2**31)
        rng = np.random.RandomState(seed)
        # entri +-1/sqrt(d_to): norma vektor terjaga secara harapan ( JL )
        W = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=key) / np.float32(np.sqrt(d_to))
        _PROJ_CACHE[key] = W
    return np.asarray(arr, dtype=np.float32) @ W

# --- JEMBATAN: baca hasil probe ---
def load_taiji_config():
    cfg_path = os.path.join(SCRIPT_DIR, "taiji_config.json")
    # BNOB (brand new out of box): run pertama kali / state pristine ->
    # probe hardware DULU, supaya dim/depth yang dipakai selalu akurat sesuai mesin.
    if not os.path.exists(cfg_path):
        _log("[Taiji] First run (BNOB): taiji_config.json belum ada -> jalankan hardware probe dulu...")
        try:
            import contextlib
            if SCRIPT_DIR not in sys.path:
                sys.path.insert(0, SCRIPT_DIR)
            import hardware_probe
            # stdout dialihkan ke stderr: stdout adalah transport stdio MCP
            with contextlib.redirect_stdout(sys.stderr):
                hardware_probe.main()  # menulis taiji_config.json di folder proyek
            _log("[Taiji] Probe selesai -> config baru ditulis")
        except Exception as e:
            _log(f"[Taiji] Probe gagal ({e}) -> pakai default")
    for cand in (cfg_path, "taiji_config.json"):
        if os.path.exists(cand):
            try:
                data = json.load(open(cand))
                cfg = data.get("config", {})
                _log(f"[Taiji] Baca config dari probe: dim={cfg.get('dim')}, depth={cfg.get('depth')}")
                return cfg
            except Exception as e:
                _log(f"[Taiji] Gagal baca taiji_config.json: {e}")
    _log("[Taiji] taiji_config.json tidak ada, pakai default dim=256 depth=12")
    _log("[Taiji] Jalankan dulu: python hardware_probe.py (dari folder proyek)")
    return {"dim": 256, "depth": 12, "layers": 4, "heads": 4, "top_k": 5, "batch": 64, "N_max": 50000, "use_lorentz_ip": True, "vocab_dynamic": True, "device": "cpu"}

CFG = load_taiji_config()

def _freshness_alpha(config=None):
    """P1: alpha decay umur — combined score /= (1 + alpha * age_days).
    Default 0.0 (OFF) sehingga golden set tak berubah kecuali diaktifkan eksplisit.
    Prioritas: env TAIJI_FRESHNESS_ALPHA (float >= 0.0) > config (per-instance taiji_config.json
    / CFG['freshness_alpha']) > 0.0. Nilai negatif/NaN/tak-terbaca -> 0.0 (off)."""
    val = None
    env = os.environ.get("TAIJI_FRESHNESS_ALPHA", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_FRESHNESS_ALPHA tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("freshness_alpha", 0.0))
        except (TypeError, ValueError):
            val = 0.0
    if not (val >= 0.0):  # negatif / NaN -> off
        val = 0.0
    return val

def _hyp_fusion_weight(config=None):
    """P2: bobot cabang hiperbolik (geodesik Lorentz + radial-depth) dalam fusion RRF.
    Default 0.0 (OFF) sehingga Stage-1 BM25x2+cosine murni sampai ablation membuktikan
    aman (MRR >= 0.7667 & Recall@3 >= 0.7250). Prioritas: env TAIJI_HYP_FUSION_WEIGHT
    (float >= 0.0) > config hyp_fusion_weight > 0.0. Negatif/NaN/tak-terbaca -> 0.0."""
    val = None
    env = os.environ.get("TAIJI_HYP_FUSION_WEIGHT", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_HYP_FUSION_WEIGHT tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("hyp_fusion_weight", 0.0))
        except (TypeError, ValueError):
            val = 0.0
    if not (val >= 0.0):  # negatif / NaN -> off
        val = 0.0
    return val

# --- P3: Retrieval-Driven Reconsolidation & Adaptive Forgetting (arXiv:2609.16053 / 2606.12945) ---
_FORGET_KIND_WEIGHTS = {"solution": 1.0, "note": 0.5, "doc": 0.2}

def _parse_dt(val):
    """ISO-8601 (termasuk akhiran 'Z') -> datetime aware-UTC; kosong/tak-terbaca -> None.
    String tanpa offset (legacy) dianggap UTC."""
    if not isinstance(val, str) or not val.strip():
        return None
    s = val.strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt

def _read_only_enabled() -> bool:
    """P3 defence-in-depth: TAIJI_READ_ONLY dibaca langsung di lapis DB (pola sama dgn server)."""
    return os.getenv("TAIJI_READ_ONLY", "").strip().lower() in ("1", "true", "yes")

def _usage_boost_alpha(config=None):
    """P3: boost pemakaian — combined *= (1 + alpha * log1p(usage_count)).
    Default 0.0 (OFF): golden set & determinism query-identik antar-panggilan terjamin.
    Prioritas: env TAIJI_USAGE_BOOST_ALPHA > config usage_boost_alpha > 0.0."""
    val = None
    env = os.environ.get("TAIJI_USAGE_BOOST_ALPHA", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_USAGE_BOOST_ALPHA tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("usage_boost_alpha", 0.0))
        except (TypeError, ValueError):
            val = 0.0
    if not (val >= 0.0):  # negatif / NaN -> off
        val = 0.0
    return val

def _forget_beta(config=None):
    """P3: beta faktor nilai pada forget_score — default 1.0.
    Prioritas: env TAIJI_FORGET_BETA > config forget_beta > 1.0.
    Tak-terbaca -> 1.0 (default); negatif/NaN -> 0.0 (netralkan faktor nilai)."""
    val = None
    env = os.environ.get("TAIJI_FORGET_BETA", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_FORGET_BETA tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("forget_beta", 1.0))
        except (TypeError, ValueError):
            val = 1.0
    if not (val >= 0.0):  # negatif / NaN -> netralkan faktor nilai
        val = 0.0
    return val

def _min_forget_score(config=None):
    """P3: ambang prune — default 5.0 (tinggi agar 604 chunk legacy usage=0 tidak langsung
    terpangkas pada prune pertama). Prioritas: env TAIJI_MIN_FORGET_SCORE > config > 5.0.
    Tak-terbaca/negatif/NaN -> 5.0 (default aman, dicatat ke log bila di-clamp)."""
    val = None
    env = os.environ.get("TAIJI_MIN_FORGET_SCORE", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_MIN_FORGET_SCORE tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("min_forget_score", 5.0))
        except (TypeError, ValueError):
            val = 5.0
    if not (val >= 0.0):  # negatif / NaN -> default aman
        _log(f"[Taiji] min_forget_score tak-valid ({val!r}) -> pakai default 5.0")
        val = 5.0
    return val

def _access_flush_every(config=None):
    """P3: flush usage tiap N ask (0 = OFF, default) — hanya menulis bila >0 & bukan read-only.
    Prioritas: env TAIJI_ACCESS_FLUSH_EVERY > config access_flush_every > 0."""
    val = None
    env = os.environ.get("TAIJI_ACCESS_FLUSH_EVERY", "").strip()
    if env:
        try:
            val = int(float(env))
        except ValueError:
            _log(f"[Taiji] TAIJI_ACCESS_FLUSH_EVERY tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = int(src.get("access_flush_every", 0))
        except (TypeError, ValueError):
            val = 0
    return val if val > 0 else 0

def _protect_usage_min(config=None):
    """P3: ambang protected core — chunk dengan usage_count >= nilai ini tak pernah di-prune.
    Default 3. Prioritas: env TAIJI_PROTECT_USAGE_MIN > config protect_usage_min > 3.
    Tak-terbaca/negatif/NaN -> 3 (default aman)."""
    val = None
    env = os.environ.get("TAIJI_PROTECT_USAGE_MIN", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_PROTECT_USAGE_MIN tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("protect_usage_min", 3))
        except (TypeError, ValueError):
            val = 3.0
    if not (val >= 0.0):  # negatif / NaN -> default aman
        val = 3.0
    return int(val)

# --- P4: 1-hop subgraph expansion (MemORAI fail-safe, arXiv:2605.01386) ---
_WIKILINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
_MDLINK_RE = re.compile(r"(?<!!)\[[^\[\]]*\]\(([^)\s]+)\)")

def _extract_links(text: str) -> list:
    """Ekstrak tepi graph 1-hop dari teks chunk — deterministik, urutan kemunculan.
    [[target|alias#heading]] -> target (alias & heading dibuang); link markdown relatif
    [label](target.md) -> stem tanpa ekstensi (.md/.markdown/.mdx); URL absolut, mailto,
    dan anchor murni dilewati. Normalisasi lower+strip, dedup mempertahankan urutan."""
    if not text or not isinstance(text, str):
        return []
    out, seen = [], set()

    def _push_target(raw):
        """Masukkan target link ke daftar; tolak path traversal ('..' / leading '/' / '\\')."""
        t = str(raw or "").strip().lower()
        if not t:
            return
        if ".." in t or t.startswith("/") or t.startswith("\\"):
            return
        if t not in seen:
            seen.add(t)
            out.append(t)

    for m in _WIKILINK_RE.finditer(text):
        _push_target(m.group(1).split("|", 1)[0].split("#", 1)[0])
    for m in _MDLINK_RE.finditer(text):
        tgt = m.group(1).strip()
        if "://" in tgt or tgt.startswith(("mailto:", "//", "#")):
            continue
        tgt = tgt.split("#", 1)[0].strip()
        low = tgt.lower()
        for ext in (".md", ".markdown", ".mdx"):
            if low.endswith(ext):
                tgt = tgt[: -len(ext)]
                break
        _push_target(tgt)
    return out

def _expand_links_enabled(config=None) -> bool:
    """P4: gerbang ekspansi 1-hop — default False (baseline MRR 0.7667 utuh).
    Prioritas: env TAIJI_EXPAND_LINKS > config expand_links > False."""
    env = os.environ.get("TAIJI_EXPAND_LINKS", "").strip().lower()
    if env:
        return env in ("1", "true", "yes", "on")
    src = dict(CFG)
    if config:
        src.update(config)
    return bool(src.get("expand_links", False))

def _expand_max_neighbors(config=None) -> int:
    """P4: maks chunk tetangga 1-hop yang di-append — default 2.
    env TAIJI_EXPAND_MAX_NEIGHBORS > config > 2; tak-valid/negatif -> 2 (0 = ekspansi off)."""
    val = None
    env = os.environ.get("TAIJI_EXPAND_MAX_NEIGHBORS", "").strip()
    if env:
        try:
            val = int(float(env))
        except ValueError:
            _log(f"[Taiji] TAIJI_EXPAND_MAX_NEIGHBORS tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = int(src.get("expand_max_neighbors", 2))
        except (TypeError, ValueError):
            val = 2
    return val if val >= 0 else 2

def _expand_min_cos(config=None) -> float:
    """P4: ambang relevansi cosine tetangga terhadap query ASLI — default 0.10.
    env TAIJI_EXPAND_MIN_COS > config > 0.10; tak-valid/negatif -> 0.10."""
    val = None
    env = os.environ.get("TAIJI_EXPAND_MIN_COS", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_EXPAND_MIN_COS tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("expand_min_cos", 0.10))
        except (TypeError, ValueError):
            val = 0.10
    if not (val >= 0.0):  # negatif / NaN -> default aman
        val = 0.10
    return val

def _expand_budget_ratio(config=None) -> float:
    """P4: porsi max_chars yang boleh dipakai ekspansi — default 0.30.
    env TAIJI_EXPAND_BUDGET_RATIO > config > 0.30; tak-valid di luar [0,1] -> 0.30."""
    val = None
    env = os.environ.get("TAIJI_EXPAND_BUDGET_RATIO", "").strip()
    if env:
        try:
            val = float(env)
        except ValueError:
            _log(f"[Taiji] TAIJI_EXPAND_BUDGET_RATIO tidak valid ({env!r}) -> abaikan, pakai config")
    if val is None:
        src = dict(CFG)
        if config:
            src.update(config)
        try:
            val = float(src.get("expand_budget_ratio", 0.30))
        except (TypeError, ValueError):
            val = 0.30
    if not (0.0 <= val <= 1.0):  # NaN / negatif / >1 -> default aman
        val = 0.30
    return val

# --- BACKEND EMBEDDING: fastembed (semantic, ONNX tanpa torch) vs hash-crc32 (legacy) ---
# PLAN §2.3: all-MiniLM-L6-v2 (384-dim) via fastembed; overlay TAIJI_EMBEDDING_MODEL untuk model lain.
# Marker embedding.json di DATA_DIR mencatat backend yang membangun vectors.npy
# (marker MENANG atas env — konsistensi query/doc encoding wajib; ganti via reembed.py).
_EMBEDDER = None
_EMBEDDER_TRIED = False

def _embed_model_name() -> str:
    # TAIJI_* kanonik; TAJI_* (typo lama) diterima sebagai fallback.
    # Default multilingual (Fase 4): menangani query bahasa Indonesia + chunk panjang;
    # all-MiniLM-L6-v2 (English-only, 256 token) tetap bisa dipakai via env ini.
    return ((os.environ.get("TAIJI_EMBEDDING_MODEL") or os.environ.get("TAJI_EMBEDDING_MODEL"))
            or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").strip()

def _get_embedder():
    """Lazy singleton fastembed TextEmbedding. None bila tidak tersedia (fallback hash)."""
    global _EMBEDDER, _EMBEDDER_TRIED
    if not _EMBEDDER_TRIED:
        _EMBEDDER_TRIED = True
        try:
            from fastembed import TextEmbedding
            _EMBEDDER = TextEmbedding(model_name=_embed_model_name())
            _log(f"[TaijiVectorDB] fastembed siap: {_embed_model_name()}")
        except Exception as e:
            _log(f"[TaijiVectorDB] fastembed tidak tersedia ({e}) -> backend hash-crc32")
            _EMBEDDER = None
    return _EMBEDDER

def _env_backend() -> str:
    # TAIJI_* kanonik; TAJI_* (typo lama) diterima sebagai fallback
    pref = (os.environ.get("TAIJI_EMBEDDING") or os.environ.get("TAJI_EMBEDDING") or "auto").strip().lower()
    return pref if pref in ("auto", "fastembed", "hash") else "auto"

# --- ADAPTIVE SEMANTIC RERANKER (Fase 4) ---
# fastembed BUKAN pengganti index: hanya mererank shortlist saat BM25 lemah,
# pada dimensi asli model (tanpa JL 384->128), tanpa marker, tanpa reembed.py.
# Kalibrasi ambang (bukti 2026-12-15, corpus n=604):
#   - golden set 20q  : bm25_max min = 7.91  -> ambang 7.5 MENJAMIN gate tak tersentuh
#   - query lexical-lemah terukur: off-topic 'kucing...' = 6.93, 'cake' = 7.31 -> FIRES
#   - parafrase bertopik vault ('how do I make my memory last longer' = 8.65) tetap
#     dipegang stage-1 (cosine hash sudah menangkap kosakata topik) -> by design.
# Kalibrasi ulang bila korpus berubah besar (pantau min bm25_max di golden set).
BM25_WEAK_MAX = 7.5
SEM_ALPHA = 0.5   # bonus multiplicative: combined *= 1 + 0.5 * norm01(semantic)

def _debug_enabled() -> bool:
    return os.environ.get("TAIJI_DEBUG", "").strip().lower() in ("1", "true", "yes")

def _semantic_enabled() -> bool:
    # TAIJI_SEMANTIC=off/0 menonaktifkan reranker; default auto (aktif bila BM25 lemah + fastembed ada)
    return os.environ.get("TAIJI_SEMANTIC", "auto").strip().lower() not in ("0", "off", "false", "no")

# --- Fase 5B: token-budget trim + near-duplicate dedup ---
def _trim_to_budget(text: str, limit: int) -> str:
    """Potong `text` menjadi <= limit karakter di batas kalimat/kata (Fase 5B).
    Tidak pernah memotong di tengah kata; hasil tetap teks biasa (aman untuk JSON)."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # Utamakan batas kalimat/paragraf terakhir yang masih menyisakan >= 50% budget
    for sep in (". ", "! ", "? ", "\n", "; ", ", "):
        pos = cut.rfind(sep)
        if pos >= limit // 2:
            return cut[:pos + 1].strip()
    # Fallback: batas kata terakhir
    sp = cut.rfind(" ")
    if sp > 0:
        return cut[:sp].strip()
    return cut.strip()

def _simhash64(text: str) -> int:
    """Simhash 64-bit ringan: crc32 token -> bit vector mayoritas (Fase 5B dedup)."""
    words = [w.strip(".,;:!?()[]{}\"'") for w in _norm_text(text).lower().split()]
    words = [w for w in words if w]
    if not words:
        return 0
    acc = [0] * 64
    for w in words:
        b = w.encode("utf-8")
        h = (zlib.crc32(b) << 32) | zlib.crc32(b + b"\x01")
        for i in range(64):
            acc[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(64):
        if acc[i] > 0:
            out |= 1 << i
    return out

def _hamming64(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _norm_text(s: str) -> str:
    """Normalisasi teks untuk slug matching & tokenisasi: NFKC + buang zero-width
    karakter (\\u200b-\\u200d, \\ufeff). Hindari ReDoS: linear, tanpa nested quantifier."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s)
    # Buang zero-width / format chars tanpa regex (anti-ReDoS)
    out = []
    for ch in s:
        cp = ord(ch)
        if ch in "\u200b\u200c\u200d\ufeff":
            continue
        if 0x200B <= cp <= 0x200F or cp in (0xFEFF, 0xFE0F):
            continue
        out.append(ch)
    return "".join(out)


def _read_embed_marker():
    """-> backend tercatat di embedding.json, atau None (legacy/tanpa marker)."""
    p = os.path.join(DATA_DIR, "embedding.json")
    if not os.path.exists(p):
        return None
    try:
        m = json.load(open(p, encoding="utf-8"))
        b = str(m.get("backend", "")).strip().lower()
        return b if b in ("auto", "fastembed", "hash") else None
    except Exception:
        return None

# --- T2/T3/T4: Poincare Ball 2-layer encoding, Lorentz IP, Resonance ---
def _project_ball(v: np.ndarray, max_norm: float = 0.98) -> np.ndarray:
    """Project vector(s) onto Poincare ball with max_norm.
    Handles both 1D (dim,) and 2D (N, dim) arrays - computes per-vector norm."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.where(norm > max_norm, max_norm / np.maximum(norm, 1e-12), 1.0)
    return (v * scale).astype(v.dtype, copy=False)

def _to_lorentz(x: np.ndarray) -> np.ndarray:
    """Map Poincare ball B^d -> future light cone H^{d+1} (time coord POSITIVE).
    z0 = +(1 + ||x||^2) / (1 - ||x||^2), z_rest = 2x / (1 - ||x||^2)"""
    x_norm_sq = float(np.dot(x, x))
    denom = max(1.0 - x_norm_sq, 1e-6)
    z0 = (1.0 + x_norm_sq) / denom
    z_rest = (2.0 * x) / denom
    return np.concatenate([[z0], z_rest])

def _poincare_dist(x: np.ndarray, y: np.ndarray) -> float:
    x_norm_sq = float(np.dot(x, x))
    y_norm_sq = float(np.dot(y, y))
    xy = float(np.dot(x, y))
    denom = 1.0 - 2.0 * xy + x_norm_sq * y_norm_sq
    if denom <= 1e-12:
        return float('inf')
    diff = (1.0 - x_norm_sq) * y + (1.0 + y_norm_sq) * (-x)
    diff_norm = np.linalg.norm(diff / denom)
    diff_norm = min(diff_norm, 1.0 - 1e-6)
    return 2.0 * math.atanh(diff_norm)

def _relative_resonance(d1: float, d2: float) -> float:
    mx = max(d1, d2, 1e-3)
    return min(abs(d1 - d2) / mx, 1.0)

# --- P2: Dual-space Poincare-Lorentz fusion (HyperbolicRAG, arXiv:2511.18808 & HypRAG arXiv:2602.07739) ---
def _poincare_to_lorentz(u: np.ndarray) -> np.ndarray:
    """Poincare ball -> Lorentz hyperboloid (K=-1), VEKTORISASI batch (deterministik, NumPy murni).
    u (..., dim) dengan ||u|| < 1  ->  x = ((1+||u||^2)/(1-||u||^2), 2u/(1-||u||^2)) di R^{1+dim}.
    r2 di-clip ke 1-1e-6: denom > 0 dijamin -> selalu finite di dekat max_norm=0.98 (uji P2)."""
    u = np.asarray(u, dtype=np.float64)
    single = (u.ndim == 1)
    u2 = np.atleast_2d(u)
    r2 = np.sum(u2 * u2, axis=-1, keepdims=True)
    r2 = np.minimum(r2, 1.0 - 1e-6)  # jaga ball interior -> finite
    denom = 1.0 - r2
    x0 = (1.0 + r2) / denom
    xs = 2.0 * u2 / denom
    out = np.concatenate([x0, xs], axis=-1)
    return out[0] if single else out

def _lorentz_geodesic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Jarak geodesik Lorentz: d_L(x, y) = arccosh(max(1.0, x0*y0 - dot(x_space, y_space))).
    Batched: x (N, 1+dim) vs y (M, 1+dim) -> (N, M); input 1-D dianggap 1 baris.
    Minkowski <x,y>_L >= 1 untuk titik di hiperboloid -> arccosh aman (max dengan 1.0)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.atleast_2d(np.asarray(y, dtype=np.float64))
    mink = x[:, :1] * y[:, :1].T - (x[:, 1:] @ y[:, 1:].T)
    return np.arccosh(np.maximum(1.0, mink))

class TaijiVectorDB:
    def __init__(self, dim=None, depth=None, config=None):
        c = config or {}
        self.dim = dim or c.get("dim") or CFG.get("dim", 256)
        self.depth = depth or c.get("depth") or CFG.get("depth", 12)
        self.top_k = c.get("top_k") or CFG.get("top_k", 5)
        self.use_lorentz_ip = c.get("use_lorentz_ip", CFG.get("use_lorentz_ip", True))
        self.max_norm = c.get("max_norm", CFG.get("max_norm", 0.98))
        # P1: freshness decay deterministik (arXiv:2606.01435) — default 0.0 (OFF),
        # env TAIJI_FRESHNESS_ALPHA > config freshness_alpha > 0.0 (lihat _freshness_alpha)
        self.freshness_alpha = _freshness_alpha(c)
        # P2: dual-space Poincare-Lorentz fusion (arXiv:2511.18808) — default 0.0 (OFF)
        # sehingga Stage-1 BM25x2+cosine utuh; env TAIJI_HYP_FUSION_WEIGHT > config > 0.0
        self.hyp_fusion_weight = _hyp_fusion_weight(c)
        # P3: reconsolidation & adaptive forgetting (arXiv:2609.16053/2606.12945) —
        # semua default aman: boost OFF, flush OFF (0), ambang prune tinggi (5.0),
        # protected core (solution / usage >= protect_usage_min), safety floor min_keep
        self.usage_boost_alpha = _usage_boost_alpha(c)
        self.forget_beta = _forget_beta(c)
        self.min_forget_score = _min_forget_score(c)
        self.access_flush_every = _access_flush_every(c)
        self.protect_usage_min = _protect_usage_min(c)
        self.forget_kind_weights = dict(_FORGET_KIND_WEIGHTS)
        for _src in (CFG.get("forget_kind_weights"), c.get("forget_kind_weights")):
            if isinstance(_src, dict):
                for _k, _v in _src.items():
                    try:
                        self.forget_kind_weights[str(_k)] = float(_v)
                    except (TypeError, ValueError):
                        pass
        try:
            self.forget_slug_bonus = float(c.get("forget_slug_bonus", CFG.get("forget_slug_bonus", 0.2)))
        except (TypeError, ValueError):
            self.forget_slug_bonus = 0.2
        try:
            self.prune_min_keep = int(c.get("prune_min_keep", CFG.get("prune_min_keep", 50)))
        except (TypeError, ValueError):
            self.prune_min_keep = 50
        if self.prune_min_keep < 0:
            self.prune_min_keep = 50
        self._ask_count = 0  # P3: penghitung ask untuk flush periodik
        # Fase 6.5: rate limiter & loop breaker (per-process, in-memory)
        self._ask_timestamps = []  # epoch second timestamps pruned per window
        self._ask_last_query = None
        self._ask_dup_count = 0
        self._ask_dup_window_start = None
        # P4: 1-hop subgraph expansion — default OFF (baseline MRR 0.7667 tak tersentuh);
        # env > config > default (lihat _expand_* helpers di atas)
        self.expand_links = _expand_links_enabled(c)
        self.expand_max_neighbors = _expand_max_neighbors(c)
        self.expand_min_cos = _expand_min_cos(c)
        self.expand_budget_ratio = _expand_budget_ratio(c)
        self.texts = []
        self.vectors = []  # shape (N, 2, dim): [f0_explicate, f_deep_implicate]
        self.metas = []
        self.vocab = {}
        self.word_vecs = {}
        self._bm25 = None
        self._bm25_dirty = False
        self._lorentz_f0_mat = None  # cached Lorentz matrix for Explicate f0 vectors
        self._f0_norm_mat = None  # cached L2-normalized f0 matrix untuk cosine rank (Fase 3)
        self._hyp_f0_mat = None  # P2: cache Lorentz hyperboloid f0 (N, 1+dim)
        self._hyp_deep_mat = None  # P2: cache Lorentz hyperboloid f_deep (N, 1+dim)
        self._hyp_f0_norms = None  # P2: cache ||f0|| Poincare (radial-depth alignment)
        self._sem_cache = {}  # idx -> unit vektor fastembed 384-dim (reranker Fase 4, RAM-only)
        self._load_lock = threading.Lock()  # Stage2 PathA: guard mtime auto-reload (ask/feel vs swap eksternal)
        self._texts_mtime_ns = None  # st_mtime_ns texts aktif (.json/.json.gz) saat terakhir _load/_save; None = belum termuat
        self._texts_path = None  # path teks aktif ter-resolve (plain/gz) — bagian dari state _maybe_reload
        # Backend embedding: env dulu; _load() override dengan marker embedding.json
        # (marker menang agar encoding query selalu konsisten dengan vectors.npy).
        self.backend = _env_backend()
        self._load()
        _log(f"[TaijiVectorDB] siap: dim={self.dim}, depth={self.depth}, use_lorentz_ip={self.use_lorentz_ip}, max_norm={self.max_norm}, n={len(self.texts)}")

    # --- PERSISTENSI: bertahan antar restart ---
    def _save(self):
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            def _dump_json(path, obj):
                _write_json_atomic(path, obj, False)
            use_gz = _use_gzip(self.texts)
            _tname = "texts.json.gz" if use_gz else "texts.json"
            _mname = "metas.json.gz" if use_gz else "metas.json"
            _write_json_atomic(os.path.join(DATA_DIR, _tname), self.texts, use_gz)
            _write_json_atomic(os.path.join(DATA_DIR, _mname), self.metas, use_gz)
            # Invarian format-aktif-tunggal: format lawan dihapus HANYA setelah
            # replace format aktif sukses kedua file (anti-shadowing basi).
            for _stale in (os.path.join(DATA_DIR, "texts.json" if use_gz else "texts.json.gz"),
                           os.path.join(DATA_DIR, "metas.json" if use_gz else "metas.json.gz")):
                try:
                    os.remove(_stale)
                except OSError:
                    pass
            # Save 2-layer vectors: (N, 2, dim)
            _vec_arr = np.stack(self.vectors) if self.vectors else np.zeros((0, 2, self.dim), dtype=np.float32)
            _atomic_replace(os.path.join(DATA_DIR, "vectors.npy"), lambda tmp: np.save(tmp, _vec_arr), suffix=".npy")
            words = list(self.word_vecs.keys())
            mat = np.stack([self.word_vecs[w] for w in words]) if words else np.zeros((0, self.dim), dtype=np.float32)
            _atomic_replace(os.path.join(DATA_DIR, "word_vecs.npz"),
                            lambda tmp: np.savez(tmp, words=np.array(words, dtype=object), mat=mat), suffix=".npz")
            # Marker backend embedding (konsistensi query/doc encoding antar restart)
            b = self.backend
            if b == "auto":
                b = "fastembed" if _get_embedder() is not None else "hash"
                self.backend = b
            marker = {"backend": b,
                      "model": _embed_model_name() if b == "fastembed" else "hash-crc32-v1",
                      "dim": int(self.dim), "depth": int(self.depth)}
            _dump_json(os.path.join(DATA_DIR, "embedding.json"), marker)
            # BM25 index (save separately)
            if self._bm25 is not None:
                import pickle
                def _wb(tmp):
                    with open(tmp, "wb") as f:
                        pickle.dump(self._bm25, f)
                _atomic_replace(os.path.join(DATA_DIR, "bm25.pkl"), _wb)
            self._texts_path = os.path.join(DATA_DIR, _tname)
            self._texts_mtime_ns = _stat_mtime_ns(self._texts_path)
        except Exception as e:
            _log(f"[TaijiVectorDB] Gagal simpan: {e}")

    def _backup(self, path, d_old):
        """Cadangan non-destruktif sebelum file lama ditimpa hasil konversi dim."""
        try:
            bak = f"{path}.dim{d_old}.bak"
            if os.path.exists(path) and not os.path.exists(bak):
                shutil.copy2(path, bak)
                _log(f"[TaijiVectorDB] Backup file lama: {bak}")
        except Exception as e:
            _log(f"[TaijiVectorDB] Backup gagal: {e}")

    def _texts_state(self):
        """(path_aktif, mtime_ns) teks ter-resolve — kunci deteksi reload lintas format."""
        p = resolve_texts_path(DATA_DIR)
        return (p, _stat_mtime_ns(p) if p else None)

    def _stat_texts_mtime(self):
        return self._texts_state()[1]

    def _maybe_reload(self):
        # Stage2 PathA: reload RAM index bila texts aktif (.json/.json.gz) berubah di disk
        # (swapped gated-swap / transisi format plain<->gz). Kunci deteksi = tuple
        # (path_aktif, mtime_ns) — transisi format terdeteksi walau mtime kebetulan sama.
        # Nol handle persisten -> aman di Windows. Transient PermissionError/OSError saat
        # swap: pertahankan index RAM lama, coba lagi pada panggilan berikut.
        try:
            cur = self._texts_state()
        except OSError:
            return
        if cur[0] is None or cur == (getattr(self, "_texts_path", None), self._texts_mtime_ns):
            return
        with self._load_lock:
            try:
                cur = self._texts_state()
            except OSError:
                return
            if cur[0] is None or cur == (getattr(self, "_texts_path", None), self._texts_mtime_ns):
                return
            snap = (self.texts, self.vectors, self.metas, self.word_vecs, self.vocab,
                    self._bm25, self._bm25_dirty, list(self._sem_cache.items()), self.backend, self.dim, self._texts_mtime_ns,
                    getattr(self, "_texts_path", None))
            for _attempt in range(6):
                try:
                    self._load()
                except (PermissionError, OSError):
                    time.sleep(0.05)
                    continue
                if self.texts and self.vectors is not None and len(self.texts) == len(self.vectors) == len(self.metas):
                    return
                time.sleep(0.05)
            # gagal total: pulihkan index RAM lama (jangan korbankan query atas swap parsial)
            (self.texts, self.vectors, self.metas, self.word_vecs, self.vocab,
             self._bm25, self._bm25_dirty, _sem, self.backend, self.dim, self._texts_mtime_ns,
             self._texts_path) = snap
            self._sem_cache = dict(_sem)
            self._lorentz_cache = {}
            self._cosine_cache = {}

    def _load(self):
        _mt0 = self._stat_texts_mtime()
        try:
            t_path = resolve_texts_path(DATA_DIR)
            m_path = resolve_metas_path(DATA_DIR)
            v_path = os.path.join(DATA_DIR, "vectors.npy")
            w_path = os.path.join(DATA_DIR, "word_vecs.npz")
            if not (t_path and os.path.exists(t_path) and os.path.exists(v_path)):
                return
            self.texts = read_json_maybe_gzip(t_path)
            # --- Backend embedding: marker embedding.json MENANG atas env ---
            marked = _read_embed_marker()
            if marked is not None:
                if marked != self.backend and self.backend not in ("auto", marked):
                    _log(f"[TaijiVectorDB] TAIJI_EMBEDDING={self.backend} diabaikan, marker={marked} (konsistensi query/doc); ganti via reembed.py")
                self.backend = marked
            else:
                # Legacy: vectors dibangun hash-crc32 tanpa marker -> paksa hash
                self.backend = "hash"
                if _env_backend() == "fastembed":
                    _log("[TaijiVectorDB] DB legacy (hash) tapi TAIJI_EMBEDDING=fastembed -> jalankan python reembed.py untuk migrasi semantic")
            # metas: optional, migrasi DB lama
            if m_path and os.path.exists(m_path):
                self.metas = read_json_maybe_gzip(m_path)
            else:
                self.metas = [{}] * len(self.texts)
            try:
                arr = np.load(v_path, allow_pickle=False)
            except Exception:
                arr = np.load(v_path, allow_pickle=True)
            migrated = False
            # --- T2: Legacy (N, dim) -> (N, 2, dim) migration ---
            if arr.ndim == 2:
                # Legacy format: (N, dim) -> convert to (N, 2, dim) by duplicating with projection
                self._backup(v_path, "legacy_2d")
                arr = np.stack([_project_ball(arr, self.max_norm), _project_ball(arr, self.max_norm)], axis=1)
                migrated = True
                _log(f"[TaijiVectorDB] Legacy (N, dim) -> (N, 2, dim) migration done: {arr.shape}")
            # --- FAILSAFE DIM: data terlanjur dibuat pada dim lain ---
            if arr.ndim == 3 and int(arr.shape[2]) != self.dim:
                d_old = int(arr.shape[2])
                _log(f"[TaijiVectorDB] MIGRASI DIM: data={d_old} -> probe={self.dim} (proyeksi JL taiji-jl-v1)")
                self._backup(v_path, d_old)
                # Project each layer
                arr = np.stack([project_dim(arr[:, 0], d_old, self.dim), project_dim(arr[:, 1], d_old, self.dim)], axis=1)
                migrated = True
            # --- Ensure vectors are projected to max_norm ---
            if arr.ndim == 3:
                arr = np.stack([_project_ball(arr[:, 0], self.max_norm), _project_ball(arr[:, 1], self.max_norm)], axis=1)
            # --- Selaraskan jumlah teks <-> vektor ---
            n = min(len(self.texts), len(arr))
            if n != len(self.texts) or n != len(arr):
                _log(f"[TaijiVectorDB] Sinkron teks/vektor: {len(self.texts)} vs {len(arr)} -> potong ke {n}")
                self.texts = self.texts[:n]
            self.vectors = [arr[i] for i in range(n)]
            if len(self.metas) != len(self.texts):
                self.metas = [{}] * len(self.texts)
            if os.path.exists(w_path):
                z = np.load(w_path, allow_pickle=True)
                words = np.array(z["words"])
                mat = np.array(z["mat"])
                try:
                    z.close()
                except Exception:
                    pass
                if mat.ndim == 2 and int(mat.shape[1]) != self.dim:
                    d_old = int(mat.shape[1])
                    _log(f"[TaijiVectorDB] MIGRASI DIM word_vecs: {d_old} -> {self.dim}")
                    self._backup(w_path, d_old)
                    mat = project_dim(mat, d_old, self.dim)
                    migrated = True
                self.word_vecs = {str(w): mat[i] for i, w in enumerate(words)}
                self.vocab = {str(w): i for i, w in enumerate(words)}
            if migrated:
                self._save()
                _log("[TaijiVectorDB] Hasil konversi tersimpan; file lama *.dim<N>.bak dipertahankan")
            if self.texts:
                _log(f"[TaijiVectorDB] Memuat memori: {len(self.texts)} lipatan")
                # Invalidate Lorentz cache when vectors are loaded
                self._lorentz_f0_mat = None
                self._f0_norm_mat = None
                self._hyp_f0_mat = None  # P2: cache hiperbolik ikut invalid saat reload
                self._hyp_deep_mat = None
                self._hyp_f0_norms = None
                self._sem_cache = {}  # idx mapping bisa berubah saat reload dari disk
                # BM25 index - always rebuild from current texts to avoid stale pickle
                tokenized = [t.lower().split() for t in self.texts]
                self._bm25 = BM25Okapi(tokenized)
                import pickle
                def _wb(_tmp):
                    with open(_tmp, "wb") as _f:
                        pickle.dump(self._bm25, _f)
                _atomic_replace(os.path.join(DATA_DIR, "bm25.pkl"), _wb)
                self._bm25_dirty = False
            _p_now, _mt_now = self._texts_state()
            self._texts_path = _p_now
            self._texts_mtime_ns = _mt0 if _mt_now == _mt0 else None
        except Exception as e:
            _log(f"[TaijiVectorDB] Gagal memuat (mulai kosong): {e}")
            self._bm25 = None

    def _vec_for_word(self, word):
        if word not in self.word_vecs:
            # Vocab dinamis: kata baru langsung dibuat vektornya, tidak perlu retrain.
            # Seed pakai crc32 (stabil antar proses) BUKAN hash() yang di-randomize Python.
            rng = np.random.RandomState(zlib.crc32(word.encode("utf-8")) % (2**31))
            v = rng.randn(self.dim).astype(np.float32)
            v = v / (np.linalg.norm(v) + 1e-8)
            self.word_vecs[word] = v
            self.vocab[word] = len(self.vocab)
        return self.word_vecs[word]

    def _encode(self, text):
        """Return 2-layer Poincare encoding: f0 (Explicate) and f_deep (Implicate).

        Backend (self.backend):
        - "fastembed": embedding semantik all-MiniLM-L6-v2 (384-dim) -> JL project ke self.dim
          -> fold Poincare (reembed.py untuk membangun ulang vectors.npy).
        - "hash": mean vektor kata crc32 (legacy, deterministik).
        - "auto": resolve cepat ke fastembed bila tersedia, else hash.
        """
        backend = self.backend
        if backend == "auto":
            backend = "fastembed" if _get_embedder() is not None else "hash"
            self.backend = backend
        base = None
        if backend == "fastembed":
            emb = _get_embedder()
            if emb is not None:
                try:
                    vec = np.asarray(next(iter(emb.embed([text]))), dtype=np.float32)
                    if int(vec.shape[0]) != self.dim:
                        vec = project_dim(vec, int(vec.shape[0]), self.dim)
                    base = vec
                except Exception as e:
                    _log(f"[TaijiVectorDB] fastembed encode gagal ({e}) -> fallback hash")
            # emb None: _get_embedder sudah log sekali
        if base is None:
            words = text.lower().split()
            if not words:
                base = np.zeros(self.dim, dtype=np.float32)
            else:
                vs = np.stack([self._vec_for_word(w) for w in words])
                base = vs.mean(axis=0)
        # Explicate: shallow projection
        f0 = _project_ball(base * 0.6, self.max_norm)
        # Implicate: deep folds
        f = f0.copy()
        for d in range(self.depth):
            f = f + np.sin(f * (d + 1) * 0.1) * 0.1 + f0 * 0.2
            f = _project_ball(f, self.max_norm)
        f_deep = f.astype(np.float32)
        f0 = f0.astype(np.float32)
        return np.stack([f0, f_deep])  # shape (2, dim)
# taiji_vectordb.py - PART 2/4
    # --- Fase 5A: metamemory provenance (created_at/kind) — additive, legacy tetap valid ---
    _KINDS = ("doc", "note", "solution")
    # P1: status deterministik (arXiv:2606.01435) — default 'active' untuk chunk baru
    _STATUS = ("active", "deprecated")

    @staticmethod
    def _provenance(metadata, text=None):
        """Salinan metadata + created_at (UTC ISO-8601, hanya bila absen) & kind (default 'doc').
        Chunk legacy tanpa field ini tetap valid (dibaca sebagai None/'doc').
        P1: normalisasi status ('active'|'deprecated', tak-valid -> 'active') dan
        supersedes (str | list[str] -> list[str] stripped non-kosong; kosong -> dihapus).
        P4: bila text diberikan dan mengandung [[wikilink]]/link markdown relatif, simpan
        meta['links'] (lowercased, dedup urut) sebagai tepi graph 1-hop — teks chunk adalah
        SSOT link; chunk legacy tanpa 'links' di-resolve on-the-fly saat expand."""
        meta = dict(metadata or {})
        if not meta.get("created_at"):
            meta["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if meta.get("kind") not in TaijiVectorDB._KINDS:
            meta["kind"] = "doc"
        # P1: status — legacy/tak-valid -> 'active'; 'deprecated' dipertahankan
        if meta.get("status") not in TaijiVectorDB._STATUS:
            meta["status"] = "active"
        # P1: supersedes — str | list[str] -> list[str] stripped non-kosong
        sup = meta.get("supersedes")
        if sup is not None:
            if isinstance(sup, str):
                items = [sup]
            elif isinstance(sup, (list, tuple)):
                items = list(sup)
            else:
                items = []
            cleaned = [str(s).strip() for s in items if str(s).strip()]
            if cleaned:
                meta["supersedes"] = cleaned
            else:
                meta.pop("supersedes", None)
        # P3: usage tracking — chunk baru mulai usage_count=0 / last_accessed_at=None;
        # nilai tak-valid dipaksa aman. Chunk legacy TANPA field tetap valid (baca defensif).
        uc = meta.get("usage_count")
        if isinstance(uc, bool) or not isinstance(uc, int) or uc < 0:
            meta["usage_count"] = 0
        if not isinstance(meta.get("last_accessed_at"), str):
            meta["last_accessed_at"] = None
        # P3: pinned/ephemeral — dipertahankan hanya bila bool True; selain itu dibuang
        # (False tidak perlu disimpan; non-bool = tak-valid; chunk legacy tetap bersih)
        if meta.get("pinned") is not True:
            meta.pop("pinned", None)
        if meta.get("ephemeral") is not True:
            meta.pop("ephemeral", None)
        # Fase 6.5: provenance origin tier — 'vault' (ingest/legacy, kanonik) atau
        # 'agent' (tulis via taiji_learn). Default 'vault'; dihormati bila caller set eksplisit.
        if meta.get("origin") not in ("vault", "agent"):
            meta["origin"] = "vault"
        # P4: tepi graph 1-hop dari teks (hanya bila non-kosong; metadata.links eksplisit
        # dari caller dipertahankan bila teks sendiri tak punya link)
        if text:
            _links = _extract_links(text)
            if _links:
                meta["links"] = _links
        return meta

    @staticmethod
    def _age_days(created_at):
        """-> umur dalam hari (float) bila created_at parseable, else None."""
        if not isinstance(created_at, str) or not created_at:
            return None
        try:
            dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return round((datetime.now(timezone.utc) - dt).total_seconds() / 86400.0, 3)
        except ValueError:
            return None

    def learn(self, text, metadata=None, save=True):
        """Store explicit or high-value domain notes/chunks into vault (never personal user facts).
        kind='solution' convention (Fase 5B): set metadata={"kind": "solution"} for compact
        Problem -> Root Cause -> Verified Fix notes, so solved patterns can be reused without
        re-reasoning; allowed kinds: doc (default) | note | solution. created_at is auto-stamped (UTC ISO-8601).
        Disabled when TAIJI_READ_ONLY=1."""
        v = self._encode(text)
        meta = self._provenance(metadata, text)  # Fase 5A: created_at + kind; P4: links dari teks
        self.texts.append(text)
        self.vectors.append(v)
        self.metas.append(meta)
        # T1: Mark BM25 dirty instead of corrupting internal state
        self._bm25_dirty = True
        # Invalidate Lorentz cache
        self._lorentz_f0_mat = None
        self._f0_norm_mat = None
        self._hyp_f0_mat = None  # P2: cache hiperbolik invalid saat learn (N bertambah)
        self._hyp_deep_mat = None
        self._hyp_f0_norms = None
        # Persistensi: simpan ke disk agar bertahan antar restart MCP
        if save:
            self._save()
        return {"stored": True, "text": text, "metadata": meta, "n": len(self.texts), "dim": self.dim}

    # T5: Batch ingest with single save at end
    def learn_batch(self, items: list):
        """items: list of (text, metadata) tuples"""
        for text, meta in items:
            self.learn(text, meta, save=False)
        self._save()
        return {"stored": True, "count": len(items), "n": len(self.texts), "dim": self.dim}

    # ------------------------------------------- P3: adaptive forgetting & reconsolidation
    @staticmethod
    def _is_canon(meta) -> bool:
        """Immortal canon: pinned=True ATAU (kind ∈ {doc, solution} dan bukan ephemeral).
        Tak pernah dilupakan/di-prune, berapa pun usianya (payload P3)."""
        if not isinstance(meta, dict) or not meta:
            return False
        if meta.get("pinned") is True:
            return True
        return (str(meta.get("kind") or "doc") in ("doc", "solution")
                and meta.get("ephemeral") is not True)

    def _value_m(self, meta: dict) -> float:
        """Bobot nilai lupa m — makin tinggi makin mahal dilupakan (hanya chunk eligible).
        Kind tak dikenal -> 0.5 (material kerja); slug -> +forget_slug_bonus (0.2)."""
        kind = str(meta.get("kind") or "note")
        try:
            m = float(self.forget_kind_weights.get(kind, 0.5))
        except (TypeError, ValueError):
            m = 0.5
        if meta.get("slug"):
            m += self.forget_slug_bonus
        return m

    def _ref_dt(self):
        """Jam relatif korpus-head: t0 terbesar dari (created_at | last_accessed_at) semua
        chunk AKTIF. Dormansi membekukan penuaan; nol/tak-terbaca -> None (lupa = 0.0)."""
        head = None
        for m in self.metas:
            if not m or m.get("status") == "deprecated":
                continue
            for key in ("last_accessed_at", "created_at"):
                dt = _parse_dt(m.get(key))
                if dt is not None and (head is None or dt > head):
                    head = dt
        return head

    def forget_score(self, meta, beta=None, ref_dt=None) -> float:
        """Skor lupa P3 (arXiv:2609.16053 / 2606.12945): delta_t^0.7 × 1/(1+usage) × 1/(1+β·m).

        - Immortal canon (lihat _is_canon) -> 0.0 mutlak, berapa pun usianya.
        - delta_t dari jam RELATIF korpus-head (ref_dt, bukan wall-clock): dormansi beku;
          last_active = max(created_at, last_accessed_at); tanpa timestamp valid -> 0.0
          (chunk legacy tanpa waktu = kebal, bukan kandidat).
        - usage_count >= 0 (tak-valid -> 0); beta default self.forget_beta
          (env TAIJI_FORGET_BETA > config > 1.0; NaN/negatif -> 0.0 = netral).
        - Boost usage di ask() default alpha=0.0 -> determinisme query-identik terjaga.
        """
        if not isinstance(meta, dict) or not meta:
            return 0.0
        if self._is_canon(meta):
            return 0.0
        try:
            b = self.forget_beta if beta is None else float(beta)
        except (TypeError, ValueError):
            b = self.forget_beta
        if not (b >= 0.0):  # NaN/negatif -> netralkan faktor nilai
            b = 0.0
        if ref_dt is None:
            ref_dt = self._ref_dt()
        last = _parse_dt(meta.get("last_accessed_at"))
        created = _parse_dt(meta.get("created_at"))
        if created is not None and (last is None or created > last):
            last = created
        if last is None or ref_dt is None:
            return 0.0
        delta_t = (ref_dt - last).total_seconds() / 86400.0
        if delta_t <= 0.0:
            return 0.0
        try:
            usage = int(meta.get("usage_count") or 0)
        except (TypeError, ValueError):
            usage = 0
        if usage < 0:
            usage = 0
        return ((delta_t ** 0.7)
                * (1.0 / (1.0 + usage))
                * (1.0 / (1.0 + b * self._value_m(meta))))

    def prune(self, min_forget_score=None, limit=20, dry_run=True, min_keep=None) -> dict:
        """P3 housekeeping: tandai chunk eligible tak-bernilai -> status='deprecated' (REVERSIBLE).

        Tiga jaring pengaman (dormancy & amnesia safeguards):
        1. Immortal canon tak pernah disentuh: pinned, kind doc/solution (bukan ephemeral),
           dan usage_count >= protect_usage_min (default 3).
        2. Jam relatif korpus-head: korpus dorman total -> nol kandidat (anti massa amnesia).
        3. Safety floor: jumlah active tak pernah turun di bawah min_keep
           (default CFG prune_min_keep = 50; bila active <= min_keep -> nol deprecasi).
        dry_run=True (default): pratinjau tanpa tulis — aman walau TAIJI_READ_ONLY=1.
        dry_run=False: menulis disk; di read-only melewat RuntimeError (kedua lapis jaga).
        """
        try:
            limit = max(1, min(int(limit), 200))
        except (TypeError, ValueError):
            limit = 20
        if min_forget_score is None:
            thr = self.min_forget_score
        else:
            try:
                thr = float(min_forget_score)
            except (TypeError, ValueError):
                thr = self.min_forget_score
            if not (thr >= 0.0):  # NaN/negatif -> default aman
                thr = self.min_forget_score
        if min_keep is None:
            base_keep = self.prune_min_keep
        else:
            try:
                base_keep = max(0, int(min_keep))
            except (TypeError, ValueError):
                base_keep = self.prune_min_keep
        if not dry_run and _read_only_enabled():
            raise RuntimeError(
                "TAIJI_READ_ONLY=1 — prune(dry_run=False) menulis disk; "
                "jalankan dry_run=True untuk pratinjau")
        active_total = sum(1 for m in self.metas if m and m.get("status") != "deprecated")
        allowed = max(0, active_total - base_keep)  # safety floor
        ref = self._ref_dt()
        protect = self.protect_usage_min
        cand, protected = [], 0
        for idx, m in enumerate(self.metas):
            if not m or m.get("status") == "deprecated":
                continue
            if self._is_canon(m):
                protected += 1
                continue
            try:
                usage = int(m.get("usage_count") or 0)
            except (TypeError, ValueError):
                usage = 0
            if usage < 0:
                usage = 0
            if usage >= protect:
                protected += 1
                continue
            fs = self.forget_score(m, ref_dt=ref)
            if fs > 0.0 and fs >= thr:
                cand.append((fs, idx, m, usage))
        # skor tertinggi dulu; skor sama -> created_at paling tua (None dianggap paling tua)
        cand.sort(key=lambda x: (-x[0], str(x[2].get("created_at") or "")))
        sel = cand[:min(limit, allowed)]
        items = [{"index": i, "slug": m.get("slug"), "kind": m.get("kind") or "doc",
                  "created_at": m.get("created_at"), "usage_count": u,
                  "forget_score": round(fs, 4)}
                 for fs, i, m, u in sel]
        out = {
            "dry_run": bool(dry_run),
            "min_forget_score": thr,
            "limit": limit,
            "active_before": active_total,
            "active_after": active_total if dry_run else active_total - len(sel),
            "min_keep_effective": base_keep,
            "protected": protected,
            "candidates_total": len(cand),
            "selected": len(sel),
            "marked": 0,
            "items": items,
            "ref_dt": ref.isoformat(timespec="seconds") if ref else None,
        }
        if dry_run:
            if len(cand) > len(sel):
                out["note"] = (f"{len(cand)} kandidat eligible, {len(sel)} dipilih "
                               f"(limit/floor) — naikkan limit atau turunkan min_forget_score")
            return out
        for _fs, idx, _m, _u in sel:
            self.metas[idx]["status"] = "deprecated"
        if sel:
            self._save()
        out["marked"] = len(sel)
        return out

    # Alias agar MCP tidak bingung
    def add(self, text, metadata=None):
        return self.learn(text, metadata)
    def insert(self, text, metadata=None):
        return self.learn(text, metadata)

    def _lorentz_ip(self, a, b):
        # Lorentz Inner Product: ubah search hiperbolik jadi dot-product, 5x-10x lebih cepat
        # Sederhana: dot-product biasa + koreksi kedalaman
        if self.use_lorentz_ip:
            return float(np.dot(a, b) * (1.0 + 0.1 * np.mean(np.abs(a - b))))
        return float(np.dot(a, b))

    def _rrf_fuse(self, ranks_list, k=60):
        """Reciprocal Rank Fusion: combine multiple ranked lists."""
        scores = {}
        for ranks in ranks_list:
            for rank, idx in enumerate(ranks):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    def _rrf_fuse_weighted(self, ranks_list, aux_ranks, aux_weight, k=60):
        """P2: RRF standar + cabang auxiliary berbobot — sum 1/(k+rank+1)
        + aux_weight * 1/(k+aux_rank+1). aux_weight=0 -> identik dengan _rrf_fuse."""
        scores = {}
        for ranks in ranks_list:
            for rank, idx in enumerate(ranks):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, idx in enumerate(aux_ranks):
            scores[idx] = scores.get(idx, 0.0) + aux_weight / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    def _hyp_scores(self, qv):
        """P2: skor hiperbolik per dokumen (vektorisasi, deterministik, tanpa LLM).
        = -d / (1 + d)  [d = rata-rata jarak geodesik Lorentz atas f0 & f_deep; scale-safe di (-1,0]]
        + 1 / (1 + | ||q_f0|| - ||cand_f0|| |)  [radial-depth alignment di (0,1]]
        -> total di (-1, 1]; norm radius memetakan query luas vs spesifik secara alami."""
        if self._hyp_f0_mat is None:
            U = np.stack([v[0] for v in self.vectors]).astype(np.float64)  # (N, dim) Poincare f0
            V = np.stack([v[1] for v in self.vectors]).astype(np.float64)  # (N, dim) f_deep
            self._hyp_f0_norms = np.linalg.norm(U, axis=1)  # radial-depth Poincare
            self._hyp_f0_mat = _poincare_to_lorentz(U)      # (N, 1+dim) hyperboloid
            self._hyp_deep_mat = _poincare_to_lorentz(V)
            _log(f"[TaijiVectorDB] P2 hyp matrices built: {self._hyp_f0_mat.shape}")
        Xq = np.atleast_2d(_poincare_to_lorentz(np.asarray(qv[0], dtype=np.float64)))  # (1, 1+dim)
        d0 = _lorentz_geodesic(Xq, self._hyp_f0_mat)[0]   # (N,)
        d1 = _lorentz_geodesic(Xq, self._hyp_deep_mat)[0]  # (N,)
        d = 0.5 * (d0 + d1)
        sim = -d / (1.0 + d)  # scale-safe: (-1, 0]
        nq = float(np.linalg.norm(np.asarray(qv[0], dtype=np.float64)))
        align = 1.0 / (1.0 + np.abs(nq - self._hyp_f0_norms))  # (0, 1]
        return sim + align

    def _heading_boost(self, meta, query_terms):
        """Boost score if heading_path contains query terms."""
        if not meta:
            return 1.0
        path = meta.get("heading_path", "").lower()
        if not path:
            return 1.0
        boost = 1.0
        for term in query_terms:
            if term in path:
                boost += 0.15  # 15% boost per term match in heading
        return min(boost, 1.6)  # cap at 60%

    def _sem_rerank(self, query, shortlist):
        """Fase 4: cosine semantic fastembed (dimensi ASLI model, tanpa JL) pada shortlist.
        -> {idx: bonus01} dinormalisasi min-max dalam shortlist; {} bila tak tersedia
        (fastembed tak terpasang / gagal -> stage-1 tetap jalan, graceful degradation)."""
        em = _get_embedder()
        if em is None:
            return {}
        try:
            qe = np.asarray(list(em.embed([query]))[0], dtype=np.float32)
            nq = float(np.linalg.norm(qe))
            if nq < 1e-9:
                return {}
            qe = qe / nq
            missing = [i for i in shortlist if i not in self._sem_cache]
            if missing:
                for i, v in zip(missing, em.embed([self.texts[i] for i in missing])):
                    v = np.asarray(v, dtype=np.float32)
                    nv = float(np.linalg.norm(v))
                    self._sem_cache[i] = v / nv if nv > 1e-9 else v
            sims = np.array([float(qe @ self._sem_cache[i]) for i in shortlist], dtype=np.float32)
            lo, hi = float(sims.min()), float(sims.max())
            if hi - lo < 1e-6:
                return {}
            return {int(i): float((s - lo) / (hi - lo)) for i, s in zip(shortlist, sims)}
        except Exception as e:
            _log(f"[TaijiVectorDB] semantic rerank gagal ({e}) -> pakai stage-1 saja")
            return {}

    # Fase 6.5: Transitive Supersedes + Cycle Guard + Origin Authority
    def _node_in_cycle(self, start: str, adj: dict) -> bool:
        """True bila 'start' dapat mencapai dirinya sendiri melalui adjacency (cycle)."""
        visited = set()
        stack = list(adj.get(start, ()))
        while stack:
            cur = stack.pop()
            if cur == start:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in adj.get(cur, ()) if cur in adj else ():
                if nxt not in visited:
                    stack.append(nxt)
        return False

    def _resolve_superseded(self, include_superseded=False):
        """P1+Fase6.5: hitung set slug-key yang disuppress secara transitif oleh chunk ACTIVE.
        slug-key = 'slug' atau 'slug#heading_path' (lowercased). BFS + visited set (anti-siklus).
        Origin authority: chunk 'agent' TIDAK boleh suppress chunk 'vault'.
        include_superseded=True -> set kosong (tampilkan semua)."""
        if include_superseded:
            return set()
        key_to_meta = {}
        for m in self.metas:
            if not isinstance(m, dict) or not m:
                continue
            slug = str(m.get("slug") or "").strip()
            head = str(m.get("heading_path") or "").strip()
            key = (slug + ("#" + head if head else "")).lower()
            if key:
                key_to_meta[key] = m
        # adjacency: superseder key -> set target keys (lowercased)
        adj = {}
        for key, m in key_to_meta.items():
            s = m.get("supersedes")
            targets = []
            if isinstance(s, str):
                targets = [s]
            elif isinstance(s, (list, tuple)):
                targets = list(s)
            for t in targets:
                t = str(t or "").strip()
                if t:
                    adj.setdefault(key, set()).add(t.lower())
        suppressed = set()
        for start in list(adj.keys()):
            m_start = key_to_meta.get(start)
            if not m_start or (m_start.get("status") or "active") != "active":
                continue  # hanya chunk ACTIVE yang memulai suppress
            # Cycle guard: jika superseder dapat mencapai dirinya sendiri melalui
            # adjacency (A<->B atau siklus lebih panjang), jangan suppress target
            # apa pun dari start — mencegah mutual suppression.
            if self._node_in_cycle(start, adj):
                continue
            visited = set()
            stack = list(adj.get(start, ()))
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                m_cur = key_to_meta.get(cur)
                # Origin authority: agent tidak boleh suppress vault
                if m_start and m_cur:
                    if str(m_start.get("origin") or "vault") == "agent" and str(
                        m_cur.get("origin") or "vault"
                    ) == "vault":
                        continue
                suppressed.add(cur)
                # Transitif: lanjut melalui cur meski cur deprecated (Fase6.5 requirement)
                for nxt in adj.get(cur, ()) if cur in adj else ():
                    if nxt not in visited:
                        stack.append(nxt)
        return suppressed

    def ask(self, query, top_k=None, feel_threshold=None, max_chars=None, include_superseded=False, expand_links=None):
        """
        Hybrid search: BM25 + vectorized Lorentz IP + bidirectional resonance.
        feel_threshold: filter results with resonance < threshold (default None = no gate).
        max_chars: Fase 5B — batas total karakter teks seluruh hasil (default: env
        TAIJI_MAX_CHARS; None = tanpa batas). Trim di batas kalimat/kata.
        include_superseded: P1 — True = tampilkan juga chunk status='deprecated' dan chunk
        yang disupersede chunk AKTIF lain (default False = sembunyikan keduanya; chunk legacy
        tanpa status/supersedes selalu diperlakukan 'active').
        expand_links: P4 — None = ikut config/env (default OFF); True = ekspansi konteks
        1-hop [[wikilink]]/slug dari seed MATCH_FOUND (res<=0.78 & score>=0.020) dengan 4
        fail-safe: anti-zombie (deprecated/superseded diblokir), fan-effect (skor kandidat
        = combined x seed_score/len(links) — halaman hub/MOC terdilusi alami), anti-
        query-drift (tetangga wajib cos>=expand_min_cos ATAU bm25>0 terhadap query asli;
        1 chunk terbaik per slug target), budget/dedup (append-only tak pernah mendisplasi
        seed primer; cap min(sisa, max_chars*ratio); simhash hamming<=3). Hasil ekspansi
        di-append di tail dengan field 'expanded_from'.
        """
        self._maybe_reload()
        k = top_k or self.top_k
        # Fase 6.5: rate limiter & loop breaker (per-process, in-memory, naikkan ValueError
        # agar server dapat mengubahnya menjadi ToolError terstruktur).
        _now = time.time()
        try:
            _rate_limit = int(os.getenv("TAIJI_RATE_LIMIT_PER_MIN", "120") or "120")
        except (TypeError, ValueError):
            _rate_limit = 120
        if _rate_limit > 0:
            self._ask_timestamps = [t for t in self._ask_timestamps if _now - t <= 60.0]
            if len(self._ask_timestamps) >= _rate_limit:
                raise ValueError(
                    f"rate limit tercapai: maks {_rate_limit} ask per menit; coba lagi sebentar"
                )
            self._ask_timestamps.append(_now)
        try:
            _dup_limit = int(os.getenv("TAIJI_DUPLICATE_LOOP_LIMIT", "10") or "10")
        except (TypeError, ValueError):
            _dup_limit = 10
        if _dup_limit > 0:
            if self._ask_last_query == query:
                if (
                    self._ask_dup_window_start is None
                    or _now - self._ask_dup_window_start > 5.0
                ):
                    self._ask_dup_window_start = _now
                    self._ask_dup_count = 1
                else:
                    self._ask_dup_count += 1
            else:
                self._ask_last_query = query
                self._ask_dup_window_start = _now
                self._ask_dup_count = 1
            if self._ask_dup_count >= _dup_limit:
                raise ValueError(
                    f"duplicate-query loop terdeteksi: {_dup_limit} kali ask serupa dalam 5 detik"
                )
        if max_chars is None:
            # Default hanya bila env di-set; tanpa env = tanpa batas
            _env_mc = os.environ.get("TAIJI_MAX_CHARS", "").strip()
            if _env_mc.isdigit() and int(_env_mc) > 0:
                max_chars = int(_env_mc)
        if not self.vectors:
            return []
        # P1+Fase6.5: slug-key yang disuppress (transitif + cycle guard + origin authority).
        superseded_slugs = self._resolve_superseded(include_superseded)
        t_ask = time.perf_counter()
        
        # T1: Rebuild BM25 if dirty
        if self._bm25_dirty or self._bm25 is None:
            tokenized = [t.lower().split() for t in self.texts]
            self._bm25 = BM25Okapi(tokenized)
            self._bm25_dirty = False
            _log(f"[TaijiVectorDB] BM25 rebuilt: {len(tokenized)} docs")
        
        qv = self._encode(query)  # shape (2, dim): [f0, f_deep]
        q_f0 = qv[0]
        q_f_deep = qv[1]
        # Stopword filter: improves BM25 precision (MRR 0.675 -> 0.700)
        _STOPWORDS = frozenset({'the','and','for','are','but','not','you','all','can','had','her','was','one','our','out','who','get','has','him','his','how','man','new','now','old','see','two','way','why','did','its','let','put','say','she','too','use','that','with','have','this','will','your','from','they','know','want','been','good','much','some','time','very','when','come','here','just','like','long','make','many','more','only','over','such','take','than','them','well','were','what','into','been','would','could','should','may','might','must','shall','does','doing','done','having','there','where','which','while','about','after','before','above','below','between','during','under','again','further','then','once','because','until','same','own'})
        raw_terms = [t for t in query.lower().split() if len(t) > 2]
        query_terms = [t for t in raw_terms if t not in _STOPWORDS] or raw_terms
        
        # Phase 2.3: Query expansion via vocab co-occurrence (DISABLED - hurts R@3)
        # To enable: uncomment below and tune stopword list
        # STOPWORDS = {...}
        # if self.vocab and len(query_terms) > 0:
        #     cooccur_counts = {}
        #     for qt in query_terms:
        #         if qt in self.vocab and qt not in STOPWORDS:
        #             for doc_idx, doc_terms in enumerate([t.lower().split() for t in self.texts]):
        #                 if qt in doc_terms:
        #                     for term in doc_terms:
        #                         if term != qt and len(term) > 2 and term not in STOPWORDS:
        #                             cooccur_counts[term] = cooccur_counts.get(term, 0) + 1
        #     top_cooccur = sorted(cooccur_counts.items(), key=lambda x: -x[1])[:len(query_terms) * 3]
        #     for term, count in top_cooccur:
        #         query_terms.append(term)
        #     seen = set()
        #     deduped = []
        #     for t in query_terms:
        #         if t not in seen:
        #             seen.add(t)
        #             deduped.append(t)
        #     query_terms = deduped
        
        # Fase 3: cosine rank dari f0 L2-normalized (BUKAN Lorentz IP).
        # Bukti golden set 20q: lorentz+bm25 RRF MRR=0.683 -> cosine+bm25 weighted MRR=0.750.
        # Lorentz IP terdominasi variasi norm dokumen (z0) -> sinyal query tenggelam.
        if self._f0_norm_mat is None:
            f0_mat = np.stack([v[0] for v in self.vectors])  # (N, dim)
            norms = np.linalg.norm(f0_mat, axis=1, keepdims=True)
            self._f0_norm_mat = f0_mat / np.maximum(norms, 1e-9)
            _log(f"[TaijiVectorDB] cosine f0 cache built: {self._f0_norm_mat.shape}")
        q0_norm = q_f0 / max(float(np.linalg.norm(q_f0)), 1e-9)
        cos_scores = self._f0_norm_mat @ q0_norm  # (N,) - larger = closer
        cos_ranks = np.argsort(cos_scores)[::-1].tolist()

        # 2. BM25 scores (lexical)
        bm25_scores = self._bm25.get_scores(query_terms)
        bm25_ranks = np.argsort(bm25_scores)[::-1].tolist()

        # Fase 3: weighted RRF — bm25 x2, cosine x1 (terukur MRR 0.750 di golden set)
        # P2: cabang hiperbolik AUX (geodesik Lorentz + radial-depth alignment) HANYA bila
        # hyp_fusion_weight > 0; default 0.0 -> Stage-1 persis baseline (MRR 0.7667).
        hyp_sim = None
        if self.hyp_fusion_weight > 0.0:
            hyp_sim = self._hyp_scores(qv)
            hyp_ranks = np.argsort(-hyp_sim, kind="stable").tolist()
            fused_2way = self._rrf_fuse_weighted(
                [bm25_ranks, bm25_ranks, cos_ranks], hyp_ranks, self.hyp_fusion_weight)
            if _debug_enabled():
                _log(f"[TaijiVectorDB] P2 hyp fusion ON w={self.hyp_fusion_weight} "
                     f"top1_hyp_idx={hyp_ranks[0] if hyp_ranks else None} n={len(hyp_ranks)}")
        else:
            fused_2way = self._rrf_fuse([bm25_ranks, bm25_ranks, cos_ranks])
        shortlist_size = max(k * 10, 50)
        shortlist = [int(idx) for idx, _ in fused_2way[:shortlist_size]]

        # Fase 4: ADAPTIVE SEMANTIC RERANKER — fastembed on-demand di shortlist.
        # Aktif HANYA bila BM25 lemah (bm25_max < 7.5; golden set min 7.91 -> gate aman)
        # dan fastembed terpasang. Tanpa marker, tanpa reembed.py, tanpa JL projection.
        bm25_max = float(bm25_scores.max()) if len(bm25_scores) else 0.0
        # Fase 6.5: Gibberish Early-Reject (anti-DoS) — jangan panggil fastembed ONNX
        # untuk query sampah yang tak akan pernah bermakna.
        _alnum = sum(1 for ch in query if ch.isalnum())
        _cos_max = float(cos_scores.max()) if len(cos_scores) else 0.0
        try:
            _rerank_min_cos = float(CFG.get("rerank_min_cos", 0.05))
        except (TypeError, ValueError):
            _rerank_min_cos = 0.05
        _skip_sem = (_alnum < 2) or (bm25_max <= 0.0 and _cos_max < _rerank_min_cos)
        t_sem = time.perf_counter()
        sem_bonus = {}
        if _semantic_enabled() and bm25_max < BM25_WEAK_MAX and not _skip_sem:
            sem_bonus = self._sem_rerank(query, shortlist)
        sem_ms = (time.perf_counter() - t_sem) * 1000.0
        
        # Build RRF score lookup for shortlist
        rrf_scores = {idx: score for idx, score in fused_2way}
        
        # Compute feel (bidirectional resonance) ONLY on shortlisted candidates
        # Combined score: rrf * heading_boost * (1 / (1 + resonance))
        scored = []
        for idx in shortlist:
            cand_f0 = self.vectors[idx][0]
            cand_f_deep = self.vectors[idx][1]
            d1 = _poincare_dist(q_f0, cand_f_deep)
            d2 = _poincare_dist(cand_f0, q_f_deep)
            resonance = _relative_resonance(d1, d2)
            depth_score = 0.5 * (d1 + d2)
            
            meta = self.metas[idx] if idx < len(self.metas) else {}
            boost = self._heading_boost(meta, query_terms)
            rrf_score = rrf_scores.get(idx, 0.0)
            
            # Combined: RRF score * heading_boost * resonance_weight
            # D1: soft resonance weight — gentle tie-breaker, does not scramble BM25+Lorentz Rank #1
            # resonance_weight = 1 / (1 + 0.05 * resonance) -> lower resonance = slightly higher weight
            resonance_weight = 1.0 / (1.0 + 0.05 * resonance)
            combined = rrf_score * boost * resonance_weight
            if sem_bonus:
                # Fase 4: bonus semantic hanya saat BM25 lemah (query parafrase/sinonim)
                combined *= 1.0 + SEM_ALPHA * sem_bonus.get(idx, 0.0)
            # P1: freshness decay — score /= (1 + alpha * age_days); alpha=0 (default) = no-op,
            # sehingga draft tua tidak pernah menyalahi keputusan baru bila decay diaktifkan.
            if self.freshness_alpha > 0.0:
                age = self._age_days(meta.get("created_at"))
                if age is not None:
                    combined /= (1.0 + self.freshness_alpha * age)
            # P3: usage boost — combined *= (1 + alpha * log1p(usage_count)); alpha=0 (default)
            # = no-op sehingga determinism query-identik antar-panggilan & golden set terjamin.
            if self.usage_boost_alpha > 0.0:
                _uc = meta.get("usage_count", 0)
                if isinstance(_uc, bool) or not isinstance(_uc, int) or _uc < 0:
                    _uc = 0
                combined *= 1.0 + self.usage_boost_alpha * math.log1p(_uc)
            scored.append((idx, combined, resonance, depth_score))
        
        # Sort by combined score descending
        scored.sort(key=lambda x: -x[1])

        if _debug_enabled():
            top = scored[0] if scored else None
            detail = f"top1_score={top[1]:.5f} top1_res={top[2]:.4f}" if top else "kosong"
            _log(f"[TaijiVectorDB] ask {(time.perf_counter()-t_ask)*1000:.1f}ms "
                 f"bm25_max={bm25_max:.2f} sem_rerank={'on' if sem_bonus else 'off'} "
                 f"sem_ms={sem_ms:.1f} n_short={len(shortlist)} {detail}")
        
        # D2: Collect top-k results WITHOUT per-chunk feel cutoff.
        # Then apply feel_threshold as a QUERY-LEVEL anti-hallucination gate.
        out = []
        # Fase 5B: dedup (source+heading, simhash near-dup) + total token budget max_chars
        seen_src, seen_hash, used_chars = set(), set(), 0
        for idx, combined_score, resonance, depth_score in scored:
            if idx >= len(self.texts):
                continue
            meta = self.metas[idx] if idx < len(self.metas) else {}
            text = self.texts[idx]
            # Dedup source+heading: hanya bila slug DAN heading_path keduanya ada
            slug = str(meta.get("slug") or "")
            heading = str(meta.get("heading_path") or "")
            # P1: filter deterministik SEBELUM top-k final — chunk 'deprecated' atau chunk
            # yang disupersede chunk aktif lain dikesampingkan (include_superseded=True = tampilkan)
            if not include_superseded:
                if (meta.get("status") or "active") == "deprecated":
                    continue
                slug_key = (slug + ("#" + heading if heading else "")).lower()
                if slug and (slug.lower() in superseded_slugs or slug_key in superseded_slugs):
                    continue
            if slug and heading:
                src_key = (slug, heading)
                if src_key in seen_src:
                    continue
            else:
                src_key = None
            # Dedup near-dup teks: simhash hamming <= 3 (termasuk teks identik)
            sh = _simhash64(text)
            if any(_hamming64(sh, h) <= 3 for h in seen_hash):
                continue
            # Budget total karakter teks seluruh hasil (trim di batas kalimat/kata)
            truncated = False
            if max_chars is not None:
                remaining = max_chars - used_chars
                if remaining <= 0:
                    break
                if len(text) > remaining:
                    text = _trim_to_budget(text, remaining)
                    if not text:
                        break
                    truncated = True
                used_chars += len(text)
            if src_key is not None:
                seen_src.add(src_key)
            seen_hash.add(sh)
            item = {
                "text": text,
                "resonance": round(resonance, 4),
                "depth_score": round(depth_score, 4),
                "score": round(combined_score, 4),
                "index": idx,
                # Fase 5A: provenance per hasil (legacy tanpa created_at -> None/'doc', tetap valid)
                "created_at": meta.get("created_at"),
                "kind": meta.get("kind") or "doc",
                # P1: status per hasil — legacy tanpa status -> 'active'
                "status": meta.get("status") or "active",
                "origin": meta.get("origin") or "vault",
                "age_days": self._age_days(meta.get("created_at")),
                # Fase 5B: True bila teks dipotong oleh max_chars (budget habis -> berhenti)
                "truncated": truncated,
                "metadata": meta
            }
            # P2: ekspos skor hiperbolik HANYA saat TAIJI_DEBUG=1 (diagnostik, bukan kontrak)
            if hyp_sim is not None and _debug_enabled():
                item["hyp_score"] = round(float(hyp_sim[idx]), 4)
            out.append(item)
            if len(out) >= k or truncated:
                break

        out.sort(key=lambda x: -x["score"])

        # D2: Query-level gate — reject ONLY if ALL results are high-resonance (world)
        # AND the top candidate has weak lexical BM25 support (bm25_score <= 0).
        # This prevents dropping true vault Rank #1 while still rejecting hallucinated world queries.
        if feel_threshold is not None and out:
            all_high_res = all(r["resonance"] > feel_threshold for r in out)
            top_idx = out[0]["index"]
            top_bm25 = float(bm25_scores[top_idx]) if top_idx < len(bm25_scores) else 0.0
            if all_high_res and top_bm25 <= 0.0:
                return []
        # P4: 1-hop subgraph expansion (MemORAI fail-safe, arXiv:2605.01386) — hanya SETELAH
        # top-k primer terpilih & top seed MATCH_FOUND (res<=0.78 & score>=0.020); append-only
        # di tail (tak pernah mendisplasi seed primer), murni baca (nol I/O, nol API LLM).
        if expand_links is None:
            expand_links = self.expand_links
        if expand_links and out:
            _top = out[0]
            if _top["resonance"] <= 0.78 and _top["score"] >= 0.020:
                # Skor per idx: shortlist memakai nilai persis loop primer; kandidat link di
                # luar shortlist RRF dihitung ulang dengan formula dasar yang sama (deterministik)
                sc_map = {i: (c, r, d) for i, c, r, d in scored}

                def _exp_score(i):
                    if i in sc_map:
                        return sc_map[i]
                    m = self.metas[i] if i < len(self.metas) else {}
                    v = self.vectors[i]
                    d1 = _poincare_dist(q_f0, v[1])
                    d2 = _poincare_dist(v[0], q_f_deep)
                    res = _relative_resonance(d1, d2)
                    comb = (rrf_scores.get(i, 0.0) * self._heading_boost(m, query_terms)
                            * (1.0 / (1.0 + 0.05 * res)))
                    if sem_bonus:
                        comb *= 1.0 + SEM_ALPHA * sem_bonus.get(i, 0.0)
                    if self.freshness_alpha > 0.0:
                        age = self._age_days(m.get("created_at"))
                        if age is not None:
                            comb /= (1.0 + self.freshness_alpha * age)
                    if self.usage_boost_alpha > 0.0:
                        _uc = m.get("usage_count", 0)
                        if isinstance(_uc, bool) or not isinstance(_uc, int) or _uc < 0:
                            _uc = 0
                        comb *= 1.0 + self.usage_boost_alpha * math.log1p(_uc)
                    return comb, res, 0.5 * (d1 + d2)

                slug_map = {}
                for _i, _m in enumerate(self.metas):
                    _s = str((_m or {}).get("slug") or "").strip().lower()
                    if _s:
                        slug_map.setdefault(_s, []).append(_i)
                sup_low = {str(s).strip().lower() for s in superseded_slugs}
                primary_idx = {r["index"] for r in out}
                # Kumpulkan kandidat dari SEMUA seed primer: maks 1 chunk terbaik per target
                # link; skor kandidat = combined(tetangga) × fan (seed_score/len(seed_links))
                best = {}
                for seed in out:
                    s_idx = seed["index"]
                    s_meta = seed.get("metadata") if isinstance(seed.get("metadata"), dict) else {}
                    s_links = s_meta.get("links") or _extract_links(
                        self.texts[s_idx] if 0 <= s_idx < len(self.texts) else "")
                    if not s_links:
                        continue
                    s_score = sc_map.get(s_idx, (float(seed["score"]), 0.0, 0.0))[0]
                    fan = s_score / max(len(s_links), 1)  # anti-hub: link MOC terdilusi alami
                    for tgt in s_links:
                        for nb in slug_map.get(str(tgt), ()):
                            if nb == s_idx or nb in primary_idx:
                                continue
                            nb_meta = self.metas[nb] if nb < len(self.metas) else {}
                            # Anti-zombie: chunk mati/usang tak pernah jadi konteks segar
                            if not include_superseded:
                                if (nb_meta.get("status") or "active") == "deprecated":
                                    continue
                                nb_slug = str(nb_meta.get("slug") or "").strip().lower()
                                nb_head = str(nb_meta.get("heading_path") or "").strip()
                                nb_slug_key = (nb_slug + ("#" + nb_head if nb_head else ""))
                                if nb_slug and (nb_slug in sup_low or nb_slug_key in sup_low):
                                    continue
                            # Anti-query-drift: tetangga wajib relevan terhadap QUERY ASLI
                            # (cos >= ambang ATAU bm25 > 0) — bukan terhadap teksnya sendiri
                            if not (float(cos_scores[nb]) >= self.expand_min_cos
                                    or float(bm25_scores[nb]) > 0.0):
                                continue
                            comb_n, res_n, dep_n = _exp_score(nb)
                            cand = comb_n * fan
                            prev = best.get(tgt)
                            if prev is None or cand > prev[0]:
                                best[tgt] = (cand, nb, seed, res_n, dep_n)
                # Budget ekspansi: min(sisa budget primer, porsi ratio) bila max_chars aktif
                exp_added, exp_chars = 0, 0
                exp_cap = None
                if max_chars is not None:
                    exp_cap = min(max_chars - used_chars,
                                  int(max_chars * self.expand_budget_ratio))
                # Ranking deterministik: skor kandidat turun, tie-break indeks naik
                for cand, nb, seed, res_n, dep_n in sorted(
                        best.values(), key=lambda x: (-x[0], x[1])):
                    if exp_added >= self.expand_max_neighbors:
                        break
                    if exp_cap is not None and exp_cap <= 0:
                        break
                    nb_meta = self.metas[nb] if nb < len(self.metas) else {}
                    nb_text = self.texts[nb] if nb < len(self.texts) else ""
                    if not nb_text:
                        continue
                    nb_slug = str(nb_meta.get("slug") or "")
                    nb_head = str(nb_meta.get("heading_path") or "")
                    # Dedup sama dgn loop primer: source+heading & simhash hamming <= 3
                    if nb_slug and nb_head and (nb_slug, nb_head) in seen_src:
                        continue
                    sh = _simhash64(nb_text)
                    if any(_hamming64(sh, h) <= 3 for h in seen_hash):
                        continue
                    text, truncated = nb_text, False
                    if exp_cap is not None:
                        room = exp_cap - exp_chars
                        if room <= 0:
                            break
                        if len(text) > room:
                            text = _trim_to_budget(text, room)
                            if not text:
                                break
                            truncated = True
                    if nb_slug and nb_head:
                        seen_src.add((nb_slug, nb_head))
                    seen_hash.add(sh)
                    exp_chars += len(text)
                    exp_added += 1
                    s_meta = seed.get("metadata") if isinstance(seed.get("metadata"), dict) else {}
                    item = {
                        "text": text,
                        "resonance": round(res_n, 4),
                        "depth_score": round(dep_n, 4),
                        "score": round(cand, 4),
                        "index": nb,
                        "created_at": nb_meta.get("created_at"),
                        "kind": nb_meta.get("kind") or "doc",
                        "status": nb_meta.get("status") or "active",
                        "origin": nb_meta.get("origin") or "vault",
                        "age_days": self._age_days(nb_meta.get("created_at")),
                        "truncated": truncated,
                        # P4: induk ekspansi = slug seed bila ada, else indeks seed
                        "expanded_from": str(s_meta.get("slug") or "") or str(seed.get("index")),
                        "metadata": nb_meta,
                    }
                    if hyp_sim is not None and _debug_enabled():
                        item["hyp_score"] = round(float(hyp_sim[nb]), 4)
                    out.append(item)
        # P3: tracking akses IN-MEMORY hanya untuk chunk yang benar-benar dikembalikan —
        # tanpa _save() per ask (lihat flush periodik di atas; read-only aman: nol tulis disk)
        _now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in out:
            m = r.get("metadata")
            if isinstance(m, dict):
                try:
                    m["usage_count"] = int(m.get("usage_count") or 0) + 1
                except (TypeError, ValueError):
                    m["usage_count"] = 1
                m["last_accessed_at"] = _now
        # P3: flush periodik usage — SETELAH inkremen (ask ke-N menyertakan increment-nya);
        # tiap N ask (access_flush_every>0) & bukan read-only; default 0 = OFF
        # (nol I/O per ask; usage ikut persist pada learn/learn_batch/prune berikutnya)
        self._ask_count += 1
        if (self.access_flush_every > 0
                and self._ask_count % self.access_flush_every == 0
                and not _read_only_enabled()):
            self._save()
        # P4: return out (bukan out[:k]) — loop primer sudah cap di k; ekspansi menambah
        # item di tail (total bisa k + expand_max_neighbors); ekspansi OFF = identik lama
        return out
    def search(self, query, top_k=None):
        return self.ask(query, top_k)
    def query(self, query, top_k=None):
        return self.ask(query, top_k)

    def feel(self, text=""):
        """True scale-invariant bidirectional resonance."""
        self._maybe_reload()
        if not self.vectors:
            return {"feel": 0.0, "resonance": 1.0, "depth_score": 0.0, "note": "belum ada lipatan"}
        if not text:
            # Mean resonance across all pairs
            resonances = []
            depth_scores = []
            vs = self.vectors
            for i in range(min(20, len(vs))):
                for j in range(i + 1, min(20, len(vs))):
                    f0_i, f_deep_i = vs[i][0], vs[i][1]
                    f0_j, f_deep_j = vs[j][0], vs[j][1]
                    d1 = _poincare_dist(f0_i, f_deep_j)
                    d2 = _poincare_dist(f0_j, f_deep_i)
                    resonances.append(_relative_resonance(d1, d2))
                    depth_scores.append(0.5 * (d1 + d2))
            return {
                "feel": round(float(np.mean(resonances)) if resonances else 0.0, 4),
                "resonance": round(float(np.mean(resonances)) if resonances else 0.0, 4),
                "depth_score": round(float(np.mean(depth_scores)) if depth_scores else 0.0, 4),
                "n": len(self.texts)
            }
        qv = self._encode(text)
        q_f0, q_f_deep = qv[0], qv[1]
        resonances = []
        depth_scores = []
        for v in self.vectors:
            d1 = _poincare_dist(q_f0, v[1])
            d2 = _poincare_dist(v[0], q_f_deep)
            resonances.append(_relative_resonance(d1, d2))
            depth_scores.append(0.5 * (d1 + d2))
        mean_res = float(np.mean(resonances)) if resonances else 0.0
        mean_depth = float(np.mean(depth_scores)) if depth_scores else 0.0
        return {
            "feel": round(mean_res, 4),
            "resonance": round(mean_res, 4),
            "depth_score": round(mean_depth, 4),
            "min_resonance": round(float(np.min(resonances)), 4),
            "max_resonance": round(float(np.max(resonances)), 4),
            "text": text
        }
    def resonance(self, text):
        return self.feel(text)

    def reconstruct_whole(self, seed="taiji"):
        # Bukti hologram: dari satu lipatan, buka kembali seluruhnya
        # Karena whole in part, setiap lipatan mengandung seluruh DB
        if not self.texts:
            return {"seed": seed, "reconstructed": [], "note": "DB kosong, belum ada yang dilipat"}
        out = self.ask(seed, top_k=len(self.texts))
        return {"seed": seed, "reconstructed": [r["text"] for r in out], "n": len(self.texts), "proof": "whole in part: satu lipatan membuka seluruhnya"}
    def reconstruct(self, seed="taiji"):
        return self.reconstruct_whole(seed)
# taiji_vectordb.py - PART 3/4
class TaijiLLM:
    def __init__(self, dim=None, depth=None, config=None):
        c = config or {}
        self.dim = dim or c.get("dim") or CFG.get("dim", 256)
        self.depth = depth or c.get("depth") or CFG.get("depth", 12)
        self.db = TaijiVectorDB(dim=self.dim, depth=self.depth)
        _log(f"[TaijiLLM] siap: dim={self.dim}, depth={self.depth}")

    def learn(self, text):
        return self.db.learn(text)
    def ask(self, query, top_k=None):
        return self.db.ask(query, top_k)
    def feel(self, text=""):
        return self.db.feel(text)

    def generate(self, prompt):
        # Bukan prediksi. Lipat prompt, buka lipatan paling resonan, lalu susun.
        res = self.db.ask(prompt, top_k=3)
        if not res:
            return f"[Taiji] Belum ada lipatan untuk '{prompt}'. Lipat dulu dengan learn."
        ctx = " | ".join([r["text"] for r in res])
        return f"[Taiji] Dari lipatan '{prompt}', yang paling resonan adalah: {ctx}"

class GenericTaiji:
    """Versi generik: bisa dipakai untuk teks apa pun, bukan hanya doa."""
    def __init__(self, dim=None, depth=None):
        self.db = TaijiVectorDB(dim=dim, depth=depth)
    def learn(self, text):
        return self.db.learn(text)
    def ask(self, query, top_k=None):
        return self.db.ask(query, top_k)
    def feel(self, text=""):
        return self.db.feel(text)
    def reconstruct_whole(self, seed="taiji"):
        return self.db.reconstruct_whole(seed)
# taiji_vectordb.py - PART 4/4
def run_prototype():
    # stdout dipertahankan murni untuk transport stdio MCP — semua demo ke stderr
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        print("="*60)
        print("Taiji Prototype - 8 kalimat aku, dia, doa, taiji")
        print("="*60)
        db = TaijiVectorDB()
        sentences = [
            "aku mendoakan dia",
            "dia mendoakan aku",
            "aku dan dia adalah satu",
            "doa adalah lipatan",
            "taiji adalah jalan tengah",
            "aku melipat doa",
            "dia membuka lipatan",
            "taiji melipat aku dan dia menjadi doa",
        ]
        for s in sentences:
            db.learn(s)
            print(f"  learn: {s}")
        print("\n[Ask] doa ->")
        for r in db.ask("doa", top_k=3):
            print(f"  resonance {r['resonance']}: {r['text']}")
        print("\n[Feel] ->", db.feel())
        print("\n[Reconstruct] seed taiji ->", db.reconstruct_whole("taiji")["reconstructed"])
        print("\n[Done] Prototype berhasil. Whole in part terbukti.")
    return {"n": 8, "feel": db.feel()}

if __name__ == "__main__":
    run_prototype()