# thinker_mcp_server.py
# MCP Server untuk TaijiVectorDB + jembatan ke taiji_config.json
# Usage: python thinker_mcp_server.py   (stdio; JANGAN print ke stdout)
import json, os, sys, time, math, inspect
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SERVER_STARTED_AT = datetime.now(timezone.utc).isoformat()  # bukti kesegaran kode server (taiji_reload)

def _log(msg: str) -> None:
    """Log ke stderr — stdout dipertahankan murni untuk transport JSON-RPC stdio."""
    print(f"[Taiji] {msg}", file=sys.stderr, flush=True)

try:  # mcp 2.x (kanonik)
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x (kompatibilitas mundur)
    from mcp.server.fastmcp import FastMCP as MCPServer

try:  # ToolError: pesan error terbawa ke klien (isError=true + teks pulih), bukan generik SDK
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    try:
        from mcp.server.fastmcp.exceptions import ToolError
    except ImportError:
        ToolError = ValueError  # ponytail: SDK tanpa ToolError, ValueError tetap isError (teks generik)

# --- JEMBATAN: baca hasil probe (path relatif file, bukan CWD) ---
def load_taiji_config():
    # SSOT: satu tempat saja di taiji_vectordb — termasuk auto-probe saat first run (BNOB).
    try:
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)
        from taiji_vectordb import load_taiji_config as _load_cfg
        return _load_cfg()
    except Exception as e:
        _log(f"Gagal load config dari taiji_vectordb: {e}")
    _log("taiji_config.json tidak ada, pakai default dim=256 depth=12")
    _log("Jalankan dulu: python hardware_probe.py")
    return {"dim": 256, "depth": 12, "layers": 4, "heads": 4, "top_k": 5, "batch": 64, "N_max": 50000, "use_lorentz_ip": True, "vocab_dynamic": True, "device": "cpu"}

CFG = load_taiji_config()

# --- Import dari file kanonik, jangan duplikasi (path absolut, bukan CWD) ---
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
try:
    from taiji_vectordb import TaijiVectorDB, TaijiLLM, GenericTaiji
    HAS_TAIJI = True
except Exception as e:
    _log(f"Gagal import taiji_vectordb.py: {e}")
    _log("Pastikan file kanonik ada di folder yang sama")
    HAS_TAIJI = False
    TaijiVectorDB = None
    TaijiLLM = None
    GenericTaiji = None

# --- Init DB dari CFG (S4: only DB, no eager LLM — LLM loads DB twice, never used by any tool) ---
DB = None
LLM = None
if HAS_TAIJI:
    try:
        DB = TaijiVectorDB(dim=CFG["dim"], depth=CFG["depth"])
        _log(f"DB siap: dim={CFG['dim']}, depth={CFG['depth']}")
    except Exception as e:
        _log(f"Gagal init DB: {e}")
        # Fallback: coba dengan signature tanpa depth
        try:
            DB = TaijiVectorDB(dim=CFG["dim"])
        except Exception as e2:
            _log(f"Fallback gagal: {e2}")

# --- Status kalibrasi ask (2026-12-15, DB lokal n=604, distribusi aktual:
# vault top1 resonance p50=0.798/p25=0.750, world top1 p25=0.786/p75=0.844;
# gap hanya 0.0286 → resonance sendirian TIDAK cukup, perlu score-gate:
# world RRF score 'apa itu taiji' = 0.015-0.017, vault query RRF score >= 0.020).
# ponytail: sampel kecil, threshold presisi-oriented — kalibrasi ulang bila DB berubah besar.
MATCH_MAX_RESONANCE = 0.78
MATCH_MAX_DEPTH = 1.4
NO_MATCH_MIN_RESONANCE = 0.83
MATCH_MIN_SCORE = 0.020      # RRF score minimum untuk MATCH_FOUND
NO_MATCH_MAX_SCORE = 0.018   # di bawah ini → langsung NO_CONFIDENT_MATCH

def _read_only() -> bool:
    return os.getenv("TAIJI_READ_ONLY", "").strip().lower() in ("1", "true", "yes")

def _require_text(value, field: str, allow_empty: bool = False, max_len: int = 100000) -> str:
    if not isinstance(value, str):
        raise ToolError(f"{field} harus string, diterima {type(value).__name__}; contoh: {field}=\"...\"")
    if not allow_empty and not value.strip():
        raise ToolError(f"{field} tidak boleh kosong; isi dengan teks yang ingin diproses")
    if len(value) > max_len:
        raise ToolError(f"{field} terlalu panjang: {len(value)} karakter, maksimum {max_len}; persingkat teks")
    return value

def _ask_status(results):
    """Status dari hasil teratas. Resonance rendah = simetris = baik (taiji_vectordb.py:99-101).

    Dua-lapis gate (2026-12-15):
    - Score (RRF*boost*rw): score < 0.018 → NO_CONFIDENT_MATCH langsung
      (mis. 'apa itu taiji' score 0.015-0.017 meski resonance di rentang normal).
    - Resonance: <= 0.78 → kandidat MATCH, tapi wajib score >= 0.020;
      > 0.83 → NO_CONFIDENT_MATCH; sisanya LOW_CONFIDENCE.
    """
    if not results:
        return "NO_CONFIDENT_MATCH", "proceed_with_search"
    top = results[0] if isinstance(results[0], dict) else {}
    resonance = top.get("resonance")
    depth = top.get("depth_score")
    score = top.get("score")
    if not isinstance(resonance, (int, float)) or isinstance(resonance, bool):
        return "LOW_CONFIDENCE", "verify_against_canonical_source"
    # Score gate dulu: score terlalu rendah = tidak ada bukti retrieval kuat
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        if score < NO_MATCH_MAX_SCORE:
            return "NO_CONFIDENT_MATCH", "proceed_with_search"
    if resonance <= MATCH_MAX_RESONANCE and (depth is None or depth <= MATCH_MAX_DEPTH):
        # MATCH butuh score >= threshold (bila score tersedia)
        if isinstance(score, (int, float)) and not isinstance(score, bool) and score < MATCH_MIN_SCORE:
            return "LOW_CONFIDENCE", "verify_against_canonical_source"
        return "MATCH_FOUND", "verify_against_canonical_source"
    if resonance > NO_MATCH_MIN_RESONANCE:
        return "NO_CONFIDENT_MATCH", "proceed_with_search"
    return "LOW_CONFIDENCE", "verify_against_canonical_source"

def _enrich_results(results):
    enriched = []
    for r in results or []:
        if not isinstance(r, dict):
            enriched.append(r)
            continue
        item = dict(r)
        res = item.get("resonance")
        if isinstance(res, (int, float)) and not isinstance(res, bool):
            item["feel_score"] = round(1.0 - float(res), 4)
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        if "heading_path" in meta and "heading_path" not in item:
            item["heading_path"] = meta["heading_path"]
        enriched.append(item)
    return enriched

mcp = MCPServer(
    "taiji",
    instructions=(
        "TaijiVectorDB: retrieval chunk docs vault local knowledge vault, BUKAN SSOT fakta/preferensi/keputusan user (itu gbrain). "
        "Alur: taiji_feel (cek cepat sebelum lookup berat) -> taiji_ask (sebelum broad grep/glob; Stage-1 BM25x2+cosine_f0, "
        "reranker fastembed otomatis bila bm25_max<7.5). resonance RENDAH = simetris = lebih baik. "
        "Status 2-lapis: MATCH (resonance<=0.78 dan score>=0.020) -> pakai chunk + verifikasi slug/heading_path; "
        "LOW_CONFIDENCE (0.78<resonance<=0.83 atau score 0.018-0.020) -> petunjuk saja, verifikasi berkas primer; "
        "NO_CONFIDENT_MATCH (resonance>0.83 atau score<0.018) -> ANTI-HALLUCINATION: jangan pakai chunk, lanjut file/code search, jangan stall. "
        "taiji_learn: hanya lesson durable terverifikasi + metadata slug, nonaktif bila TAIJI_READ_ONLY; "
        "taiji_reload: setelah update eksternal ke TAIJI_DATA_DIR."
    ),
)

# taiji_mcp_server.py - PART 2/3
@mcp.tool()
def taiji_learn(text: str, metadata: dict = None) -> dict:
    """Store explicit or high-value domain notes/chunks into vault (never personal user facts). Disabled when TAIJI_READ_ONLY=1. Gunakan metadata slug bila ada sumber kanonik; jangan otomatis untuk semua hal.
    kind='solution' convention (Fase 5B): set metadata={"kind": "solution"} for compact Problem -> Root Cause -> Verified Fix notes, so solved patterns can be reused without re-reasoning; allowed kinds: doc (default) | note | solution. created_at is auto-stamped (UTC ISO-8601).
    P3 lifecycle kind: 'doc' (default) = immortal canonical knowledge & 'solution' = immortal verified fixes — NEVER eligible for taiji_prune regardless of age; 'note' = temporary working note eligible for taiji_prune unless metadata "pinned": true. Optional flags: "pinned": true (immortal, any kind) and "ephemeral": true (opts a doc/solution OUT of canon into forgettable working material). usage_count/last_accessed_at are auto-managed by taiji_ask.
    P1 freshness: optional metadata "status" ("active" default | "deprecated" — chunk lama bertanda deprecated disembunyikan dari taiji_ask) dan "supersedes" (slug lama, str atau list[str] — chunk lama yang disebut disembunyikan selama chunk baru aktif; supersedes dinormalisasi jadi list[str] non-kosong)."""
    text = _require_text(text, "text")
    if metadata is not None and not isinstance(metadata, dict):
        raise ToolError(f"metadata harus dict atau None, diterima {type(metadata).__name__}; contoh: metadata={{\"slug\": \"...\"}}")
    # Fase 6.5: origin tier — tulisan via taiji_learn adalah 'agent' kecuali caller set eksplisit
    if metadata is None:
        metadata = {}
    if "origin" not in metadata:
        metadata["origin"] = "agent"
    if _read_only():
        raise ToolError("READ_ONLY mode: taiji_learn disabled; jalankan tanpa TAIJI_READ_ONLY untuk menulis")
    if DB is None:
        raise ToolError("DB belum siap; periksa taiji_config.json dan log server, lalu coba lagi")
    if hasattr(DB, "learn"):
        out = DB.learn(text, metadata)
    elif hasattr(DB, "add"):
        out = DB.add(text)
    elif hasattr(DB, "insert"):
        out = DB.insert(text)
    else:
        out = {"stored": text}
    res = {"text": text, "stored": True, "dim": CFG["dim"], "depth": CFG["depth"]}
    if isinstance(out, dict):
        res.update(out)
    return res

@mcp.tool()
def taiji_ask(query: str, top_k: int = 5, feel_threshold: float = None, max_chars: int = None, include_superseded: bool = False, expand_links: bool = None) -> dict:
    """Primary vault/corpus search (NOT personal user facts - use gbrain; skip if answer is in active workspace files). Stage-1 (BM25x2+cosine_f0) auto-triggers multilingual reranker when bm25_max<7.5. Obey status: MATCH_FOUND (resonance<=0.78, score>=0.020) -> cite & answer; LOW_CONFIDENCE (0.78<resonance<=0.83 or 0.018<=score<0.020) -> hint only, verify source; NO_CONFIDENT_MATCH (resonance>0.83 or score<0.018) -> DO NOT use chunks, state absence and fall back.
    feel_threshold: optional 0.0-1.0 - gate query-level (tolak semua bila semua resonance > threshold dan BM25 puncak <= 0).
    max_chars: optional total char budget across returned chunks (default env TAIJI_MAX_CHARS, else 4500); trimmed at word/sentence boundary, 'truncated': true marks a cut chunk.
    include_superseded: optional bool (default false) - P1 deterministic freshness: false = sembunyikan chunk status='deprecated' dan chunk lama yang disupersede chunk aktif (supersedes); true = tampilkan semua. Chunk legacy tanpa field tetap tampil sebagai 'active'.
    expand_links: optional bool (default None = ikut env/CFG, OFF) - P4 1-hop [[wikilink]]/slug context expansion dari seed MATCH_FOUND dengan fail-safe anti-zombie / fan-effect / anti-query-drift / budget; hasil ekspansi di tail dengan 'expanded_from'."""
    query = _require_text(
        query,
        "query",
        max_len=int(os.getenv("TAIJI_MAX_QUERY_CHARS", "2000") or "2000"),
    )
    t0 = time.perf_counter()
    if top_k is None:
        # TAIJI_TOP_K: default top_k via env (pola qdrant-mcp-server); fallback CFG
        try:
            k = int(os.getenv("TAIJI_TOP_K", "") or CFG.get("top_k", 5))
        except (ValueError, TypeError):
            k = CFG.get("top_k", 5)
        if not 1 <= k <= 20:
            k = 5
    elif isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ToolError(f"top_k harus integer 1-20, diterima {top_k!r}; contoh: top_k=5")
    elif not 1 <= top_k <= 20:
        raise ToolError(f"top_k di luar rentang 1-20: {top_k}; contoh: top_k=5")
    else:
        k = top_k
    if feel_threshold is not None:
        if isinstance(feel_threshold, bool) or not isinstance(feel_threshold, (int, float)):
            raise ToolError(f"feel_threshold harus angka 0.0-1.0 atau None, diterima {feel_threshold!r}")
        if not 0.0 <= float(feel_threshold) <= 1.0:
            raise ToolError(f"feel_threshold di luar rentang 0.0-1.0: {feel_threshold}; contoh: feel_threshold=0.5")
    # Fase 5B: token budget — default 4500 total karakter (override via env TAIJI_MAX_CHARS atau param)
    if max_chars is None:
        try:
            max_chars = int(os.getenv("TAIJI_MAX_CHARS", "") or 4500)
        except (ValueError, TypeError):
            max_chars = 4500
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 100:
        raise ToolError(f"max_chars harus integer >= 100 (karakter total), diterima {max_chars!r}; contoh: max_chars=4500")
    # P1: include_superseded harus bool murni
    if not isinstance(include_superseded, bool):
        raise ToolError(f"include_superseded harus bool, diterima {include_superseded!r}; contoh: include_superseded=False")
    # P4: expand_links harus bool murni atau None (None = ikut env/CFG, default OFF)
    if expand_links is not None and not isinstance(expand_links, bool):
        raise ToolError(f"expand_links harus bool atau None, diterima {expand_links!r}; contoh: expand_links=True")
    if DB is None:
        raise ToolError("DB belum siap; periksa taiji_config.json dan log server, lalu coba lagi")
    if hasattr(DB, "ask"):
        _ask_kw = {"top_k": k, "feel_threshold": feel_threshold, "max_chars": max_chars}
        # P1: forward include_superseded hanya bila signature DB.ask mendukung
        # (stub/custom DB tanpa parameter itu tetap jalan tanpa error)
        try:
            if "include_superseded" in inspect.signature(DB.ask).parameters:
                _ask_kw["include_superseded"] = include_superseded
        except (TypeError, ValueError):
            pass
        # P4: forward expand_links hanya bila signature DB.ask mendukung
        # (stub/custom DB tanpa parameter itu tetap jalan tanpa error)
        try:
            if "expand_links" in inspect.signature(DB.ask).parameters:
                _ask_kw["expand_links"] = expand_links
        except (TypeError, ValueError):
            pass
        try:
            out = DB.ask(query, **_ask_kw)
        except ValueError as e:
            # Fase 6.5: rate limit / loop breaker / gibberish dari DB -> ToolError terstruktur
            raise ToolError(str(e))
    elif hasattr(DB, "search"):
        out = DB.search(query, top_k=k)
    elif hasattr(DB, "query"):
        out = DB.query(query, top_k=k)
    else:
        out = []
    results = _enrich_results(out)
    status, next_action = _ask_status(results)
    if os.getenv("TAIJI_DEBUG", "").strip().lower() in ("1", "true", "yes"):
        ms = (time.perf_counter() - t0) * 1000.0
        top = results[0] if results else {}
        _log(f"ask {ms:.1f}ms status={status} score={top.get('score')} "
             f"resonance={top.get('resonance')} n={len(results)} chars={sum(len(r.get('text','')) for r in results)} q={query[:60]!r}")
    return {"status": status, "next_action": next_action, "query": query, "top_k": k,
            "feel_threshold": feel_threshold, "max_chars": max_chars, "results": results}

@mcp.tool()
def taiji_feel(text: str = "", queries: list = None) -> dict:
    """Lightweight existence check ONLY (for multi-topic triage without loading chunk text). For single queries, call taiji_ask directly to avoid 2x retrieval. Returns feel_score (1 - resonance); text kosong = rata-rata DB.
    Batch mode (Fase 5C): pass queries=["q1", ..., "qN"] (max 10) -> {"batch": [{query, status, feel_score}, ...]} in 1 MCP call, still without chunk text; status thresholds mirror taiji_ask (MATCH_FOUND resonance<=0.78, NO_CONFIDENT_MATCH >0.83, else LOW_CONFIDENCE). >10 items -> error."""
    if queries is not None:
        # Fase 5C: batch triage — 1 panggilan MCP, tanpa muat teks chunk
        if not isinstance(queries, list):
            raise ToolError(f"queries harus list of string, diterima {type(queries).__name__}; contoh: queries=[\"q1\", \"q2\"]")
        if len(queries) == 0:
            raise ToolError("queries kosong; isi minimal 1 query (maksimum 10)")
        if len(queries) > 10:
            raise ToolError(f"queries terlalu banyak: {len(queries)} item, maksimum 10 per panggilan; pecah menjadi beberapa batch")
        if DB is None:
            raise ToolError("DB belum siap; periksa taiji_config.json dan log server, lalu coba lagi")
        batch = []
        for i, q in enumerate(queries):
            if not isinstance(q, str) or not q.strip():
                raise ToolError(f"queries[{i}] harus string non-kosong, diterima {q!r}")
            out = DB.feel(q) if hasattr(DB, "feel") else {}
            res = out.get("resonance") if isinstance(out, dict) else None
            if not isinstance(res, (int, float)) or isinstance(res, bool):
                status = "LOW_CONFIDENCE"
                feel_score = None
            else:
                feel_score = round(1.0 - float(res), 4)
                if res <= MATCH_MAX_RESONANCE:
                    status = "MATCH_FOUND"
                elif res > NO_MATCH_MIN_RESONANCE:
                    status = "NO_CONFIDENT_MATCH"
                else:
                    status = "LOW_CONFIDENCE"
            batch.append({"query": q, "status": status, "feel_score": feel_score})
        return {"batch": batch, "count": len(batch)}
    text = _require_text(
        text,
        "text",
        allow_empty=True,
        max_len=int(os.getenv("TAIJI_MAX_QUERY_CHARS", "2000") or "2000"),
    )
    if DB is None:
        raise ToolError("DB belum siap; periksa taiji_config.json dan log server, lalu coba lagi")
    if hasattr(DB, "feel"):
        out = DB.feel(text)
    elif hasattr(DB, "resonance"):
        out = DB.resonance(text)
    else:
        out = {"feel": 0.0, "note": "feel dihitung dari resonance lipatan"}
    if isinstance(out, dict):
        result = dict(out)
        res = result.get("resonance")
        if isinstance(res, (int, float)) and not isinstance(res, bool) and "feel_score" not in result:
            result["feel_score"] = round(1.0 - float(res), 4)
        return result
    return {"feel": out, "text": text}

# taiji_mcp_server.py - PART 3/3
# Internal saja (tidak diekspos MCP, bounded toolset): reconstruct/prototype/config.
# Akses lewat Python API taiji_vectordb / import modul ini untuk diagnostik lokal.
def taiji_reconstruct(seed: str = "taiji") -> dict:
    """Buktikan hologram: dari satu lipatan, buka kembali seluruhnya. Pakai untuk bukti whole in part."""
    seed = _require_text(seed, "seed", allow_empty=True)
    if DB is None:
        raise RuntimeError("DB belum siap; periksa taiji_config.json dan log server, lalu coba lagi")
    if hasattr(DB, "reconstruct_whole"):
        out = DB.reconstruct_whole(seed)
    elif hasattr(DB, "reconstruct"):
        out = DB.reconstruct(seed)
    else:
        out = {"seed": seed, "reconstructed": "method reconstruct belum ada di taiji_vectordb.py"}
    return {"seed": seed, "result": out}

def taiji_prototype() -> dict:
    """Jalankan prototype 8 kalimat aku, dia, doa, taiji. Untuk demo cepat."""
    from taiji_vectordb import run_prototype
    out = run_prototype()
    return {"ran": True, "result": str(out)[:2000]}

def taiji_config() -> dict:
    """Lihat config yang dipakai sekarang (dari probe atau default)."""
    return {"config": CFG, "db_ready": DB is not None, "llm_ready": False}

@mcp.tool()
def taiji_reload() -> dict:
    """Reload index from TAIJI_DATA_DIR into RAM after external batch ingest without restarting MCP server."""
    global DB
    from taiji_vectordb import TaijiVectorDB
    DB = TaijiVectorDB()
    return {"reloaded": True, "n": len(DB.texts) if DB else 0, "dim": CFG["dim"],
            "server_started_at": _SERVER_STARTED_AT, "data_autoreload": True}

@mcp.tool()
def taiji_prune(min_forget_score: float = None, limit: int = 20, dry_run: bool = True) -> dict:
    """Housekeeping (P3): rank active chunks by forget score and mark the least valuable as status='deprecated' — REVERSIBLE (P1: ask(include_superseded=True) still shows them; clear status to restore).
    forget score uses an activity-relative clock (age measured against the corpus-head timestamp, so a dormant vault never mass-forgets). IMMORTAL CANON never touched: pinned=true, kind='doc' or 'solution' (unless ephemeral=true), and chunks with usage_count >= protect_usage_min (default 3) — only unused 'note'/ephemeral working chunks are eligible. Safety floor: active count never drops below min_keep (default 50, CFG prune_min_keep).
    dry_run=True (default): safe preview — works even under TAIJI_READ_ONLY=1, writes nothing.
    dry_run=False: actually deprecates and persists — requires writable mode (TAIJI_READ_ONLY=1 -> error).
    min_forget_score: threshold (default env TAIJI_MIN_FORGET_SCORE / config, else 5.0); higher = more conservative. limit: max chunks to select (1-200)."""
    if DB is None:
        raise ToolError("DB belum siap; periksa taiji_config.json dan log server, lalu coba lagi")
    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 200):
        raise ToolError(f"limit harus integer 1..200, diterima {limit!r}; contoh: limit=20")
    if min_forget_score is not None:
        if isinstance(min_forget_score, bool) or not isinstance(min_forget_score, (int, float)):
            raise ToolError(f"min_forget_score harus angka >= 0.0, diterima {min_forget_score!r}; contoh: min_forget_score=5.0")
        if not math.isfinite(float(min_forget_score)) or float(min_forget_score) < 0.0:
            raise ToolError(f"min_forget_score harus finite >= 0.0, diterima {min_forget_score!r}; contoh: min_forget_score=5.0")
    if not isinstance(dry_run, bool):
        raise ToolError(f"dry_run harus bool, diterima {dry_run!r}; contoh: dry_run=True")
    # Read-only hanya menghalangi TULISAN: pratinjau dry_run tetap boleh
    # (defence-in-depth: DB.prune juga menjaga TAIJI_READ_ONLY sendiri)
    if not dry_run and _read_only():
        raise ToolError("TAIJI_READ_ONLY=1 — prune(dry_run=False) menulis disk; jalankan dry_run=True untuk pratinjau atau nonaktifkan read-only")
    if not hasattr(DB, "prune"):
        raise ToolError("DB tidak mendukung prune(); perbarui taiji_vectordb.py lalu jalankan taiji_reload")
    try:
        return DB.prune(min_forget_score=min_forget_score, limit=limit, dry_run=dry_run)
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e))

@mcp.resource("taiji://db/state")
def db_state() -> str:
    return json.dumps({"config": CFG, "db_ready": DB is not None}, indent=2)

@mcp.resource("taiji://metrics")
def metrics() -> str:
    return json.dumps({"tier": "lihat taiji_config.json", "config": CFG}, indent=2)

@mcp.prompt()
def taiji_explain() -> str:
    return ("Kamu agen dengan memori Taiji + gbrain. gbrain = SSOT facts/preferensi/decisions. "
            "taiji_ask untuk retrieval chunk docs vault sebelum broad search; resonance rendah = lebih baik; "
            "verifikasi chunk via slug/heading_path; LOW_CONFIDENCE/NO_CONFIDENT_MATCH lanjut file/code search. "
            "taiji_learn hanya lesson durable terverifikasi. Saat ragu pakai taiji_feel.")

if __name__ == "__main__":
    _log("MCP Server jalan (stdio). Connect dari opencode.json")
    mcp.run()