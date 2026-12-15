# taiji_hardware_probe.py - PART 1/3
# Probe hardware -> tetapkan sweetspot Taiji otomatis
# Usage: python taiji_hardware_probe.py
import json, time, platform, os
try:
    import torch
    HAS_TORCH = True
except:
    HAS_TORCH = False
    torch = None
try:
    import psutil
    HAS_PSUTIL = True
except:
    HAS_PSUTIL = False

def get_ram_gb():
    if HAS_PSUTIL:
        return round(psutil.virtual_memory().total / (1024**3), 1)
    return 8.0

def get_cpu_cores():
    return os.cpu_count() or 4

def get_gpu_info():
    info = {"has_gpu": False, "name": "None", "vram_gb": 0.0, "device": "cpu"}
    if not HAS_TORCH:
        return info
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram = round(props.total_memory / (1024**3), 1)
            info = {"has_gpu": True, "name": name, "vram_gb": vram, "device": "cuda"}
        except:
            pass
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info = {"has_gpu": True, "name": "Apple MPS", "vram_gb": get_ram_gb()*0.5, "device": "mps"}
    return info
# taiji_hardware_probe.py - PART 2/3
def bench_matmul(dim, batch, device, iters=20):
    if not HAS_TORCH:
        return 999.0
    try:
        x = torch.randn(batch, dim, device=device)
        w = torch.randn(dim, dim, device=device)
        for _ in range(3):
            _ = x @ w
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            _ = x @ w
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        return round((t1-t0)/iters*1000, 2)
    except:
        return 999.0

def decide_sweetspot(ram_gb, cores, gpu, bench_256, bench_512):
    if gpu["has_gpu"] and gpu["vram_gb"] >= 24 and ram_gb >= 32:
        tier = "Server / GPU A100"
        cfg = {"dim": 512, "depth": 16, "layers": 4, "heads": 4, "top_k": 5, "batch": 128, "N_max": 200000, "lr": 0.001}
    elif (gpu["has_gpu"] and gpu["vram_gb"] >= 8) or (ram_gb >= 16 and cores >= 8):
        tier = "Laptop bagus / Colab T4 - SWEETSPOT"
        cfg = {"dim": 256, "depth": 12, "layers": 4, "heads": 4, "top_k": 5, "batch": 64, "N_max": 50000, "lr": 0.001}
    else:
        tier = "Laptop biasa / CPU / HP"
        cfg = {"dim": 128, "depth": 8, "layers": 4, "heads": 4, "top_k": 5, "batch": 32, "N_max": 10000, "lr": 0.001}
    if bench_256 > 30 and cfg["dim"] >= 256:
        print(f"  ! Bench 256 lambat ({bench_256}ms), turun ke 128")
        cfg["dim"] = 128; cfg["depth"] = 8; cfg["batch"] = 32; cfg["N_max"] = 10000
        tier += " (diturunkan karena bench lambat)"
    if bench_512 < 15 and gpu["has_gpu"] and gpu["vram_gb"] >= 16:
        print(f"  + Bench 512 cepat ({bench_512}ms), naik ke 512")
        cfg["dim"] = 512; cfg["depth"] = 16; cfg["batch"] = 128; cfg["N_max"] = 200000
        tier += " (dinaikkan karena bench cepat)"
    cfg["use_lorentz_ip"] = True
    cfg["vocab_dynamic"] = True
    cfg["device"] = gpu["device"] if gpu["has_gpu"] else "cpu"
    return tier, cfg
# taiji_hardware_probe.py - PART 3/3
def main():
    print("="*60)
    print("Taiji Hardware Probe - Kertas menyesuaikan tangan")
    print("="*60)
    ram = get_ram_gb()
    cores = get_cpu_cores()
    gpu = get_gpu_info()
    os_name = f"{platform.system()} {platform.machine()}"
    print(f"OS  : {os_name}")
    print(f"CPU : {cores} cores")
    print(f"RAM : {ram} GB")
    print(f"GPU : {gpu['name']} | VRAM {gpu['vram_gb']} GB | {gpu['device']}")
    device = gpu["device"] if gpu["has_gpu"] else "cpu"
    print("\n[Bench] Mengukur kecepatan melipat...")
    b128 = bench_matmul(128, 32, device)
    b256 = bench_matmul(256, 64, device)
    b512 = bench_matmul(512, 128, device)
    print(f"  dim 128 : {b128} ms")
    print(f"  dim 256 : {b256} ms")
    print(f"  dim 512 : {b512} ms")
    tier, cfg = decide_sweetspot(ram, cores, gpu, b256, b512)
    print("\n" + "="*60)
    print(f"SWEETSPOT: {tier}")
    print("="*60)
    for k, v in cfg.items():
        print(f"  {k:18} : {v}")
    out = {"hardware": {"os": os_name, "cpu_cores": cores, "ram_gb": ram, "gpu": gpu},
           "bench_ms": {"dim128": b128, "dim256": b256, "dim512": b512},
           "tier": tier, "config": cfg,
           "note": "Filosofi tetap sama. Hanya kertasnya yang menyesuaikan tangan."}
    # Simpan selalu di folder proyek (relatif file ini), bukan CWD
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taiji_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Saved] {cfg_path}")
    print(f"Cara pakai: cfg = json.load(open(r'{cfg_path}'))['config']")

if __name__ == "__main__":
    main()