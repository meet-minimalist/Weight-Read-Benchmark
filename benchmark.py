"""
tensor-tile-bench — benchmark.py
=================================
Benchmarks partial (tiled) tensor weight reads across four I/O methods:
  1. seek+read      — open / seek / read on every call   (custom binary)
  2. mmap           — memory-mapped file kept open        (custom binary)
  3. safetensors    — HuggingFace format (full-tensor load then slice)
  4. HDF5           — h5py native 2-D slicing

Run:
    python benchmark.py [--reads N] [--tiles 16,32,64,128,256] [--layers small|large]

Results are saved to ./results/<system-slug>/
"""

import os, sys, json, mmap, struct, time, random, shutil, argparse
import platform, subprocess, socket
from datetime import datetime

import numpy as np
import psutil
import h5py
from safetensors.numpy import save_file
from safetensors import safe_open

# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Tiled tensor read benchmark")
    p.add_argument("--reads",  type=int, default=300,
                   help="Random reads per method per tile size (default: 300)")
    p.add_argument("--tiles",  type=str, default="16,32,64,128,256",
                   help="Comma-separated tile sizes (default: 16,32,64,128,256)")
    p.add_argument("--layers", type=str, default="default",
                   choices=["small", "default", "large"],
                   help="Layer preset: small (~150 MB), default (~650 MB), large (~2 GB)")
    p.add_argument("--tag",    type=str, default="",
                   help="Optional label for this run (e.g. 'macbook-m3', 'rpi5')")
    p.add_argument("--outdir", type=str, default="./results",
                   help="Root directory for results (default: ./results)")
    return p.parse_args()

# ── Layer presets ─────────────────────────────────────────────────────────────

LAYER_PRESETS = {
    "small": {
        "embed.weight":             (10000, 512),
        "encoder.layer0.ffn.fc1":  (2048,  512),
        "encoder.layer0.ffn.fc2":  (512,   2048),
        "decoder.layer0.ffn.fc1":  (2048,  512),
        "decoder.layer0.ffn.fc2":  (512,   2048),
        "lm_head.weight":          (10000, 512),
    },
    "default": {
        "embed.weight":              (50000, 1024),
        "encoder.layer0.attn.qkv":  (3072,  1024),
        "encoder.layer0.ffn.fc1":   (4096,  1024),
        "encoder.layer0.ffn.fc2":   (1024,  4096),
        "encoder.layer1.attn.qkv":  (3072,  1024),
        "encoder.layer1.ffn.fc1":   (4096,  1024),
        "encoder.layer1.ffn.fc2":   (1024,  4096),
        "encoder.layer2.ffn.fc1":   (4096,  1024),
        "encoder.layer2.ffn.fc2":   (1024,  4096),
        "decoder.layer0.ffn.fc1":   (4096,  1024),
        "decoder.layer0.ffn.fc2":   (1024,  4096),
        "decoder.layer1.ffn.fc1":   (4096,  1024),
        "decoder.layer1.ffn.fc2":   (1024,  4096),
        "lm_head.weight":            (50000, 1024),
    },
    "large": {
        "embed.weight":              (100000, 2048),
        "encoder.layer0.attn.qkv":  (6144,   2048),
        "encoder.layer0.ffn.fc1":   (8192,   2048),
        "encoder.layer0.ffn.fc2":   (2048,   8192),
        "encoder.layer1.attn.qkv":  (6144,   2048),
        "encoder.layer1.ffn.fc1":   (8192,   2048),
        "encoder.layer1.ffn.fc2":   (2048,   8192),
        "encoder.layer2.ffn.fc1":   (8192,   2048),
        "encoder.layer2.ffn.fc2":   (2048,   8192),
        "decoder.layer0.ffn.fc1":   (8192,   2048),
        "decoder.layer0.ffn.fc2":   (2048,   8192),
        "decoder.layer1.ffn.fc1":   (8192,   2048),
        "decoder.layer1.ffn.fc2":   (2048,   8192),
        "lm_head.weight":            (100000, 2048),
    },
}

# ── System info ───────────────────────────────────────────────────────────────

def get_cpu_name():
    """Best-effort CPU name across Linux / macOS / Windows."""
    try:
        if platform.system() == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
            return out.strip()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":")[1].strip()
            # Raspberry Pi / ARM — try /proc/device-tree
            try:
                with open("/proc/device-tree/model", "rb") as f:
                    return f.read().decode("utf-8", errors="replace").strip("\x00")
            except FileNotFoundError:
                pass
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"], text=True)
            lines = [l.strip() for l in out.strip().splitlines() if l.strip()]
            return lines[-1] if lines else "Unknown"
    except Exception:
        pass
    return platform.processor() or "Unknown"


def measure_ram_bandwidth_gbs(size_mb: int = 400) -> float:
    """
    Estimate memory read bandwidth by summing a large float32 array.
    This is a rough proxy — actual STREAM benchmark is more accurate,
    but requires no external tools.
    """
    n   = (size_mb * 1024 * 1024) // 4      # number of float32 elements
    arr = np.ones(n, dtype=np.float32)
    # warm up
    _ = arr.sum()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = arr.sum()
        times.append(time.perf_counter() - t0)
    median_s = float(np.median(times))
    return arr.nbytes / median_s / 1e9


def measure_disk_read_speed_gbs(tmp_path: str, size_mb: int = 256) -> float:
    """Write a temp file then read it back sequentially to estimate disk throughput."""
    path = os.path.join(tmp_path, "_disk_bench_tmp.bin")
    data = os.urandom(size_mb * 1024 * 1024)
    with open(path, "wb") as f:
        f.write(data)
    # drop file from OS page cache if possible (Linux only)
    try:
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("1")
    except Exception:
        pass
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        _ = f.read()
    elapsed = time.perf_counter() - t0
    os.remove(path)
    return len(data) / elapsed / 1e9


def collect_system_info(tmp_path: str) -> dict:
    """Collect hardware + OS details into a structured dict."""
    print("Collecting system information...")
    ram     = psutil.virtual_memory()
    swap    = psutil.swap_memory()
    try:
        freq = psutil.cpu_freq()
        freq_max_mhz = round(freq.max) if freq and freq.max else None
    except Exception:
        freq_max_mhz = None

    print("  Measuring RAM bandwidth...")
    ram_bw = measure_ram_bandwidth_gbs()

    print("  Measuring disk read speed...")
    disk_bw = measure_disk_read_speed_gbs(tmp_path)

    info = {
        "timestamp":          datetime.utcnow().isoformat() + "Z",
        "hostname":           socket.gethostname(),
        "os":                 f"{platform.system()} {platform.release()}",
        "os_version":         platform.version(),
        "architecture":       platform.machine(),
        "python_version":     platform.python_version(),
        "cpu_name":           get_cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores":  psutil.cpu_count(logical=True),
        "cpu_freq_max_mhz":   freq_max_mhz,
        "ram_total_gb":       round(ram.total / 1e9, 2),
        "ram_available_gb":   round(ram.available / 1e9, 2),
        "swap_total_gb":      round(swap.total / 1e9, 2),
        "ram_bandwidth_gbs":  round(ram_bw, 2),
        "disk_read_speed_gbs": round(disk_bw, 2),
    }

    # Disk info for the partition containing our working dir
    try:
        disk = psutil.disk_usage(tmp_path)
        info["disk_total_gb"] = round(disk.total / 1e9, 2)
        info["disk_free_gb"]  = round(disk.free  / 1e9, 2)
    except Exception:
        pass

    return info


def print_system_info(info: dict):
    W = 68
    print(f"\n{'═'*W}")
    print("  SYSTEM CONFIGURATION")
    print(f"{'─'*W}")
    rows = [
        ("Hostname",          info["hostname"]),
        ("OS",                info["os"]),
        ("Architecture",      info["architecture"]),
        ("Python",            info["python_version"]),
        ("CPU",               info["cpu_name"]),
        ("Physical cores",    info["cpu_physical_cores"]),
        ("Logical cores",     info["cpu_logical_cores"]),
        ("CPU max freq",      f"{info['cpu_freq_max_mhz']} MHz" if info["cpu_freq_max_mhz"] else "N/A"),
        ("RAM total",         f"{info['ram_total_gb']} GB"),
        ("RAM available",     f"{info['ram_available_gb']} GB"),
        ("RAM bandwidth",     f"~{info['ram_bandwidth_gbs']} GB/s  (numpy sum proxy)"),
        ("Disk read speed",   f"~{info['disk_read_speed_gbs']} GB/s  (sequential read)"),
    ]
    for label, value in rows:
        print(f"  {label:<22} {value}")
    print(f"{'═'*W}\n")

# ── File save helpers ─────────────────────────────────────────────────────────

def generate_weights(layers: dict) -> dict:
    weights = {}
    total   = 0
    for name, shape in layers.items():
        arr           = np.random.randn(*shape).astype(np.float32)
        weights[name] = arr
        total        += arr.nbytes
    print(f"  {len(layers)} layers  |  {total/1e9:.2f} GB total")
    return weights


def save_custom(weights: dict, path: str):
    metadata = {}
    offset   = 0
    for name, arr in weights.items():
        metadata[name] = {
            "dtype":    arr.dtype.str,
            "shape":    list(arr.shape),
            "offset":   offset,
            "size":     arr.nbytes,
            "itemsize": arr.itemsize,
        }
        offset += arr.nbytes
    header = json.dumps(metadata).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for arr in weights.values():
            f.write(arr.tobytes())


def save_safetensors(weights: dict, path: str):
    save_file(weights, path)


def save_hdf5(weights: dict, path: str, max_tile: int):
    with h5py.File(path, "w") as f:
        for name, arr in weights.items():
            r, c = arr.shape
            f.create_dataset(name, data=arr,
                             chunks=(min(max_tile, r), min(max_tile, c)))

# ── Read helpers ──────────────────────────────────────────────────────────────

def load_custom_header(path: str):
    with open(path, "rb") as f:
        hdr_size = struct.unpack("<Q", f.read(8))[0]
        metadata = json.loads(f.read(hdr_size))
    return metadata, 8 + hdr_size


def read_tile_seek(path, metadata, header_bytes, name, r0, r1, c0, c1):
    meta       = metadata[name]
    shape      = meta["shape"]
    dtype      = np.dtype(meta["dtype"])
    row_stride = shape[1] * meta["itemsize"]
    offset     = header_bytes + meta["offset"] + r0 * row_stride
    size       = (r1 - r0) * row_stride
    with open(path, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    return np.frombuffer(raw, dtype=dtype).reshape(r1 - r0, shape[1])[:, c0:c1]


def read_tile_mmap(mm, metadata, header_bytes, name, r0, r1, c0, c1):
    meta       = metadata[name]
    shape      = meta["shape"]
    dtype      = np.dtype(meta["dtype"])
    row_stride = shape[1] * meta["itemsize"]
    start      = header_bytes + meta["offset"] + r0 * row_stride
    size       = (r1 - r0) * row_stride
    raw  = mm[start : start + size]
    return np.frombuffer(raw, dtype=dtype).reshape(r1 - r0, shape[1])[:, c0:c1]


def read_tile_safetensors(path, name, r0, r1, c0, c1):
    with safe_open(path, framework="numpy") as f:
        arr = f.get_tensor(name)
    return arr[r0:r1, c0:c1]


def read_tile_hdf5(path, name, r0, r1, c0, c1):
    with h5py.File(path, "r") as f:
        return f[name][r0:r1, c0:c1]

# ── Read plan ─────────────────────────────────────────────────────────────────

def build_plan(layers: dict, num_reads: int, tile_size: int) -> list:
    names = list(layers.keys())
    plan  = []
    for _ in range(num_reads * 3):           # generate extra, filter below
        name         = random.choice(names)
        nrows, ncols = layers[name]
        max_tile_r   = nrows // tile_size - 1
        max_tile_c   = ncols // tile_size - 1
        if max_tile_r < 1 or max_tile_c < 1:
            continue
        tr = random.randint(0, max_tile_r)
        tc = random.randint(0, max_tile_c)
        r0, r1 = tr * tile_size, tr * tile_size + tile_size
        c0, c1 = tc * tile_size, tc * tile_size + tile_size
        plan.append((name, r0, r1, c0, c1))
        if len(plan) >= num_reads:
            break
    return plan

# ── Benchmark runner ──────────────────────────────────────────────────────────

METHODS = ["seek+read", "mmap", "safetensors", "HDF5"]


def run_one(label: str, read_fn, plan: list) -> dict:
    # warm-up (primes OS page cache, file handle pools, etc.)
    for args in plan[:min(5, len(plan))]:
        read_fn(*args)
    times = []
    for args in plan:
        t0 = time.perf_counter()
        read_fn(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "label":  label,
        "n":      len(times),
        "mean":   round(float(np.mean(times)),              4),
        "p50":    round(float(np.percentile(times, 50)),    4),
        "p90":    round(float(np.percentile(times, 90)),    4),
        "p95":    round(float(np.percentile(times, 95)),    4),
        "p99":    round(float(np.percentile(times, 99)),    4),
        "min":    round(float(np.min(times)),               4),
        "max":    round(float(np.max(times)),               4),
        "total":  round(float(np.sum(times)) / 1000,        4),
    }

# ── Pretty printers ───────────────────────────────────────────────────────────

def print_tile_table(tile_size: int, results: list):
    slowest = max(r["mean"] for r in results)
    W = 108
    print(f"\n{'═'*W}")
    print(f"  Tile {tile_size}×{tile_size}   |   {results[0]['n']} reads per method")
    print(f"{'─'*W}")
    print(f"  {'Method':<16} {'Mean':>8} {'P50':>8} {'P90':>8} {'P95':>8} "
          f"{'P99':>8} {'Min':>8} {'Max':>8} {'Speedup':>9}  Bar")
    print(f"{'─'*W}")
    for r in results:
        spd = slowest / r["mean"]
        print(f"  {r['label']:<16}"
              f" {r['mean']:>7.2f}ms"
              f" {r['p50']:>7.2f}ms"
              f" {r['p90']:>7.2f}ms"
              f" {r['p95']:>7.2f}ms"
              f" {r['p99']:>7.2f}ms"
              f" {r['min']:>7.2f}ms"
              f" {r['max']:>7.2f}ms")
    print(f"{'═'*W}")


def print_summary(all_results: dict):
    W = 80
    print(f"\n\n{'═'*W}")
    print("  SUMMARY — Mean read time (ms) per tile size")
    print(f"{'─'*W}")
    col = 14
    print(f"  {'Tile':<10}" + "".join(f"{m:>{col}}" for m in METHODS))
    print(f"{'─'*W}")
    for ts, results in all_results.items():
        row = f"  {str(ts)+'×'+str(ts):<10}"
        for m in METHODS:
            r   = next(x for x in results if x["label"] == m)
            row += f"{r['mean']:>{col-4}.2f} ms    "
        print(row)
    print(f"{'─'*W}")

    print(f"\n\n{'═'*W}")
    print("  SPEEDUP vs seek+read  (values >1 = faster than seek+read)")
    print(f"{'─'*W}")
    print(f"  {'Tile':<10}" + "".join(f"{m:>{col}}" for m in METHODS))
    print(f"{'─'*W}")
    for ts, results in all_results.items():
        base = next(x for x in results if x["label"] == "seek+read")["mean"]
        row  = f"  {str(ts)+'×'+str(ts):<10}"
        for m in METHODS:
            r   = next(x for x in results if x["label"] == m)
            row += f"{base/r['mean']:>{col-3}.2f}x    "
        print(row)
    print(f"{'═'*W}\n")

# ── Result persistence ────────────────────────────────────────────────────────

def make_system_slug(info: dict, tag: str) -> str:
    """Create a filesystem-friendly folder name for this system."""
    cpu = info["cpu_name"].lower()
    # shorten common CPU names
    for pat, rep in [
        ("intel(r) core(tm)", "intel"),
        ("amd ryzen", "amd-ryzen"),
        ("apple m", "apple-m"),
        ("cortex", "arm-cortex"),
    ]:
        cpu = cpu.replace(pat, rep)
    cpu   = "".join(c if c.isalnum() or c in "-_" else "-" for c in cpu)
    cpu   = cpu.strip("-")[:40]
    os_   = info["os"].lower().replace(" ", "-").replace("/", "-")[:20]
    slug  = f"{cpu}_{os_}"
    if tag:
        slug = f"{tag}_{slug}"
    return slug


def save_results(outdir: str, slug: str, system_info: dict,
                 all_results: dict, config: dict):
    """Save JSON results + a per-run markdown summary."""
    run_dir = os.path.join(outdir, slug)
    os.makedirs(run_dir, exist_ok=True)

    ts    = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base  = os.path.join(run_dir, ts)

    # ── JSON ──
    payload = {
        "config":      config,
        "system_info": system_info,
        "results":     {
            str(ts_): [r for r in res]
            for ts_, res in all_results.items()
        },
    }
    json_path = base + ".json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    # ── Per-run markdown ──
    md_path = base + ".md"
    with open(md_path, "w") as f:
        f.write(f"# Benchmark Run : {ts}\n\n")
        f.write(f"**System:** {system_info['cpu_name']}  \n")
        f.write(f"**OS:** {system_info['os']}  \n")
        f.write(f"**RAM:** {system_info['ram_total_gb']} GB  \n")
        f.write(f"**RAM bandwidth:** ~{system_info['ram_bandwidth_gbs']} GB/s  \n")
        f.write(f"**Disk read speed:** ~{system_info['disk_read_speed_gbs']} GB/s  \n")
        f.write(f"**Reads per method per tile:** {config['num_reads']}  \n")
        f.write(f"**Layer preset:** {config['layer_preset']}  \n\n")

        f.write("## Mean read time (ms)\n\n")
        f.write("| Tile | " + " | ".join(METHODS) + " |\n")
        f.write("|------|" + "|".join(["------"] * len(METHODS)) + "|\n")
        for ts_, res in all_results.items():
            row = f"| {ts_} × {ts_} |"
            for m in METHODS:
                r    = next(x for x in res if x["label"] == m)
                row += f" {r['mean']:.2f} ms |"
            f.write(row + "\n")

        f.write("\n## Speedup vs seek+read\n\n")
        f.write("| Tile | " + " | ".join(METHODS) + " |\n")
        f.write("|------|" + "|".join(["------"] * len(METHODS)) + "|\n")
        for ts_, res in all_results.items():
            base_mean = next(x for x in res if x["label"] == "seek+read")["mean"]
            row = f"| {ts_} × {ts_} |"
            for m in METHODS:
                r    = next(x for x in res if x["label"] == m)
                row += f" {base_mean/r['mean']:.2f}x |"
            f.write(row + "\n")

    print(f"\n  Results saved to: {run_dir}/")
    print(f"    {os.path.basename(json_path)}")
    print(f"    {os.path.basename(md_path)}")
    return run_dir

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args       = parse_args()
    tile_sizes = [int(t) for t in args.tiles.split(",")]
    layers     = LAYER_PRESETS[args.layers]

    random.seed(42)
    np.random.seed(42)

    tmp_dir = "./benchmark_tmp_files"
    os.makedirs(tmp_dir, exist_ok=True)

    custom_path = os.path.join(tmp_dir, "weights.bin")
    st_path     = os.path.join(tmp_dir, "weights.safetensors")
    h5_path     = os.path.join(tmp_dir, "weights.h5")

    # ── System info ──
    sys_info = collect_system_info(tmp_dir)
    print_system_info(sys_info)

    # ── Generate + save ──
    print("Generating weights...")
    weights = generate_weights(layers)

    print("Saving files...")
    save_custom(weights, custom_path)
    save_safetensors(weights, st_path)
    save_hdf5(weights, h5_path, max_tile=max(tile_sizes))
    print(f"  Custom binary : {os.path.getsize(custom_path)/1e9:.2f} GB")
    print(f"  Safetensors   : {os.path.getsize(st_path)/1e9:.2f} GB")
    print(f"  HDF5          : {os.path.getsize(h5_path)/1e9:.2f} GB\n")
    del weights

    # ── Open mmap once for all tile sizes ──
    f_mm = open(custom_path, "rb")
    mm   = mmap.mmap(f_mm.fileno(), length=0, access=mmap.ACCESS_READ)
    metadata, header_bytes = load_custom_header(custom_path)

    all_results = {}

    for tile_size in tile_sizes:
        print(f"\n── Tile {tile_size}×{tile_size} ".ljust(50, "─"))
        plan = build_plan(layers, args.reads, tile_size)
        if not plan:
            print(f"  Skipped — layers too small for tile size {tile_size}")
            continue

        results = []
        for label, fn in [
            ("seek+read",   lambda n,r0,r1,c0,c1: read_tile_seek(
                                custom_path, metadata, header_bytes, n,r0,r1,c0,c1)),
            ("mmap",        lambda n,r0,r1,c0,c1: read_tile_mmap(
                                mm, metadata, header_bytes, n,r0,r1,c0,c1)),
            ("safetensors", lambda n,r0,r1,c0,c1: read_tile_safetensors(
                                st_path, n,r0,r1,c0,c1)),
            ("HDF5",        lambda n,r0,r1,c0,c1: read_tile_hdf5(
                                h5_path, n,r0,r1,c0,c1)),
        ]:
            print(f"  {label}...")
            results.append(run_one(label, fn, plan))

        all_results[tile_size] = results
        print_tile_table(tile_size, results)

    mm.close()
    f_mm.close()
    shutil.rmtree(tmp_dir)

    print_summary(all_results)

    # ── Save results ──
    config = {
        "num_reads":    args.reads,
        "tile_sizes":   tile_sizes,
        "layer_preset": args.layers,
        "tag":          args.tag,
    }
    slug = make_system_slug(sys_info, args.tag)
    save_results(args.outdir, slug, sys_info, all_results, config)


if __name__ == "__main__":
    main()