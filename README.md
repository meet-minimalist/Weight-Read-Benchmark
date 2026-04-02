# tensor-tile-bench

A benchmark for **partial (tiled) tensor weight reads** from large model weight files.

Instead of loading entire tensors into memory, real inference systems often need
only a small 2-D slice — a *tile* — of a weight matrix at a time. This repo measures
how fast different file formats and I/O strategies can serve those tiles.

---

## What it benchmarks

Four I/O methods are compared across configurable tile sizes (e.g. 16×16 up to 256×256):

| Method | Description |
|---|---|
| **seek+read** | `open()` → `seek()` → `read()` on every tile request. Simplest approach. |
| **mmap** | File memory-mapped once at startup. Tiles are addressed directly in virtual memory — no syscall per read. |
| **safetensors** | HuggingFace format. Loads the *full tensor* then slices in Python. Fast for whole-tensor loads, not designed for tiling. |
| **HDF5** | `h5py` with chunked datasets. Native 2-D slicing — only fetches the chunks that overlap the requested tile. |

Each method is warmed up before timing, and every method uses the **same random tile
access plan** so comparisons are fair.

---

## Key findings

Results vary significantly across hardware (see [`results/`](./results/) for raw data),
but the general pattern is consistent:

```
mmap  <<  seek+read  <<  HDF5  <<  safetensors
(fastest)                           (slowest for tiling)
```

- **mmap is fastest** (often 3–17× faster than seek+read) because the OS page cache
  serves repeated accesses without any syscall overhead. The advantage is largest at
  small tile sizes where syscall cost dominates data transfer cost.

- **seek+read** degrades gracefully. As tile size grows, data transfer cost dominates
  and the gap with mmap narrows. Good choice if you can't keep a file descriptor open.

- **HDF5** is stable (~1–5 ms per tile) regardless of tile size when chunk size
  matches tile size at save time. The `h5py.File()` Python overhead per call is the
  main cost. Suitable when you want a library-managed format with native slicing.

- **safetensors** always loads the entire tensor (~3–300 ms depending on tensor size)
  regardless of tile size. It was designed for safe whole-tensor loading, not
  intra-tensor random access. Avoid it for tiling workloads.

### Percentile metrics explained

Each method reports:

| Metric | Meaning |
|---|---|
| **Mean** | Average read time. Can be skewed by outliers. |
| **P50** | Median — 50% of reads were faster than this. The "typical" read. |
| **P90** | 90% of reads were faster. Catches moderate slowdowns. |
| **P95** | 95% of reads were faster. What most users will experience. |
| **P99** | 99% of reads were faster. Worst-case a real user will likely hit. |
| **Max** | The single slowest read in the run (often an OS scheduling spike). |

> P99 matters more than mean in production — a fast mean with a bad P99
> means some requests will be noticeably slow.

### Speedup calculation

```
speedup = baseline_mean / method_mean
```

Speedup is calculated relative to `seek+read` (baseline = 1.00×).
Values **> 1** are faster than seek+read. Values **< 1** are slower.

---

## Why tile-level access matters

Standard formats like `torch.save` and `safetensors` are optimised for loading entire
weight matrices. But in some systems you only need part of a matrix:

- **Mixture-of-experts** models activate a subset of expert weight blocks per token
- **Sparse attention** patterns only touch certain head/layer slices
- **Memory-constrained inference** (Raspberry Pi, edge devices) cannot fit all weights in RAM
- **Streaming inference** loads weights on demand as computation proceeds

In these cases, the ability to seek to and read an arbitrary tile without loading the
rest of the tensor is critical for both latency and memory usage.

---

## How the custom binary format works

The custom `.bin` format used by `seek+read` and `mmap` is deliberately minimal:

```
┌──────────────────────────────────────────────────────┐
│  8 bytes  — length of the JSON header (little-endian)│
├──────────────────────────────────────────────────────┤
│  N bytes  — JSON header                              │
│  {                                                   │
│    "layer.name": {                                   │
│      "dtype":    "<f4",       ← numpy dtype string   │
│      "shape":    [4096, 1024],                       │
│      "offset":   0,           ← byte offset in data  │
│      "size":     16777216,    ← bytes                │
│      "itemsize": 4                                   │
│    }, ...                                            │
│  }                                                   │
├──────────────────────────────────────────────────────┤
│  Raw float32 tensor bytes — contiguous, no padding   │
│  [layer0 bytes][layer1 bytes][layer2 bytes]...       │
└──────────────────────────────────────────────────────┘
```

To read tile `[r0:r1, c0:c1]` of a layer:

```python
row_stride  = ncols * itemsize
byte_offset = 8 + header_size + layer_offset + r0 * row_stride
byte_size   = (r1 - r0) * row_stride

# seek or mmap to byte_offset, read byte_size bytes
# reshape to (r1-r0, ncols), then slice [:, c0:c1] in memory
```

Column slicing is always done in memory after reading full rows, because
columns are not contiguous in row-major layout.

---

## Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run with defaults

```bash
python benchmark.py
```

Runs 300 reads per method across tile sizes 16, 32, 64, 128, 256 using the
`default` layer preset (~650 MB).

### Full options

```bash
python benchmark.py \
  --reads  500 \               # reads per method per tile size
  --tiles  16,32,64,128,256 \  # tile sizes to test
  --layers default \           # small | default | large
  --tag    macbook-m3 \        # label prepended to results folder name
  --outdir ./results           # where to save results
```

### Layer presets

| Preset | Approx size | Use case |
|---|---|---|
| `small` | ~150 MB | Quick test, low-RAM machines (Raspberry Pi) |
| `default` | ~650 MB | Standard laptop/desktop benchmark |
| `large` | ~2 GB | High-RAM machines, server benchmarks |

### Results

Each run saves two files to `./results/<system-slug>/`:

- `YYYYMMDD_HHMMSS.json` — full structured results with system info
- `YYYYMMDD_HHMMSS.md`   — human-readable markdown summary

---

## Results across systems

Community results are stored in [`results/`](./results/). Each subdirectory is named
after the system that produced it. Submit your results via pull request!

| System | CPU | RAM | RAM BW | Best method |
|---|---|---|---|---|
| *(your system here)* | | | | |

To contribute your results:
1. Run `python benchmark.py --tag <your-machine-name>`
2. Commit the files added to `./results/`
3. Open a pull request and add a row to the table above

---

## Project structure

```
tensor-tile-bench/
├── benchmark.py       # main benchmark script
├── requirements.txt   # Python dependencies
├── README.md          # this file
└── results/           # benchmark results per system
    └── <system-slug>/
        ├── YYYYMMDD_HHMMSS.json
        └── YYYYMMDD_HHMMSS.md
```

---

## Limitations and notes

- **RAM bandwidth proxy** is measured with a numpy array sum, which is a rough
  approximation. Use the STREAM benchmark for accurate memory bandwidth numbers.
- **Disk speed** is measured with a single sequential read after a best-effort
  page cache drop. Repeated runs may be faster due to OS caching.
- **safetensors** results are intentionally included even though it's not designed
  for tiling, to show the cost of the "load full tensor" approach.
- Results on cloud VMs (Colab, etc.) will vary run-to-run due to shared hardware.
- All timing is wall-clock time including Python overhead — not just I/O time.

---

## License

MIT