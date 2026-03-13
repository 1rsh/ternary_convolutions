# Ternary CNN

> Ternary-weight CNN for CIFAR-10 with a hand-written SIMD C++ inference kernel — no float multiplications, ~94% weight compression.

---

## Highlights

- Weights constrained to **{−1, 0, +1}** using scale-based quantization
- **Quantization-Aware Training** with Straight-Through Estimator (STE)
- Weights packed into two **1-bit bitmasks** (pos/neg) — ~93.75% smaller than float32
- Custom C++ kernel using **NEON** (Apple Silicon) or **AVX2** (x86) — no im2col, no weight expansion
- **1.46× faster** full-model inference vs pure-Python equivalent

---

## Architecture

**StellonNet** — a compact CNN trained on CIFAR-10.

```
Input (3×32×32)
  → Conv(3→128, 5×5) + BN + ReLU
  → Conv(128→128, 5×5) + BN + ReLU + MaxPool
  → Conv(128→256, 3×3) + BN + ReLU
  → Conv(256→256, 3×3) + BN + ReLU + MaxPool
  → Flatten → Dense(1024) + BN + ReLU
  → Dense(512) + BN + ReLU
  → Dense(10)
```

~18.6M parameters total.

---

## Quantization

Each conv weight is snapped to the nearest value in {−1, 0, +1}:

```
scale = 1 / mean(|W|)
W_q   = round(W · scale).clamp(−1, 1)
```

QAT fine-tunes the model with ternary weights using STE so gradients pass through the `round` operation.

---

## Weight Compression

Ternary weights are stored as two bit-packed arrays — one marking `+1` positions, one for `−1`. Zero weights occupy no bits.

| Format | Bits / weight |
|---|---|
| float32 | 32 |
| Ternary (theoretical min) | ~1.58 |
| This impl (2 × 1-bit masks) | 2 |
| **Compression vs float32** | **~93.75%** |

Per-layer results on the trained model:

| Layer | Compression |
|---|---|
| conv1 (3→128, 5×5) | 92.0% |
| conv2 (128→128, 5×5) | 93.7% |
| conv3 (128→256, 3×3) | 93.7% |
| conv4 (256→256, 3×3) | 93.7% |

---

## C++ SIMD Kernel

The kernel (`ggml.cpp` + `ternary_conv_cpp.cpp`) is a PyTorch C++ extension that runs ternary convolution entirely in the bit-packed domain — weights are never expanded back to float at any point during inference.

### How it works

A standard float conv computes `output += weight * input` for every weight element. With ternary weights, `weight` is always −1, 0, or +1, so the multiply reduces to a conditional add or subtract:

```
if   pos_bit == 1:  acc += input   # weight = +1
elif neg_bit == 1:  acc -= input   # weight = −1
else:               (skip)         # weight =  0
```

The kernel reads one bit at a time from the packed bitmasks and accumulates directly into the output — **no float multiplication, no weight expansion, no im2col**.

### SIMD tiling

To keep SIMD registers fully occupied, the kernel processes multiple output channels simultaneously per input patch:

- **NEON** (Apple Silicon): 8 output channels per pass — fits comfortably in Apple Silicon's 32 NEON registers (16 accumulators + 2 input vectors + 2 temporaries)
- **AVX2** (x86): 4 output channels per pass — sized to fit in 16 YMM registers

### Parallelism

The `N × Ho × Wo` output positions are split across CPU threads using `at::parallel_for`. Grain size is set to `M / (threads × 4)` so each thread gets ~4 tasks, keeping all cores busy even for small layers without over-partitioning large ones.

Each thread owns a **thread-local patch buffer** — a flat `float[]` that holds one gathered input patch (size `IC × KH × KW`). It is allocated once on first use and reused for every subsequent task on that thread, avoiding any per-patch heap allocation in the hot path.

### Build

```bash
python setup_conv.py build_ext --inplace
```

Or JIT from Python:

```python
import setup_conv
ternary_conv_cpp = setup_conv.load()
```

### Usage

```python
from torch import nn
import setup_conv

ternary_conv_cpp = setup_conv.load()

# Pack trained conv weights
pos_w, neg_w = ternary_conv_cpp.pack_ternary_conv(conv.weight.data, OC, IC, KH, KW)

# Run forward pass
out = ternary_conv_cpp.forward_bitnet(
    x, pos_w, neg_w, scale_inv, bias,
    IC, OC, KH, KW, stride, padding
)
```

---

## Benchmarks

**Single layer** — `Conv2d(3→128, 5×5)`, batch=16, input 32×32:

| Implementation | Latency |
|---|---|
| `nn.Conv2d` float32 | 5.83 ms ± 0.05 ms |
| `TernaryConv2dCpp` | 3.87 ms ± 0.16 ms |

**Full model** — batch=1, input 32×32:

| Implementation | Latency |
|---|---|
| Python `BitmaskTernaryConv2d` | 15.59 ms ± 1.46 ms |
| `TernaryConv2dCpp` | 10.71 ms ± 3.40 ms |
| **Speedup** | **1.46×** |

Speedup increases at smaller batch sizes — making this especially suitable for edge/on-device inference.

---

## Project Structure

```
.
├── main.ipynb              # Training, QAT, compression, and benchmarking
├── ggml.cpp                # SIMD kernel: weight packing + NEON/AVX2 inner loop
├── ternary_conv_cpp.cpp    # PyTorch C++ extension (forward_bitnet, pack_ternary_conv)
├── setup_conv.py           # Build script
└── models/
    ├── stellonnet_base.pt       # Full-precision baseline
    ├── stellonnet_ternary.pt    # Post-QAT ternary model
    └── stellonnet_cpp.pt        # Bitmask-packed model (C++ kernel)
```

Download pre-trained weights from [Google Drive](https://drive.google.com/drive/folders/1pBOjyrEDbFB2Ua1mS5jWGeuM9AeUAKVL?usp=sharing) and place them in `models/`.
