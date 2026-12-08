<div align="center">

# Qwen4-MLX-QAT

**Zero-Drift Native-BF16 Pure-KL QAT Recipe, Zero-Download MLX Safetensors Auditor, and Auto-Tuned Apple Silicon (`Splash` + `DFlash2`) Toolkit for `Qwen4-35B-A3B`**

[![HuggingFace Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Bill09219%2FQwen4--35B--A3B--QAT--5.2bit--MLX-ffd21e?style=for-the-badge)](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg?style=for-the-badge)](LICENSE)
[![CI](https://github.com/heerte869-droid/qwen4-mlx-qat/actions/workflows/ci.yml/badge.svg)](https://github.com/heerte869-droid/qwen4-mlx-qat/actions/workflows/ci.yml)
[![Apple Silicon MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2F%20Splash-000000?style=for-the-badge&logo=apple)](https://github.com/incoai/splash)

**[English](README.md)** · **[中文说明](README_ZH.md)** · **[Download 5.2-bit QAT Weights on HuggingFace](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)**

</div>

![Qwen4-35B-A3B Native-BF16 Pure-KL QAT Architecture](assets/architecture_banner.svg)

---

## Why This Exists

Standard 48 GB Mac quantizations of **Qwen4-35B-A3B** (35B MoE + 20.5B N-gram PLE + Vision + MTP) hit two silent accuracy killers:

1. **Aggressive 3-bit MoE Expert Crushing**: Pushing 15–20 routed expert layers to 3-bit causes silent regressions in strict JSON extraction, edge-case coding, and long-horizon SWE tasks.
2. **FP16 → BF16 Quantization Scale Cast Drift**: Storing quantization `scales`/`biases` in `F16` and casting them to `BF16` at load time injects systematic per-group scale rounding noise across sensitive dense attention, GDN, and `lm_head` layers.

Because **[Splash](https://github.com/incoai/splash)** streams the 12.8 GB (`11.94 GiB`) N-gram PLE table directly from NVMe SSD (`~215 MiB` RAM row cache), **`+12 GB` of unified memory is freed** on 48 GB Macs. We reinvest that RAM budget into:

- **Zero 3-bit tensors** (`0` 2-bit / 3-bit modules anywhere in the checkpoint)
- **Zero `F16` tensors** (`1,752` native `BF16` scales/biases, `0` `F16` tensors → **`0.000%`** load-time cast drift)
- **6-bit native-BF16 Pure Forward-KL QAT** on all **310 dense/GDN/QSA/shared-expert modules** (`Layers 0–39`) + **Top-10 sensitive MoE layers** (`0–7, 10, 12`)
- **8-bit native-BF16 scale-refined `lm_head`** + **100% untouched BF16 Vision Tower**

> If this toolkit or checkpoint saves you RAM on Apple Silicon or passes your coding evals, please consider **⭐ Starring this repo** and dropping a **❤️ Like on [HuggingFace](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)** so more Mac MLX developers can find it.

---

## Live Audit Comparison: Top 8 `Qwen4-35B-A3B` MLX Repos on HuggingFace

Audited directly from live Safetensors headers via `qwen4-mlx-audit --repo <repo>` (zero weight downloads):

| HuggingFace MLX Repo | Total Disk | Splash Resident RAM* | 6-bit + 8-bit Protected Params | 3-bit Modules | MTP Head | Training |
|---|---:|---:|---:|---:|:---:|:---:|
| **[`Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX`](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)** | **`34.47 GiB`** | **`~22.73 GiB`** | **`10.88B`** (`9.46B` 6b + `1.42B` 8b) | **`0`** | Yes (`0.48 GiB`) | **Pure-KL QAT** |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` | `33.01 GiB` | `~22.47 GiB` | **`0.00B`** (all `35.53B` flat 4-bit) | `0` | Yes (`0.51 GiB`) | PTQ only |
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `32.80 GiB` | `~21.06 GiB` | `2.71B` (`0.51B` 6b + `2.20B` 8b) | `0` | Yes (`0.48 GiB`) | PTQ only |
| `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` | `45.37 GiB` | `~28.87 GiB` | `35.73B` | `0` | Yes (`0.66 GiB`) | PTQ only |
| `mlx-community/Qwen4-35B-A3B-4bit` | `29.95 GiB` | `~19.42 GiB` | `0.00B` | `0` | **Dropped (`0`)** | PTQ only |
| `mlx-community/Qwen4-35B-A3B-6bit` | `42.87 GiB` | `~27.56 GiB` | `34.99B` | `0` | **Dropped (`0`)** | PTQ only |
| `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | `28.74 GiB` | `~17.01 GiB` | `2.15B` | **`120`** | Yes (`0.45 GiB`) | PTQ only |
| `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` | `57.79 GiB` | `~36.52 GiB` | `35.86B` | `0` | Yes (`0.85 GiB`) | PTQ only |

<sub>*Splash resident RAM = Backbone + BF16 Vision (`0.88 GiB`) + MTP + `~0.21 GiB` PLE SSD row cache. All 8 repos above use native BF16 scales (`0` F16 tensors).</sub>

**Key takeaways from the live audit**:
- **Only `+0.26 GiB` (+266 MB) more RAM than `unsloth/MLX-4bit` (`22.73` vs `22.47 GiB`)** buys **`+10.88B` parameters upgraded to 6-bit/8-bit Dual-Blackwell Pure-KL QAT** instead of flat 4-bit PTQ.
- **Only `+1.67 GiB` more RAM than `mlx-community/oQ4e-mtp`** buys **4× more high-precision (6/8-bit) parameters** (`10.88B` vs `2.71B`) + Pure-KL QAT (`108/108` DeepSWE PASS vs `92/108` FAIL).
- **`6.14 GiB` lighter in RAM than `mlx-community/oQ6e-mtp`** (`22.73` vs `28.87 GiB`), keeping plenty of headroom for lossless 569K BF16 KV cache on 48 GB Macs while preserving MTP (`0.48 GiB`) and BF16 Vision (`0.88 GiB`).
- **Runtime compatibility**: Standard MLX affine Safetensors format — runs on **[Splash](https://github.com/incoai/splash)** (recommended on 48 GB Macs for 12 GB PLE SSD offloading + DFlash2), **`oMLX`**, **`mlx-lm`**, and any **LM Studio / MLX** runtime supporting `qwen4_moe` (64 GB+ Macs can also load the full 34.47 GiB directly in RAM without PLE offloading).

---

## 1. Verify Any MLX Checkpoint in 2 Seconds (Zero-Download Auditor)

You do **not** have to trust any model card — or download 37 GB of weights first.  
`qwen4-mlx-audit` reads **only the Safetensors JSON headers via HTTP Range requests** (~200 KB total) on **any** HuggingFace MLX repo (or local directory) to audit:

- Exact `F16` vs `BF16` quantization scale/bias counts (catches FP16→BF16 cast drift)
- Exact per-bitwidth parameter & storage breakdown (catches hidden 3-bit expert crushing)
- Exact Splash PLE SSD-streaming resident RAM footprint

```bash
git clone https://github.com/heerte869-droid/qwen4-mlx-qat.git
cd qwen4-mlx-qat

# Audit our published checkpoint remotely in ~2 seconds (0 GB downloaded, zero external deps!)
python3 -m qwen4_mlx_qat.audit --repo Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX --drift-sim

# Or audit ANY other HuggingFace MLX repo or local folder to compare:
python3 -m qwen4_mlx_qat.audit --repo <org>/<any-mlx-model>
python3 -m qwen4_mlx_qat.audit --local-dir ./Qwen4-35B-A3B-QAT-5.2bit-MLX
```

<details>
<summary><strong>Click to view real verified output from <code>qwen4-mlx-audit</code></strong></summary>

```markdown
## MLX Safetensors Audit: `hf://Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX@main`

- **Shards / Tensors**: `10` shards, `3,260` tensors
- **Total Logical Params**: `56.823B`
- **Total Disk Storage**: **`34.466 GiB`** (`37.01 GB`, `5.210` effective bpw)
- **Estimated Splash Resident RAM**: **`~22.73 GiB`** (Backbone `21.22` + Vision `0.83` + MTP `0.48` + PLE cache `0.21` GiB; PLE SSD `11.94` GiB)
- **Native-BF16 Scale Check**: **PASS (0 F16 scales/biases)** (BF16 scales/biases: `1,752`, Total F16 tensors: `0`)
- **Zero 3-bit Crushing Check**: **PASS (0 2-bit/3-bit modules)**

| Format Bucket | Logical Params | Share | Storage | Effective bpw | Tensors |
|---|---:|---:|---:|---:|---:|
| Affine 4-bit g64 | `24.964B` | `43.93%` | `13.078 GiB` | `4.50` | `279` |
| N-gram Affine 4-bit g32 | `20.480B` | `36.04%` | `11.921 GiB` | `5.00` | `384` |
| Affine 6-bit g64 | `9.462B` | `16.65%` | `7.160 GiB` | `6.50` | `1020` |
| Affine 8-bit g64 | `1.422B` | `2.50%` | `1.407 GiB` | `8.50` | `930` |
| BF16 (Unquantized) | `0.470B` | `0.83%` | `0.875 GiB` | `16.00` | `629` |
| N-gram Affine 8-bit g64 | `0.021B` | `0.04%` | `0.021 GiB` | `8.50` | `6` |
| Affine 8-bit g128 | `0.003B` | `0.01%` | `0.003 GiB` | `8.25` | `9` |
```

</details>

---

## 2. Benchmarks on Apple M5 Pro (48 GB Unified Memory)

Measured locally on **Apple M5 Pro 48 GB** (`Splash v1.7.7`, `--kv-format bf16`, `--cached-states exact`, `--max-context 1M`, paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)):

![M5 Pro 48GB DeepSWE and Long-Context Benchmarks](assets/benchmarks_m5pro.svg)

### Official DeepSWE v1.1 (`httpx-streaming-json-iteration`, Isolated Docker)

| Checkpoint & Runtime | Hidden F2P | Regression P2P | Official Reward | Agent Steps / KV Hit | Wall Time |
|---|---:|---:|:---:|---:|---:|
| Community PTQ (`oQ4e-mtp`, `oMLX`) | `92 / 108` (`85.2%`) | `1,404 / 1,404` | `0` (FAIL) | `84` steps | `37m 37s` |
| Earlier QAT v1 (3-bit compressed, `oMLX`) | `105 / 108` (`97.2%`) | `1,404 / 1,404` | `0` (FAIL) | `81` steps / `98.3%` | `23m 44s` |
| **`Qwen4-35B-A3B-QAT-5.2bit-MLX` (`Splash` + `DFlash2`)** | **`108 / 108` (`100%`)** | **`1,404 / 1,404` (`100%`)** | **`1.0` (PASS)** | **`71` steps / `99.08%`** | **`14m 40s` (`-38.2%`)** |

### Deterministic 30-Task Suite & 32K–512K Multi-Hop Repo Suite

| Benchmark Suite | Score | Warm TTFT | Decode Throughput | Notes |
|---|---:|---:|---:|---|
| **30 Hard Deterministic Tasks** (Math, Algo, Logic, Multilingual) | **`30 / 30` (`100%`)** | — | **`154.3 tok/s`** avg (`216.1` peak) | `100.8s` total (`2.72×` faster vs `oMLX` `274.0s`) |
| **32K–512K Multi-Hop Repo Assertions** (Thinking OFF) | **`71 / 71` (`100%`)** | `0.14–0.28s` | **`247.4 tok/s`** peak @ 128K | Lossless BF16 KV in RAM up to `569K` → `1M` via SSD spill |
| **Multimodal Vision** (`1024×768` PNG) | Bit-exact BF16 | `~1.05s` E2E | — | Untouched BF16 Vision Encoder (`0.893 GB`) |

### Real-World Speed Breakdown: Writing Code vs. Divergent `<think>` (`DFlash2`)

From live millisecond-timestamped agent sessions on **Apple M5 Pro 48 GB** (`Splash v1.7.7`, `--kv-format bf16`, `--cached-states exact`, `DFlash2`):

| Session Stage | Context | Pure Decode | E2E (incl. TTFT) | Workload |
|---|---:|---:|---:|---|
| Three.js code block (`step 15`) | `47.6K` | **`255.4 tok/s`** | `193.3 tok/s` | Structured code generation (brief think) |
| Three.js code block (`step 16`) | `54.6K` | **`195.0 tok/s`** | `190.7 tok/s` | Structured code generation |
| 38 KB single-file HTML (`step 3`) | `15.9K` | **`137.5 tok/s`** | `137.4 tok/s` | Single-shot `16,697`-token Three.js scene |
| Pelican SVG+JS (`step 1`) | `9.2K` | **`144.7 tok/s`** | `140.0 tok/s` | `9,084`-token IK animation (`136.0 tok/s` turn avg) |
| Open-ended design `<think>` (`step 1`) | `11.5K` (cold) | `86.9 tok/s` | `76.0 tok/s` | High-entropy creative planning + `7.02s` cold prefill |
| Multimodal visual review (`steps 30–43`) | `75K–92K` | `85.3–87.0 tok/s` | `79.1–80.8 tok/s` | Screenshot vision encoding (`+1.45s`) + open critique |
| **Full 62-step multimodal agent run** | **`11.5K → 116K`** | **`108.0 tok/s`** | **`101.0 tok/s`** | `74,797` output tokens + `15+` browser screenshots |

> **Why speeds vary by 2× between code and `<think>`**: Speculative decoding (`DFlash2`) accepts `4–6` tokens/step on structured HTML/JS/JSON (`138–255 tok/s`), whereas high-entropy creative `<think>` naturally drops to `~85–110 tok/s` on M5 Pro (and `~75–95 tok/s` on M4 Pro `273 GB/s`). This is normal speculative-acceptance physics, not throttling.

---

## 3. One-Command Auto-Tuned Apple Silicon Launcher

`qwen4-mlx-launch` inspects your Mac's unified memory via `sysctl -n hw.memsize` and selects the verified `Splash + DFlash2` context & KV profile automatically:

| Unified Memory | Auto-Selected Profile | Max Context | KV Cache | Notes |
|---|---|---:|---|---|
| **32 GB Mac** | Balanced Headroom | `256K` | `q8` | Keeps safe macOS headroom alongside `~22.5 GiB` resident weights |
| **48 GB Mac** | **Verified Gold Standard** | **`1M`** | **`bf16` (lossless)** | `569K` pure-RAM BF16 KV → `1M` seamless NVMe SSD spill |
| **64–128 GB+ Mac** | Full-RAM 1M BF16 | `1M` | `bf16` (lossless) | Zero memory pressure |

```bash
# Preview the exact install + serve commands tuned for your Mac:
./scripts/run_splash_mac.sh

# Or preview another Mac tier:
./scripts/run_splash_mac.sh --ram-gb 32

# Execute `splash serve` directly once weights are downloaded:
./scripts/run_splash_mac.sh --execute
```

Verify your live local server's TTFT, decode speed, and deterministic JSON/code/math checks with zero extra packages:

```bash
python3 -m qwen4_mlx_qat.bench --base-url http://127.0.0.1:18800/v1
```

### Verified 48 GB Mac Golden Settings (`Splash` GUI/CLI + `DSH` Coding Agents)

If you use the **Splash Desktop GUI** or connect a coding agent like **DSH (`DeepSeek Harness`)**, use these verified production settings (full JSON preset in [`configs/dsh_splash_presets.json`](configs/dsh_splash_presets.json)):

- **Splash Memory & State Settings (Important for 48 GB Macs!)**:
  - **KV cache**: **`bf16` (16-bit lossless)** — avoid leaving it on `8-bit` on 48 GB Macs (`569,344` tokens fit in RAM before spilling seamlessly to 1M on SSD; fixed runtime `25.03 GiB`, dynamic KV/state budget `11.41 GiB`, hard ceiling `36.44 GiB`).
  - **Cached state**: **`exact` (`fp32`)** — Qwen4 uses Gated DeltaNet (GDN) linear-attention recurrent states in `30/40` layers; leaving `Cached state` on `8-bit` increases long-generation syntax drift.
  - **Concurrency**: **`1`** at `1M` context (or lower `--max-context 512K` to unlock `2` concurrent lanes).
  - **Draft model**: Explicitly attach **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`387 MiB`), `--idle-release off`, `--persistent-cache`, `--max-cache-disk 32G`.
  - **Sampling & Thinking**: `temperature=0.6`, `top_p=0.95`, `top_k=20`, `--thinking-token-budget 4096`, **`presence_penalty=0.0`** (avoid global high `presence_penalty` or unbounded `High` thinking + `temp=1.0` when generating 1,000-line single-file HTML/Three.js in raw chat).

<details>
<summary><strong>Click to copy DSH (<code>cordis.patch.yml</code>) 128K / 256K presets (inherits Splash sampling defaults)</strong></summary>

```yaml
local-splash:
  displayName: Local Apple Silicon (Splash Qwen4)
  api: openai-completions
  baseURL: http://127.0.0.1:18800/v1
  compat:
    thinkingFormat: qwen-chat-template
    maxTokensField: max_tokens
  defaultContextWindow: 262144
  defaultMaxTokens: 32768
  retryPolicy:
    mode: normal
    maxRetries: 3
  models:
    - id: Qwen4-35B-A3B-LabQAT-128K
      name: Qwen4-35B-A3B LabQAT · 128K Fast
      input: [text, image]
      contextWindow: 131072
      maxTokens: 32768
    - id: Qwen4-35B-A3B-LabQAT-256K
      name: Qwen4-35B-A3B LabQAT · 256K Default
      input: [text, image]
      contextWindow: 262144
      maxTokens: 32768
```

</details>

---

## 4. Reference Pure-KL Native-BF16 QAT Recipe (`qwen4_mlx_qat/qat_recipe.py`)

This repository includes both the exact machine-readable mixed-precision recipe ([`configs/qwen4_35b_a3b_5p2bit_native_bf16.json`](configs/qwen4_35b_a3b_5p2bit_native_bf16.json)) and clean reference implementations in [`qwen4_mlx_qat/qat_recipe.py`](qwen4_mlx_qat/qat_recipe.py):

- **`NativeBF16AffineFakeQuant`**: Group-wise MLX affine STE quantizer (`g64`, `bits ∈ {4, 6, 8}`) that rounds `scale` and `bias` to exact IEEE-754 `bfloat16` inside the forward pass (`0.000%` train-to-MLX cast drift).
- **`TopKForwardKLLoss`**: Pure distribution-preserving Forward KL (`top_k = 64`, `CE_weight = 0.0`) against the full-precision BF16 teacher — reducing validation Top-64 KL from `0.10535 → 0.08647` (`-17.92%`, and `-28.3%` lower than 3-bit-compressed QAT v1) while raising BF16 Teacher Top-1 token agreement to **`93.97%`** in just 140 zero-shock steps (`655,360` packed tokens on 2× RTX PRO 6000 Blackwell).
- **`classify_qwen4_module()`**: Deterministic policy router mapping every `Qwen4-35B-A3B` module to its exact QAT tier, bit-width, group size, LoRA rank, and learning rate.

```python
from qwen4_mlx_qat.qat_recipe import Qwen4TieredQATConfig, classify_qwen4_module

cfg = Qwen4TieredQATConfig()
print(classify_qwen4_module("language_model.model.layers.10.mlp.switch_mlp.gate_proj", cfg))
# ModuleQATPolicy(tier='tier2_sensitive_moe_6bit', bits=6, group_size=64, trainable=True, ...)
```

---

## Installation & Testing

Zero third-party dependencies are required for `qwen4-mlx-audit`, `qwen4-mlx-launch`, and `qwen4-mlx-bench` (Python `>= 3.9` standard library only). Optional PyTorch STE modules activate when installed with `.[qat]`.

```bash
pip install -e .
# Optional: enable PyTorch NativeBF16AffineFakeQuant & TopKForwardKLLoss
pip install -e ".[qat]"

# Run full unit test suite
python3 -m unittest discover -s tests -v
```

---

## Repository Structure

```text
qwen4-mlx-qat/
├── assets/
│   ├── architecture_banner.svg         # Tiered mixed-precision & PLE streaming overview
│   └── benchmarks_m5pro.svg            # DeepSWE v1.1 & 32K-512K M5 Pro 48GB benchmarks
├── configs/
│   ├── dsh_splash_presets.json         # Verified 48GB Splash v1.7.7 + DSH 128K/256K presets
│   └── qwen4_35b_a3b_5p2bit_native_bf16.json
├── qwen4_mlx_qat/
│   ├── audit.py                        # Zero-download remote & local MLX safetensors auditor
│   ├── qat_recipe.py                   # Native-BF16 STE quantizer, Top-K Forward KL & tier policy
│   ├── launch.py                       # Auto-tuned Apple Silicon Splash + DFlash2 launcher
│   └── bench.py                        # Zero-dependency TTFT / tok/s / deterministic smoke suite
├── scripts/
│   └── run_splash_mac.sh               # Convenience shell launcher
└── tests/
    └── test_toolkit.py                 # Unit tests for drift math, auditor, QAT recipe & launcher
```

---

## Acknowledgements & License

- **Base Model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Serving Runtime**: [`incoai/splash`](https://github.com/incoai/splash) (NVMe PLE streaming + lossless BF16 KV + DFlash2 speculative decoding)
- **Speculative Draft**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **License**: Released under **[Apache License 2.0](LICENSE)**.
