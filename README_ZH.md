<div align="center">

# Qwen4-MLX-QAT（中文说明）

**面向 Apple Silicon (`Splash` / `MLX`) 的 `Qwen4-35B-A3B` 原生 BF16 纯 KL-QAT 配方、零下载 Safetensors 精度审计器与一键自适应启动套件**

[![HuggingFace Weights](https://img.shields.io/badge/%F0%9F%A4%97%20开源权重-Bill09219%2FQwen4--35B--A3B--QAT--5.2bit--MLX-ffd21e?style=for-the-badge)](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg?style=for-the-badge)](LICENSE)

**[English README](README.md)** · **[前往 HuggingFace 下载 5.2-bit 权重](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)**

</div>

![架构总览](assets/architecture_banner.svg)

---

## 核心亮点

常规 48 GB Mac 上的 `Qwen4-35B-A3B` 量化版通常存在两大隐形掉点来源：
1. **3-bit 暴力压专家**：把 15–20 层 MoE 专家压到 3-bit，导致复杂多跳 JSON、严格边界条件代码和长链路 SWE 任务容易翻车。
2. **FP16 → BF16 缩放因子漂移**：量化 `scales`/`biases` 以 `F16` 存储、推理加载时强转 `BF16`，在密集注意力/GDN 与 `lm_head` 上引入额外误差。

借助 **[Splash](https://github.com/incoai/splash)** 的 20.5B N-gram PLE 词表 NVMe SSD 流式卸载（常驻内存仅约 `215 MiB`），我们在 48 GB Mac 上省下 `+12 GB` 统一内存，全部反哺精度：

- **零 3-bit 张量** · **零 F16 张量**（`1,752` 个缩放/偏置张量 100% 原生 `BF16`，加载漂移 `0.000%`）
- **310 个密集/GDN/QSA/共享专家模块 + Top-10 敏感 MoE 层（`0–7, 10, 12`）**：全 `6-bit g64` 原生 BF16 纯 Forward-KL QAT（`CE=0`，Teacher Top-1 吻合率 **`93.97%`**）
- **Apple M5 Pro 48 GB 实测**（`Splash v1.7.7` + `BF16 KV` + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)）：
  - **DeepSWE v1.1 (`httpx`)**：**`108/108` F2P（100% PASS）+ `1,404/1,404` P2P**，仅 **`14m 40s`**（社区 PTQ 仅 `92/108 FAIL` 耗时 `37m 37s`）
  - **32K–512K 71 项多跳代码断言**：**`71/71`（100%）**，128K 峰值 **`247.4 tok/s`**，纯内存支持 `569K` 无损 BF16 KV 并可 SSD 溢出至 **1M 上下文**

> 如果这套工具或权重帮你省下了内存或跑通了本地代码助手，欢迎给本仓库点个 **⭐ Star**，也欢迎顺手去 **[HuggingFace 权重页](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)** 点个 **❤️ Like** 支持开源社区！

---

## 全网 8 大主流 `Qwen4-35B-A3B` MLX 量化实扫对比（零下载 HTTP Range 体检）

以下全部数据均可直接通过 `python3 -m qwen4_mlx_qat.audit --repo <repo>` 在 2 秒内复现验证：

| HuggingFace MLX 仓库 | 磁盘总计 | Splash 常驻内存* | 6-bit + 8-bit 保护参数量 | 3-bit 模块 | MTP 头 | 量化方式 |
|---|---:|---:|---:|---:|:---:|:---:|
| **[`Bill09219/QAT-5.2bit-MLX`](https://huggingface.co/Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX)（本仓库）** | **`34.47 GiB`** | **`~22.73 GiB`** | **`10.88B`**（`9.46B` 6b + `1.42B` 8b） | **`0`** | 保留 (`0.48 GiB`) | **Pure-KL QAT** |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` | `33.01 GiB` | `~22.47 GiB` | **`0.00B`**（35.53B 全压平 4-bit） | `0` | 保留 (`0.51 GiB`) | 纯 PTQ |
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `32.80 GiB` | `~21.06 GiB` | `2.71B`（`0.51B` 6b + `2.20B` 8b） | `0` | 保留 (`0.48 GiB`) | 纯 PTQ |
| `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` | `45.37 GiB` | `~28.87 GiB` | `35.73B` | `0` | 保留 (`0.66 GiB`) | 纯 PTQ |
| `mlx-community/Qwen4-35B-A3B-4bit` | `29.95 GiB` | `~19.42 GiB` | `0.00B` | `0` | **已裁切 (`0`)** | 纯 PTQ |
| `mlx-community/Qwen4-35B-A3B-6bit` | `42.87 GiB` | `~27.56 GiB` | `34.99B` | `0` | **已裁切 (`0`)** | 纯 PTQ |
| `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | `28.74 GiB` | `~17.01 GiB` | `2.15B` | **`120`** | 保留 (`0.45 GiB`) | 纯 PTQ |
| `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` | `57.79 GiB` | `~36.52 GiB` | `35.86B` | `0` | 保留 (`0.85 GiB`) | 纯 PTQ |

- **比 `unsloth/MLX-4bit` 仅多占 `266 MB` 常驻内存（`22.73` vs `22.47 GiB`）**，即可多换取 **`10.88B` 个 6-bit/8-bit 原生 BF16 KL-QAT 高精度参数**；
- **比 `mlx-community/oQ4e-mtp` 仅多 `1.67 GiB` 内存**，高精度参数翻 **4 倍**（`10.88B` vs `2.71B`），DeepSWE 从 `92/108 FAIL` 跃升至 **`108/108 PASS`**；
- **比 `mlx-community/oQ6e-mtp` 省下 `6.14 GiB` 内存**，且完整保留 MTP 与原版 BF16 视觉编码器；
- **运行时兼容**：标准 MLX affine Safetensors 格式，支持 **Splash**（48 GB Mac 推荐，PLE 盘换内存省 12 GB）、**`oMLX`**、**`mlx-lm`** 及支持 `qwen4_moe` 的 **LM Studio MLX 后端**（64 GB+ Mac 亦可直接全量驻留内存运行）。

---

## 快速上手

### 1. 无需下载 37 GB 权重，2 秒远程审计任意 MLX 模型精度
仅通过 HTTP Range 读取 Safetensors 文件头（约 200 KB），零第三方依赖，可验证任意 HF MLX 仓库是否存在 `F16` 缩放漂移或 `3-bit` 专家碾压：

```bash
git clone https://github.com/heerte869-droid/qwen4-mlx-qat.git
cd qwen4-mlx-qat

python3 -m qwen4_mlx_qat.audit --repo Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX --drift-sim
```

### 2. 自动识别你的 Mac 内存并生成/执行最优 Splash 启动命令

```bash
# 查看适合当前 Mac 内存的下载与启动命令（支持 32G / 48G / 64G+）
./scripts/run_splash_mac.sh

# 下载完权重后一键启动
./scripts/run_splash_mac.sh --execute
```

### 3. 本地实测 TTFT 与生成速度

```bash
python3 -m qwen4_mlx_qat.bench --base-url http://127.0.0.1:18800/v1
```

---

## 48 GB Mac 实机黄金参数（Splash v1.7.7 + DSH）与真实速度口径

> 完整 JSON 预设见 [`configs/dsh_splash_presets.json`](configs/dsh_splash_presets.json)，以下参数已在 Apple M5 Pro 48 GB 上跑通 128K/256K 单文件 38KB Three.js「海边便利店微缩场景」与纯 SVG+JS「鹈鹕骑自行车」。

### 1. Splash 桌面端 / CLI 关键防坑设置（48 GB 推荐）
- **KV 精度 (`--kv-format`)**：务必设为 **`bf16`（16-bit 无损）**，不要留在 GUI 默认 `8-bit`（48 GB 纯内存可驻留 `569,344` token，超出自动无缝溢写 NVMe SSD 至 1M；固定运行时 `25.03 GiB`，硬上限 `36.44 GiB`）。
- **递归状态 (`--cached-states`)**：务必设为 **`exact`（`fp32` 精确保存）**——Qwen4 有 30/40 层为 GDN 线性递归注意力，超长前端生成压 8-bit 容易累积语法漂移。
- **并发与草稿**：1M 窗口下建议并发 **`1`**（如需 **2 并发**，将 `--max-context` 降至 `512K` 即可自动解锁）；明确挂载 **`RadixArk/Qwen4-35B-A3B-Dflash2`**（`387 MiB`），建议加 `--idle-release off --persistent-cache --max-cache-disk 32G`。
- **采样与思考预算**：`temperature=0.6`、`top_p=0.95`、`top_k=20`、`--thinking-token-budget 4096`、**`presence_penalty=0.0`**（不要全局加高重复惩罚，否则会拉低 `DFlash2` 接受率；写近千行单文件前端时避免在纯聊天窗口开 `High` 无上限思考 + `temp=1.0` 盲写，推荐接入 **DSH** 这类带 `node --check` 语法校验的 Agent 工具）。

### 2. 真实毫秒级会话速度拆解（为什么写代码 255 tok/s、重思考 85 tok/s？）
- **写 Three.js 代码块（`47.6K–54.6K`）**：纯解码 **`195–255.4 tok/s`**（结构化代码每步可验过 4–6 token）；
- **单轮写 `16,697` token HTML / `9,084` token SVG**：**`137.5–144.7 tok/s`**（鹈鹕全轮均速 `136.0 tok/s`）；
- **开放式发散构思 `<think>` 或贴图视觉评审（`75K–92K`）**：天然回落至 **`85–110 tok/s`**（M4 Pro `273 GB/s` 在 `High` 思考下约 `75–95 tok/s` 属正常物理规律，并非降速）；
- **62 步超长多模态会话（`11.5K → 116K`，`74,797` token + `15+` 次识图）**：端到端均速稳在 **`101–118 tok/s`**。

---

详细技术参数、QAT 配方参考实现（[`qwen4_mlx_qat/qat_recipe.py`](qwen4_mlx_qat/qat_recipe.py)）与完整评测表请参阅 **[English README](README.md)**。
