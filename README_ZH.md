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

详细技术参数、QAT 配方参考实现（[`qwen4_mlx_qat/qat_recipe.py`](qwen4_mlx_qat/qat_recipe.py)）与完整评测表请参阅 **[English README](README.md)**。
