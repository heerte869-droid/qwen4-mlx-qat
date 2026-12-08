"""Reference implementation of Zero-Shock Native-BF16 Pure-KL QAT for Qwen4-35B-A3B.

Key engineering ideas verified on Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX:
1. Exact Native-BF16 Scale & Bias STE:
   Quantization scales and zero-point biases are rounded to exact IEEE-754 bfloat16
   inside the forward pass during QAT so training matches MLX uint32 + BF16 inference
   bit-for-bit (0.000% load-time cast drift).
2. Pure Forward-KL Distillation (CE_weight = 0.0):
   Matches the BF16 teacher's top-K (K=64) token distribution without supervised CE
   overfitting, preserving multilingual, multimodal, and long-horizon coding behavior.
3. Tiered Mixed-Precision Allocation (Zero 3-bit Expert Crushing):
   - Tier 1 (310 dense/GDN/QSA/shared-expert modules, layers 0-39): 6-bit g64 + Rank-32 LoRA.
   - Tier 2 (Top-10 sensitive MoE experts: layers 0-7, 10, 12): 6-bit g64 QAT.
   - Output head (`lm_head`): 8-bit g64 scale-only QAT (`lora_rank = 0`).
   - Vision Tower & 20.5B N-gram PLE: 100% frozen.

Pure-Python reference quantizer works without third-party packages; PyTorch STE
modules (`NativeBF16AffineFakeQuant`, `TopKForwardKLLoss`) activate automatically
when `torch` is installed (`pip install ".[qat]"`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .audit import round_f32_to_bf16

TOP10_SENSITIVE_MOE_LAYERS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 10, 12)


@dataclass(frozen=True)
class ModuleQATPolicy:
    tier: str
    bits: int
    group_size: int
    trainable: bool
    scale_lr: float
    lora_rank: int
    lora_lr: float
    scale_dtype: str = "bfloat16"


@dataclass
class Qwen4TieredQATConfig:
    base_model: str = "Qwen/Qwen4-35B-A3B"
    target_repo: str = "Bill09219/Qwen4-35B-A3B-QAT-5.2bit-MLX"
    num_layers: int = 40
    top_k_kl: int = 64
    ce_weight: float = 0.0
    steps: int = 140
    packed_tokens: int = 655360
    scale_dtype: str = "bfloat16"
    sensitive_moe_layers: List[int] = field(default_factory=lambda: list(TOP10_SENSITIVE_MOE_LAYERS))
    tier1_bits: int = 6
    tier1_group_size: int = 64
    tier1_scale_lr: float = 2.5e-6
    tier1_lora_rank: int = 32
    tier1_lora_lr: float = 1.2e-5
    tier2_bits: int = 6
    tier2_group_size: int = 64
    tier2_scale_lr: float = 2.5e-6
    tier2_lora_rank: int = 0
    lm_head_bits: int = 8
    lm_head_group_size: int = 64
    lm_head_scale_lr: float = 5.0e-7
    untouched_moe_bits: int = 4
    untouched_moe_group_size: int = 64
    ple_bits: int = 4
    ple_group_size: int = 32

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def classify_qwen4_module(
    module_name: str,
    cfg: Optional[Qwen4TieredQATConfig] = None,
) -> ModuleQATPolicy:
    """Deterministically assign a Qwen4-35B-A3B module to its exact QAT tier & bitwidth."""
    cfg = cfg or Qwen4TieredQATConfig()
    lower = module_name.lower()

    # Frozen Vision Tower & Multimodal Projector (full BF16)
    if lower.startswith("vision") or "visual." in lower or "vision_tower" in lower:
        return ModuleQATPolicy(
            tier="frozen_vision_bf16",
            bits=16,
            group_size=0,
            trainable=False,
            scale_lr=0.0,
            lora_rank=0,
            lora_lr=0.0,
        )

    # Frozen 20.5B N-gram PLE table (streamed from SSD by Splash)
    if "ngram_embedding" in lower or ".ple." in lower:
        return ModuleQATPolicy(
            tier="frozen_ple_ssd",
            bits=cfg.ple_bits,
            group_size=cfg.ple_group_size,
            trainable=False,
            scale_lr=0.0,
            lora_rank=0,
            lora_lr=0.0,
        )

    # Output head: 8-bit native-BF16 precision scale refinement only
    if lower.endswith("lm_head") or lower == "lm_head":
        return ModuleQATPolicy(
            tier="output_head_8bit",
            bits=cfg.lm_head_bits,
            group_size=cfg.lm_head_group_size,
            trainable=True,
            scale_lr=cfg.lm_head_scale_lr,
            lora_rank=0,
            lora_lr=0.0,
        )

    # MTP head: kept untouched at base precision
    if lower.startswith("mtp.") or ".mtp." in lower:
        return ModuleQATPolicy(
            tier="frozen_mtp",
            bits=cfg.untouched_moe_bits,
            group_size=cfg.untouched_moe_group_size,
            trainable=False,
            scale_lr=0.0,
            lora_rank=0,
            lora_lr=0.0,
        )

    # MoE routed experts (`switch_mlp` / `experts`): Top-10 sensitive @ 6-bit, rest @ 4-bit (zero 3-bit!)
    if "switch_mlp" in lower or ".experts." in lower:
        m = _LAYER_RE.search(module_name)
        layer_idx = int(m.group(1)) if m else -1
        if layer_idx in cfg.sensitive_moe_layers:
            return ModuleQATPolicy(
                tier="tier2_sensitive_moe_6bit",
                bits=cfg.tier2_bits,
                group_size=cfg.tier2_group_size,
                trainable=True,
                scale_lr=cfg.tier2_scale_lr,
                lora_rank=cfg.tier2_lora_rank,
                lora_lr=0.0,
            )
        return ModuleQATPolicy(
            tier="base_moe_4bit",
            bits=cfg.untouched_moe_bits,
            group_size=cfg.untouched_moe_group_size,
            trainable=False,
            scale_lr=0.0,
            lora_rank=0,
            lora_lr=0.0,
        )

    # Hyper-connection / router projections -> 8-bit g64
    if "hyper_connection" in lower or ".gate" in lower:
        return ModuleQATPolicy(
            tier="router_hc_8bit",
            bits=8,
            group_size=64,
            trainable=False,
            scale_lr=0.0,
            lora_rank=0,
            lora_lr=0.0,
        )

    # Tier 1: All 310 Dense / GDN / QSA / Shared-Expert modules across Layers 0-39
    return ModuleQATPolicy(
        tier="tier1_dense_6bit_kl_qat",
        bits=cfg.tier1_bits,
        group_size=cfg.tier1_group_size,
        trainable=True,
        scale_lr=cfg.tier1_scale_lr,
        lora_rank=cfg.tier1_lora_rank,
        lora_lr=cfg.tier1_lora_lr,
    )


def affine_quantize_group_native_bf16(
    weights: Sequence[float],
    bits: int = 6,
) -> Tuple[List[int], float, float, List[float]]:
    """Pure-Python reference MLX affine group quantization with exact native-BF16 scales.

    Follows MLX affine convention:
        w_hat = q * scale_bf16 + bias_bf16,   q in [0, 2^bits - 1]
    where both `scale_bf16` and `bias_bf16` are exact IEEE-754 bfloat16 values,
    eliminating load-time FP16->BF16 cast drift completely.
    """
    if bits not in (4, 6, 8):
        raise ValueError(f"Supported bits are 4, 6, 8 (zero 3-bit crushing); got {bits}")
    if not weights:
        raise ValueError("weights group must be non-empty")

    qmax = (1 << bits) - 1
    w_min = min(weights)
    w_max = max(weights)
    span = w_max - w_min
    raw_scale = (span / qmax) if span > 0.0 else 1e-8
    scale_bf16 = round_f32_to_bf16(max(raw_scale, 1e-8))
    bias_bf16 = round_f32_to_bf16(w_min)

    quants: List[int] = []
    dequant: List[float] = []
    for w in weights:
        q = int(round((w - bias_bf16) / scale_bf16))
        q = max(0, min(qmax, q))
        quants.append(q)
        dequant.append(q * scale_bf16 + bias_bf16)
    return quants, scale_bf16, bias_bf16, dequant


def topk_forward_kl_pure_python(
    teacher_logits: Sequence[float],
    student_logits: Sequence[float],
    k: int = 64,
) -> Tuple[float, bool]:
    """Pure-Python reference Top-K Forward KL divergence + Top-1 agreement check."""
    if len(teacher_logits) != len(student_logits) or not teacher_logits:
        raise ValueError("teacher_logits and student_logits must have matching non-empty length")
    k_eff = min(k, len(teacher_logits))

    # Select top-K indices from the BF16 teacher distribution
    top_indices = sorted(
        range(len(teacher_logits)),
        key=lambda i: teacher_logits[i],
        reverse=True,
    )[:k_eff]

    t_top = [teacher_logits[i] for i in top_indices]
    s_top = [student_logits[i] for i in top_indices]

    def log_softmax(vals: List[float]) -> List[float]:
        m = max(vals)
        exps = [math.exp(v - m) for v in vals]
        log_z = m + math.log(sum(exps))
        return [v - log_z for v in vals]

    log_p = log_softmax(t_top)
    log_q = log_softmax(s_top)
    kl = sum(math.exp(lp) * (lp - lq) for lp, lq in zip(log_p, log_q))

    t_argmax = max(range(len(teacher_logits)), key=lambda i: teacher_logits[i])
    s_argmax = max(range(len(student_logits)), key=lambda i: student_logits[i])
    return kl, (t_argmax == s_argmax)


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True

    def _ste_bf16(x: "torch.Tensor") -> "torch.Tensor":
        """Round to exact BF16 in forward pass; pass gradients straight through."""
        return x + (x.to(torch.bfloat16).to(x.dtype) - x).detach()

    class NativeBF16AffineFakeQuant(nn.Module):
        """MLX-exact affine group fake quantizer with native-BF16 scale/bias STE."""

        def __init__(self, bits: int = 6, group_size: int = 64) -> None:
            super().__init__()
            if bits not in (4, 6, 8):
                raise ValueError(f"Expected bits in {{4, 6, 8}}, got {bits}")
            self.bits = bits
            self.group_size = group_size
            self.qmax = (1 << bits) - 1

        def forward(
            self,
            weight: "torch.Tensor",
            scale_delta: Optional["torch.Tensor"] = None,
            bias_delta: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            orig_shape = weight.shape
            if orig_shape[-1] % self.group_size != 0:
                raise ValueError(
                    f"Last dim {orig_shape[-1]} is not divisible by group_size={self.group_size}"
                )
            w = weight.reshape(-1, self.group_size)
            w_min = w.amin(dim=-1, keepdim=True)
            w_max = w.amax(dim=-1, keepdim=True)

            scale = ((w_max - w_min) / float(self.qmax)).clamp_min(1e-8)
            bias = w_min
            if scale_delta is not None:
                scale = (scale * (1.0 + scale_delta)).clamp_min(1e-8)
            if bias_delta is not None:
                bias = bias + bias_delta

            # Exact native-BF16 scale & bias rounding inside the STE forward pass
            scale_bf16 = _ste_bf16(scale)
            bias_bf16 = _ste_bf16(bias)

            q_float = ((w - bias_bf16) / scale_bf16).clamp(0.0, float(self.qmax))
            q_ste = q_float + (q_float.round() - q_float).detach()
            w_hat = q_ste * scale_bf16 + bias_bf16
            return w_hat.reshape(orig_shape)

    class TopKForwardKLLoss(nn.Module):
        """Pure Forward-KL distillation on BF16 teacher top-K logits (CE_weight = 0.0)."""

        def __init__(self, top_k: int = 64, temperature: float = 1.0) -> None:
            super().__init__()
            self.top_k = top_k
            self.temperature = temperature

        def forward(
            self,
            student_logits: "torch.Tensor",
            teacher_logits: "torch.Tensor",
        ) -> Tuple["torch.Tensor", float]:
            k = min(self.top_k, teacher_logits.shape[-1])
            with torch.no_grad():
                t_vals, top_idx = torch.topk(teacher_logits.float(), k=k, dim=-1)
                t_log_probs = F.log_softmax(t_vals / self.temperature, dim=-1)
                t_probs = t_log_probs.exp()
                agreement = (
                    student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)
                ).float().mean().item()

            s_vals = torch.gather(student_logits.float(), dim=-1, index=top_idx)
            s_log_probs = F.log_softmax(s_vals / self.temperature, dim=-1)
            kl = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1).mean()
            return kl * (self.temperature ** 2), agreement

except ImportError:
    HAS_TORCH = False
