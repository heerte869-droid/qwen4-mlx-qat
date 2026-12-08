"""Zero-download remote & local MLX Safetensors auditor.

Verifies three critical properties of any Apple Silicon MLX quantized checkpoint:
1. FP16 -> BF16 scale/bias cast drift (counts F16 vs BF16 scales/biases).
2. Aggressive 2-bit / 3-bit MoE expert crushing (counts exact per-bitwidth shares).
3. Splash NVMe SSD PLE streaming footprint (resident RAM vs total disk GiB).

Works remotely against HuggingFace repositories via HTTP Range requests (reading
only Safetensors JSON headers, ~100-300 KB total) without downloading gigabytes
of weights, or locally against any directory containing `.safetensors` files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

from . import DEFAULT_HF_REPO

DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

GIB = 1024 ** 3


def round_f32_to_bf16(value: float) -> float:
    """Round a Python float to exact IEEE-754 bfloat16 (round-to-nearest-even)."""
    if math.isnan(value) or math.isinf(value) or value == 0.0:
        return value
    bits = struct.unpack(">I", struct.pack(">f", value))[0]
    lsb = (bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    bf16_bits = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", bf16_bits))[0]


def round_f32_to_fp16(value: float) -> float:
    """Round a Python float to exact IEEE-754 float16."""
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        return math.copysign(65504.0, value)


def simulate_fp16_to_bf16_scale_drift(num_samples: int = 4096) -> Dict[str, float]:
    """Quantify relative RMSE injected when FP16 quantization scales are cast to BF16.

    BF16 has 7 mantissa bits vs FP16's 10 mantissa bits. Casting FP16 scales to BF16
    at load time introduces deterministic relative quantization scale rounding error
    on every group of 64 weights.
    """
    sq_err = 0.0
    sq_ref = 0.0
    max_rel = 0.0
    for i in range(1, num_samples + 1):
        # Log-spaced realistic weight group scale range [1e-4, 1e-1]
        t = i / float(num_samples)
        raw = 10.0 ** (-4.0 + 3.0 * t)
        s_f16 = round_f32_to_fp16(raw)
        s_bf16 = round_f32_to_bf16(s_f16)
        err = s_bf16 - s_f16
        sq_err += err * err
        sq_ref += s_f16 * s_f16
        if s_f16 != 0.0:
            rel = abs(err) / abs(s_f16)
            if rel > max_rel:
                max_rel = rel
    rel_rmse = math.sqrt(sq_err / sq_ref) if sq_ref > 0 else 0.0
    return {
        "samples": float(num_samples),
        "fp16_to_bf16_scale_rel_rmse_pct": round(rel_rmse * 100.0, 4),
        "fp16_to_bf16_scale_max_rel_err_pct": round(max_rel * 100.0, 4),
        "native_bf16_cast_drift_pct": 0.0,
    }


def _http_get(
    url: str,
    byte_range: Optional[Tuple[int, int]] = None,
    token: Optional[str] = None,
    timeout: float = 30.0,
) -> bytes:
    headers = {"User-Agent": "qwen4-mlx-qat-audit/0.1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def read_remote_safetensors_header(
    repo_id: str,
    filename: str,
    revision: str = "main",
    token: Optional[str] = None,
    endpoint: str = "https://huggingface.co",
) -> Dict[str, Any]:
    """Read only the JSON header of a remote HuggingFace `.safetensors` file."""
    encoded_path = urllib.parse.quote(filename, safe="/")
    url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/{revision}/{encoded_path}"
    prefix = _http_get(url, byte_range=(0, 7), token=token)
    if len(prefix) != 8:
        raise RuntimeError(f"Expected 8 header-length bytes for {filename}, got {len(prefix)}")
    header_len = struct.unpack("<Q", prefix)[0]
    if header_len <= 0 or header_len > 128 * 1024 * 1024:
        raise RuntimeError(f"Unexpected safetensors header length {header_len} for {filename}")
    raw_header = _http_get(url, byte_range=(8, 8 + header_len - 1), token=token)
    return json.loads(raw_header.decode("utf-8"))


def read_local_safetensors_header(path: Path) -> Dict[str, Any]:
    """Read only the JSON header of a local `.safetensors` file."""
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise RuntimeError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", prefix)[0]
        raw_header = fh.read(header_len)
    return json.loads(raw_header.decode("utf-8"))


@dataclass
class BucketStats:
    label: str
    logical_params: int = 0
    storage_bytes: int = 0
    tensor_count: int = 0

    @property
    def storage_gib(self) -> float:
        return self.storage_bytes / GIB

    @property
    def effective_bpw(self) -> float:
        if self.logical_params <= 0:
            return 0.0
        return (self.storage_bytes * 8.0) / self.logical_params


@dataclass
class AuditReport:
    source: str
    shard_count: int
    total_tensors: int
    total_logical_params: int
    total_storage_bytes: int
    ple_storage_bytes: int
    vision_storage_bytes: int
    mtp_storage_bytes: int
    backbone_storage_bytes: int
    f16_tensor_count: int
    f16_scale_bias_count: int
    bf16_scale_bias_count: int
    three_bit_module_count: int
    two_bit_module_count: int
    buckets: List[Dict[str, Any]] = field(default_factory=list)
    f16_scale_examples: List[str] = field(default_factory=list)
    low_bit_examples: List[str] = field(default_factory=list)

    @property
    def total_storage_gib(self) -> float:
        return self.total_storage_bytes / GIB

    @property
    def total_effective_bpw(self) -> float:
        if self.total_logical_params <= 0:
            return 0.0
        return (self.total_storage_bytes * 8.0) / self.total_logical_params

    @property
    def splash_resident_ram_gib(self) -> float:
        # Splash streams N-gram PLE from NVMe SSD (~0.21 GiB row cache)
        ple_cache_gib = 0.21 if self.ple_storage_bytes > 0 else 0.0
        non_ple_gib = (self.total_storage_bytes - self.ple_storage_bytes) / GIB
        return non_ple_gib + ple_cache_gib

    @property
    def passes_zero_f16_drift(self) -> bool:
        return self.f16_scale_bias_count == 0

    @property
    def passes_zero_3bit_crushing(self) -> bool:
        return self.three_bit_module_count == 0 and self.two_bit_module_count == 0


def _prod(shape: Iterable[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def _resolve_quant_spec(
    module_name: str,
    quant_cfg: Dict[str, Any],
) -> Tuple[int, int, str]:
    default_bits = int(quant_cfg.get("bits", 4))
    default_gs = int(quant_cfg.get("group_size", 64))
    default_mode = str(quant_cfg.get("mode", "affine"))
    override = quant_cfg.get(module_name)
    if isinstance(override, dict):
        return (
            int(override.get("bits", default_bits)),
            int(override.get("group_size", default_gs)),
            str(override.get("mode", default_mode)),
        )
    return default_bits, default_gs, default_mode


def _is_ple_tensor(name: str) -> bool:
    lower = name.lower()
    return "ngram_embedding" in lower or ".ple." in lower


def _is_vision_tensor(name: str) -> bool:
    lower = name.lower()
    return lower.startswith("vision") or "visual." in lower or "vision_tower" in lower


def _is_mtp_tensor(name: str) -> bool:
    return name.startswith("mtp.") or ".mtp." in name


def analyze_headers(
    source: str,
    headers_by_shard: Dict[str, Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
) -> AuditReport:
    """Compute exact bitwidth, F16 drift, and RAM stats from safetensors headers."""
    config = config or {}
    quant_cfg = config.get("quantization") or config.get("quantization_config") or {}

    all_tensors: Dict[str, Dict[str, Any]] = {}
    for shard_header in headers_by_shard.values():
        for name, meta in shard_header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            all_tensors[name] = meta

    # Identify quantized modules by presence of matching `.scales` tensor
    quantized_bases = set()
    for name in all_tensors:
        if name.endswith(".scales"):
            quantized_bases.add(name[: -len(".scales")])

    buckets: Dict[str, BucketStats] = {}

    def get_bucket(label: str) -> BucketStats:
        if label not in buckets:
            buckets[label] = BucketStats(label=label)
        return buckets[label]

    total_logical_params = 0
    total_storage_bytes = 0
    ple_storage_bytes = 0
    vision_storage_bytes = 0
    mtp_storage_bytes = 0

    f16_tensor_count = 0
    f16_scale_bias_count = 0
    bf16_scale_bias_count = 0
    f16_scale_examples: List[str] = []

    three_bit_modules: List[str] = []
    two_bit_modules: List[str] = []

    for name, meta in all_tensors.items():
        dtype = str(meta.get("dtype", "UNKNOWN")).upper()
        shape = [int(d) for d in meta.get("shape", [])]
        offsets = meta.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            nbytes = int(offsets[1]) - int(offsets[0])
        else:
            nbytes = _prod(shape) * DTYPE_BYTES.get(dtype, 2)

        total_storage_bytes += nbytes
        if _is_ple_tensor(name):
            ple_storage_bytes += nbytes
        elif _is_vision_tensor(name):
            vision_storage_bytes += nbytes
        elif _is_mtp_tensor(name):
            mtp_storage_bytes += nbytes

        if dtype == "F16":
            f16_tensor_count += 1

        # Handle quantized weights + companion scales/biases
        if name.endswith(".scales") or name.endswith(".biases"):
            base = name.rsplit(".", 1)[0]
            if dtype == "F16":
                f16_scale_bias_count += 1
                if len(f16_scale_examples) < 10:
                    f16_scale_examples.append(name)
            elif dtype == "BF16":
                bf16_scale_bias_count += 1

            bits, gs, _mode = _resolve_quant_spec(base, quant_cfg)
            label = f"{'N-gram ' if _is_ple_tensor(base) else ''}Affine {bits}-bit g{gs}"
            b = get_bucket(label)
            b.storage_bytes += nbytes
            b.tensor_count += 1
            continue

        if name.endswith(".weight") and name[: -len(".weight")] in quantized_bases:
            base = name[: -len(".weight")]
            bits, gs, _mode = _resolve_quant_spec(base, quant_cfg)
            scale_meta = all_tensors.get(f"{base}.scales")
            if scale_meta and scale_meta.get("shape"):
                scale_shape = [int(d) for d in scale_meta["shape"]]
                logical_elems = _prod(scale_shape) * gs
            else:
                # Packed uint32 fallback: 32 bits per uint32 element
                logical_elems = (_prod(shape) * 32) // max(bits, 1)

            if bits == 3:
                three_bit_modules.append(base)
            elif bits <= 2:
                two_bit_modules.append(base)

            label = f"{'N-gram ' if _is_ple_tensor(base) else ''}Affine {bits}-bit g{gs}"
            b = get_bucket(label)
            b.logical_params += logical_elems
            b.storage_bytes += nbytes
            b.tensor_count += 1
            total_logical_params += logical_elems
            continue

        # Unquantized tensor (BF16 / F16 / F32 / etc.)
        elems = _prod(shape)
        total_logical_params += elems
        label = f"{dtype} (Unquantized)"
        b = get_bucket(label)
        b.logical_params += elems
        b.storage_bytes += nbytes
        b.tensor_count += 1

    backbone_storage_bytes = (
        total_storage_bytes - ple_storage_bytes - vision_storage_bytes - mtp_storage_bytes
    )

    ordered_buckets = sorted(
        buckets.values(),
        key=lambda x: x.logical_params,
        reverse=True,
    )
    bucket_dicts = []
    for b in ordered_buckets:
        share = (b.logical_params / total_logical_params * 100.0) if total_logical_params else 0.0
        bucket_dicts.append(
            {
                "label": b.label,
                "logical_params": b.logical_params,
                "logical_params_b": round(b.logical_params / 1e9, 3),
                "share_pct": round(share, 2),
                "storage_gib": round(b.storage_gib, 3),
                "effective_bpw": round(b.effective_bpw, 2),
                "tensor_count": b.tensor_count,
            }
        )

    low_bit_examples = (two_bit_modules + three_bit_modules)[:10]

    return AuditReport(
        source=source,
        shard_count=len(headers_by_shard),
        total_tensors=len(all_tensors),
        total_logical_params=total_logical_params,
        total_storage_bytes=total_storage_bytes,
        ple_storage_bytes=ple_storage_bytes,
        vision_storage_bytes=vision_storage_bytes,
        mtp_storage_bytes=mtp_storage_bytes,
        backbone_storage_bytes=backbone_storage_bytes,
        f16_tensor_count=f16_tensor_count,
        f16_scale_bias_count=f16_scale_bias_count,
        bf16_scale_bias_count=bf16_scale_bias_count,
        three_bit_module_count=len(three_bit_modules),
        two_bit_module_count=len(two_bit_modules),
        buckets=bucket_dicts,
        f16_scale_examples=f16_scale_examples,
        low_bit_examples=low_bit_examples,
    )


def audit_remote_repo(
    repo_id: str,
    revision: str = "main",
    token: Optional[str] = None,
    endpoint: str = "https://huggingface.co",
    max_workers: int = 8,
) -> AuditReport:
    """Audit a HuggingFace MLX repo via HTTP Range requests (zero weight download)."""
    base_raw = f"{endpoint.rstrip('/')}/{repo_id}/raw/{revision}"
    config = json.loads(_http_get(f"{base_raw}/config.json", token=token).decode("utf-8"))

    shards: List[str] = []
    try:
        index_raw = _http_get(f"{base_raw}/model.safetensors.index.json", token=token)
        index_data = json.loads(index_raw.decode("utf-8"))
        shards = sorted(set(index_data.get("weight_map", {}).values()))
    except urllib.error.HTTPError:
        tree_url = f"{endpoint.rstrip('/')}/api/models/{repo_id}/tree/{revision}"
        tree = json.loads(_http_get(tree_url, token=token).decode("utf-8"))
        shards = sorted(
            item["path"]
            for item in tree
            if isinstance(item, dict) and str(item.get("path", "")).endswith(".safetensors")
        )

    if not shards:
        raise RuntimeError(f"No .safetensors shards found in {repo_id}@{revision}")

    headers_by_shard: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(shards))) as pool:
        futures = {
            pool.submit(
                read_remote_safetensors_header,
                repo_id,
                shard,
                revision,
                token,
                endpoint,
            ): shard
            for shard in shards
        }
        for fut in as_completed(futures):
            shard = futures[fut]
            headers_by_shard[shard] = fut.result()

    return analyze_headers(f"hf://{repo_id}@{revision}", headers_by_shard, config=config)


def audit_local_dir(model_dir: Path) -> AuditReport:
    """Audit a local directory containing `config.json` and `.safetensors` files."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No .safetensors files found in {model_dir}")
    headers_by_shard = {p.name: read_local_safetensors_header(p) for p in shards}
    return analyze_headers(str(model_dir), headers_by_shard, config=config)


def format_report_markdown(report: AuditReport) -> str:
    """Format an AuditReport as a readable Markdown table and verdict."""
    f16_badge = "PASS (0 F16 scales/biases)" if report.passes_zero_f16_drift else (
        f"WARN ({report.f16_scale_bias_count} F16 scales/biases -> ~0.59% BF16 cast drift)"
    )
    lowbit_badge = "PASS (0 2-bit/3-bit modules)" if report.passes_zero_3bit_crushing else (
        f"WARN ({report.three_bit_module_count} 3-bit, {report.two_bit_module_count} <=2-bit modules)"
    )

    lines = [
        f"## MLX Safetensors Audit: `{report.source}`",
        "",
        f"- **Shards / Tensors**: `{report.shard_count}` shards, `{report.total_tensors:,}` tensors",
        f"- **Total Logical Params**: `{report.total_logical_params / 1e9:.3f}B`",
        f"- **Total Disk Storage**: **`{report.total_storage_gib:.3f} GiB`** (`{report.total_storage_bytes / 1e9:.2f} GB`, `{report.total_effective_bpw:.3f}` effective bpw)",
        f"- **Estimated Splash Resident RAM**: **`~{report.splash_resident_ram_gib:.2f} GiB`** "
        f"(Backbone `{report.backbone_storage_bytes / GIB:.2f}` + Vision `{report.vision_storage_bytes / GIB:.2f}` + MTP `{report.mtp_storage_bytes / GIB:.2f}` + PLE cache `0.21` GiB; PLE SSD `{report.ple_storage_bytes / GIB:.2f}` GiB)",
        f"- **Native-BF16 Scale Check**: **{f16_badge}** (BF16 scales/biases: `{report.bf16_scale_bias_count:,}`, Total F16 tensors: `{report.f16_tensor_count}`)",
        f"- **Zero 3-bit Crushing Check**: **{lowbit_badge}**",
        "",
        "| Format Bucket | Logical Params | Share | Storage | Effective bpw | Tensors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for b in report.buckets:
        lines.append(
            f"| {b['label']} | `{b['logical_params_b']:.3f}B` | `{b['share_pct']:.2f}%` "
            f"| `{b['storage_gib']:.3f} GiB` | `{b['effective_bpw']:.2f}` | `{b['tensor_count']}` |"
        )
    if report.f16_scale_examples:
        lines.extend(["", f"Sample F16 scale/bias tensors: `{', '.join(report.f16_scale_examples[:5])}`"])
    if report.low_bit_examples:
        lines.extend(["", f"Sample <=3-bit crushed modules: `{', '.join(report.low_bit_examples[:5])}`"])
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen4-mlx-audit",
        description="Zero-download remote & local MLX safetensors precision & BF16-scale-drift auditor.",
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--repo",
        "--hf-repo",
        dest="repo",
        default=DEFAULT_HF_REPO,
        help=f"HuggingFace repo id to audit remotely via HTTP Range requests (default: {DEFAULT_HF_REPO}).",
    )
    target.add_argument(
        "--local-dir",
        type=Path,
        help="Local directory containing config.json and .safetensors shards.",
    )
    parser.add_argument("--revision", default="main", help="HuggingFace git revision (default: main).")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        help="HuggingFace endpoint URL (supports HF_ENDPOINT / mirrors).",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN"),
        help="Optional HuggingFace access token.",
    )
    parser.add_argument(
        "--drift-sim",
        action="store_true",
        help="Also print analytical FP16->BF16 quantization scale rounding drift simulation.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of Markdown.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.local_dir is not None:
        report = audit_local_dir(args.local_dir)
    else:
        report = audit_remote_repo(
            args.repo,
            revision=args.revision,
            token=args.token,
            endpoint=args.endpoint,
        )

    if args.json:
        payload = asdict(report)
        payload["total_storage_gib"] = round(report.total_storage_gib, 3)
        payload["total_effective_bpw"] = round(report.total_effective_bpw, 3)
        payload["splash_resident_ram_gib"] = round(report.splash_resident_ram_gib, 3)
        payload["passes_zero_f16_drift"] = report.passes_zero_f16_drift
        payload["passes_zero_3bit_crushing"] = report.passes_zero_3bit_crushing
        if args.drift_sim:
            payload["drift_simulation"] = simulate_fp16_to_bf16_scale_drift()
        print(json.dumps(payload, indent=2))
    else:
        print(format_report_markdown(report))
        if args.drift_sim:
            sim = simulate_fp16_to_bf16_scale_drift()
            print(
                f"\nAnalytical FP16->BF16 Scale Drift Simulation ({int(sim['samples'])} scales): "
                f"rel RMSE = `{sim['fp16_to_bf16_scale_rel_rmse_pct']}%`, "
                f"peak rel err = `{sim['fp16_to_bf16_scale_max_rel_err_pct']}%`, "
                f"native BF16 drift = `{sim['native_bf16_cast_drift_pct']}%`."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
