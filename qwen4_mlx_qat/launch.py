"""Auto-tuned Apple Silicon Splash + DFlash2 launcher for Qwen4-35B-A3B-QAT-5.2bit-MLX."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import shlex
import subprocess
import sys
from typing import List, Optional

from . import DEFAULT_DRAFT_REPO, DEFAULT_HF_REPO


@dataclass(frozen=True)
class LaunchProfile:
    tier_name: str
    ram_gb: int
    supported: bool
    max_context: str
    kv_format: str
    cached_states: str
    use_persistent_cache: bool
    max_cache_disk: str
    thinking_token_budget: int
    notes: str


def detect_mac_ram_gb() -> int:
    """Detect unified memory size in GiB on macOS via sysctl (fallback 48 if unavailable)."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return max(1, int(round(int(out) / (1024 ** 3))))
    except Exception:
        return 48


def select_launch_profile(ram_gb: int) -> LaunchProfile:
    """Select verified Splash serving flags based on Apple Silicon unified memory."""
    if ram_gb < 32:
        return LaunchProfile(
            tier_name="24GB (Tight / Not Recommended for 5.2-bit)",
            ram_gb=ram_gb,
            supported=False,
            max_context="32K",
            kv_format="q4",
            cached_states="exact",
            use_persistent_cache=True,
            max_cache_disk="16G",
            thinking_token_budget=2048,
            notes=(
                "Resident RAM for 5.2-bit QAT is ~22.52 GiB (with Splash PLE SSD streaming). "
                "On 24 GB Macs, macOS headroom is very tight; prefer a 32 GB+ Mac or a smaller 4-bit quant."
            ),
        )
    if ram_gb < 48:
        return LaunchProfile(
            tier_name="32GB Mac (Balanced Headroom)",
            ram_gb=ram_gb,
            supported=True,
            max_context="256K",
            kv_format="q8",
            cached_states="exact",
            use_persistent_cache=True,
            max_cache_disk="24G",
            thinking_token_budget=4096,
            notes=(
                "Leaves generous macOS headroom alongside ~22.52 GiB resident weights; "
                "use 128K-256K context with q8 KV cache."
            ),
        )
    if ram_gb < 64:
        return LaunchProfile(
            tier_name="48GB Mac (Verified Gold Standard)",
            ram_gb=ram_gb,
            supported=True,
            max_context="1M",
            kv_format="bf16",
            cached_states="exact",
            use_persistent_cache=True,
            max_cache_disk="32G",
            thinking_token_budget=4096,
            notes=(
                "Verified on M5 Pro 48 GB: 569K pure-RAM lossless BF16 KV spilling seamlessly to "
                "full 1M context on NVMe SSD; 247.4 tok/s peak with DFlash2 & 108/108 DeepSWE PASS."
            ),
        )
    return LaunchProfile(
        tier_name=f"{ram_gb}GB+ Mac (Full-RAM 1M BF16 KV)",
        ram_gb=ram_gb,
        supported=True,
        max_context="1M",
        kv_format="bf16",
        cached_states="exact",
        use_persistent_cache=True,
        max_cache_disk="64G",
        thinking_token_budget=4096,
        notes=(
            "Fits full 22.52 GiB resident weights plus massive lossless BF16 KV cache in unified RAM "
            "with zero memory pressure."
        ),
    )


def build_splash_command(
    profile: LaunchProfile,
    model_dir: str = "./Qwen4-35B-A3B-QAT-5.2bit-MLX",
    draft_dir: Optional[str] = "./Qwen4-35B-A3B-Dflash2",
    host: str = "127.0.0.1",
    port: int = 18800,
    cache_dir: str = "./splash_ssd_cache",
) -> List[str]:
    cmd = [
        "splash",
        "serve",
        "--model",
        "local/Qwen4-35B-A3B-QAT-5.2bit-MLX",
        "--model-dir",
        model_dir,
    ]
    if draft_dir:
        cmd.extend(["--draft-model", draft_dir])
    cmd.extend(
        [
            "--host",
            host,
            "--port",
            str(port),
            "--max-context",
            profile.max_context,
            "--kv-format",
            profile.kv_format,
            "--cached-states",
            profile.cached_states,
            "--thinking-token-budget",
            str(profile.thinking_token_budget),
        ]
    )
    if profile.use_persistent_cache:
        cmd.extend(
            [
                "--cache-dir",
                cache_dir,
                "--max-cache-disk",
                profile.max_cache_disk,
                "--persistent-cache",
            ]
        )
    cmd.extend(
        [
            "--sampling-default",
            "temperature=0.6",
            "--sampling-default",
            "top_p=0.95",
            "--sampling-default",
            "top_k=20",
        ]
    )
    return cmd


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen4-mlx-launch",
        description="Auto-tuned Apple Silicon Splash + DFlash2 launcher for Qwen4-35B-A3B-QAT-5.2bit-MLX.",
    )
    parser.add_argument(
        "--ram-gb",
        type=int,
        default=None,
        help="Override detected Apple Silicon unified memory in GB (e.g. 32, 48, 64, 128).",
    )
    parser.add_argument("--model-dir", default="./Qwen4-35B-A3B-QAT-5.2bit-MLX")
    parser.add_argument("--draft-dir", default="./Qwen4-35B-A3B-Dflash2")
    parser.add_argument("--no-draft", action="store_true", help="Disable DFlash2 speculative draft.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    parser.add_argument("--cache-dir", default="./splash_ssd_cache")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the generated `splash serve` command instead of printing dry-run instructions.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON plan.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ram_gb = args.ram_gb if args.ram_gb is not None else detect_mac_ram_gb()
    profile = select_launch_profile(ram_gb)
    draft = None if args.no_draft else args.draft_dir
    cmd = build_splash_command(
        profile=profile,
        model_dir=args.model_dir,
        draft_dir=draft,
        host=args.host,
        port=args.port,
        cache_dir=args.cache_dir,
    )

    download_cmds = [
        "brew install incoai/tap/splash",
        f"hf download {DEFAULT_HF_REPO} --local-dir {shlex.quote(args.model_dir)}",
    ]
    if draft:
        download_cmds.append(
            f"hf download {DEFAULT_DRAFT_REPO} --local-dir {shlex.quote(draft)}"
        )

    if args.json:
        print(
            json.dumps(
                {
                    "profile": asdict(profile),
                    "setup_commands": download_cmds,
                    "serve_command": cmd,
                    "serve_shell": " ".join(shlex.quote(c) for c in cmd),
                },
                indent=2,
            )
        )
        return 0

    print(f"Detected/Selected Mac Unified Memory: {ram_gb} GB -> {profile.tier_name}")
    print(f"Notes: {profile.notes}\n")
    print("# 1. One-time install & weight download:")
    for line in download_cmds:
        print(line)
    print("\n# 2. Launch Splash server:")
    pretty_lines = [f"{shlex.quote(cmd[0])} {shlex.quote(cmd[1])}"]
    i = 2
    while i < len(cmd):
        if cmd[i].startswith("--") and i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
            pretty_lines.append(f"  {shlex.quote(cmd[i])} {shlex.quote(cmd[i + 1])}")
            i += 2
        else:
            pretty_lines.append(f"  {shlex.quote(cmd[i])}")
            i += 1
    print(" \\\n".join(pretty_lines))

    if args.execute:
        if not profile.supported:
            print(
                "\nRefusing to auto-execute on <32 GB unified memory without manual adjustment.",
                file=sys.stderr,
            )
            return 2
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
