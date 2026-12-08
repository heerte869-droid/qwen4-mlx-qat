"""Zero-dependency OpenAI-compatible TTFT, throughput, and deterministic smoke benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import time
from typing import Any, Dict, List, Optional
import urllib.request


@dataclass(frozen=True)
class SmokeCase:
    case_id: str
    prompt: str
    expected_substrings: List[str]


DEFAULT_SMOKE_CASES: List[SmokeCase] = [
    SmokeCase(
        case_id="strict_json_extraction",
        prompt=(
            "Return ONLY valid compact JSON (no markdown fences) with keys "
            "`model`, `bits`, `zero_3bit`, and `f16_scales` representing: "
            "Qwen4-35B-A3B, 5.21, true, 0."
        ),
        expected_substrings=['"model"', '"Qwen4-35B-A3B"', "5.21", "true", "0"],
    ),
    SmokeCase(
        case_id="python_edge_case_algo",
        prompt=(
            "Write a concise Python function `merge_intervals(intervals)` that merges "
            "overlapping `[start, end]` intervals and handles empty input. Output code only."
        ),
        expected_substrings=["def merge_intervals", "sort", "return"],
    ),
    SmokeCase(
        case_id="math_modular_check",
        prompt="Compute (17^3 + 29 * 13) mod 97. End your reply with `ANSWER: <integer>`.",
        expected_substrings=["ANSWER: 52"],
    ),
]


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    ttft_s: float
    wall_s: float
    completion_tokens: int
    decode_tok_s: float
    excerpt: str


def run_streaming_chat_case(
    base_url: str,
    model: str,
    case: SmokeCase,
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout: float = 120.0,
) -> CaseResult:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": case.prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_token_t: Optional[float] = None
    chunks: List[str] = []
    usage_completion_tokens: Optional[int] = None
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event: Dict[str, Any] = json.loads(data_str)
            usage = event.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                usage_completion_tokens = int(usage["completion_tokens"])
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    chunks.append(piece)
                    chunk_count += 1

    t1 = time.perf_counter()
    text = "".join(chunks)
    ttft = (first_token_t - t0) if first_token_t is not None else (t1 - t0)
    decode_s = max(t1 - (first_token_t or t0), 1e-6)
    tokens = usage_completion_tokens if usage_completion_tokens is not None else chunk_count
    tok_s = tokens / decode_s if tokens > 0 else 0.0
    passed = all(sub in text for sub in case.expected_substrings)

    return CaseResult(
        case_id=case.case_id,
        passed=passed,
        ttft_s=round(ttft, 3),
        wall_s=round(t1 - t0, 3),
        completion_tokens=tokens,
        decode_tok_s=round(tok_s, 1),
        excerpt=text.strip().replace("\n", " ")[:120],
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qwen4-mlx-bench",
        description="Lightweight TTFT, decode tok/s, and deterministic smoke benchmark for Splash/MLX servers.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18800/v1")
    parser.add_argument("--model", default="local/Qwen4-35B-A3B-QAT-5.2bit-MLX")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    results = [
        run_streaming_chat_case(args.base_url, args.model, case, max_tokens=args.max_tokens)
        for case in DEFAULT_SMOKE_CASES
    ]

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(f"Benchmark Target: {args.base_url} ({args.model})\n")
        print("| Case | Status | TTFT | Decode Speed | Tokens | Wall |")
        print("|---|:---:|---:|---:|---:|---:|")
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            print(
                f"| `{r.case_id}` | {status} | `{r.ttft_s:.3f}s` | `{r.decode_tok_s:.1f} tok/s` "
                f"| `{r.completion_tokens}` | `{r.wall_s:.2f}s` |"
            )
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
