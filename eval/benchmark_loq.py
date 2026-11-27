"""Run real Oath inference against synthetic, exact-length codebase retrieval probes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile


CONTEXTS = (32768, 131072, 524288)
MODES = ("none", "low", "high")
TELEMETRY_RE = re.compile(r"^\[oath-runtime telemetry\] (.+)$", re.MULTILINE)
USAGE_RE = re.compile(r"^\[oath-runtime usage\] prompt_tokens=(\d+) completion_tokens=(\d+) finish_reason=(\w+)$", re.MULTILINE)
OUTPUT_RE = re.compile(r"^\[oath-runtime decoded_output \(\d+ tokens\)\] (.*)\Z", re.MULTILINE | re.DOTALL)
BACKEND_RE = re.compile(r"^\[oath-runtime backend\] (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class NeedleRun:
    context_capacity: int
    prompt_tokens: int
    completion_tokens: int
    mode: str
    needle_at_filler_fraction: float
    matched_needle: bool
    finish_reason: str
    prefill_tok_s: float
    decode_tok_s: float
    estimated_vram_mb: float
    measured_peak_dedicated_vram_mb: None
    cold_kv_payload_mb: float
    backend: str
    raw_response: str


def parse_measurement(stdout: str, *, context: int, output_budget: int, mode: str, needle: str) -> NeedleRun:
    usage = USAGE_RE.search(stdout)
    telemetry = TELEMETRY_RE.search(stdout)
    output = OUTPUT_RE.search(stdout)
    backend = BACKEND_RE.search(stdout)
    if not all((usage, telemetry, output, backend)):
        raise RuntimeError("Runtime did not report usage, telemetry, output, and backend")
    assert usage and telemetry and output and backend
    prompt_count, completion_count = map(int, usage.groups()[:2])
    if prompt_count != context - output_budget or not 0 <= completion_count <= output_budget:
        raise RuntimeError(f"Runtime used {prompt_count} prompt and {completion_count} output tokens; expected exact budget for {context}")
    fields = dict(part.split("=", 1) for part in telemetry[1].split(" | "))
    reply = output[1].strip()
    return NeedleRun(
        context_capacity=context, prompt_tokens=prompt_count, completion_tokens=completion_count,
        mode=mode, needle_at_filler_fraction=0.25,
        matched_needle=bool(re.search(rf"(?<![\w-]){re.escape(needle)}(?![\w-])", reply)),
        finish_reason=usage[3], prefill_tok_s=float(fields["prefill_tok_s"]), decode_tok_s=float(fields["decode_tok_s"]),
        estimated_vram_mb=float(fields["estimated_vram_mb"]), measured_peak_dedicated_vram_mb=None,
        cold_kv_payload_mb=float(fields["cold_kv_payload_mb"]), backend=backend[1], raw_response=reply,
    )


def run_probe(runtime: Path, model: Path, code: Path, needle_file: Path, *, context: int,
              output_budget: int, mode: str, run: int, seed: int, timeout: int, allow_fallback: bool) -> NeedleRun:
    rng = random.Random(f"{seed}:{context}:{mode}:{run}")
    needle = f"OATH-{rng.getrandbits(64):016X}"
    needle_file.write_text(f'\n// release_keys.ts\nexport const RELEASE_CHECKSUM = "{needle}";\n', encoding="utf-8")
    command = [str(runtime.resolve()), "--model", str(model.resolve()), "--ctx-size", str(context),
               "--device", "A530M", "--thinking", mode, "--max-tokens", str(output_budget), "--mtp-draft", "0",
               "--prompt-file", str(code.resolve()), "--needle-file", str(needle_file),
               "--benchmark-prompt-tokens", str(context - output_budget), "--prompt",
               "\nQuestion: What is the exact value of RELEASE_CHECKSUM in release_keys.ts? Return only the value.\nAnswer:"]
    if allow_fallback:
        command.append("--allow-igpu-fallback")
    proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"oath-runtime exited {proc.returncode}: {proc.stderr[-2000:]}")
    return parse_measurement(proc.stdout, context=context, output_budget=output_budget, mode=mode, needle=needle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--code-filler", type=Path, required=True, help="UTF-8 code sample repeated at token boundaries")
    parser.add_argument("--contexts", type=int, nargs="+", default=CONTEXTS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--allow-fallback", action="store_true", help="Off-device smoke only; never an Arc hardware result")
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/benchmark_loq_report.json"))
    args = parser.parse_args()
    if not 1 <= args.runs <= 20 or args.timeout_seconds <= 0 or any(not 0 < args.max_tokens < n <= 524288 for n in args.contexts):
        parser.error("Invalid runs, timeout, context, or output budget")
    if not all(path.is_file() for path in (args.runtime_bin, args.model, args.code_filler)):
        parser.error("Runtime binary, model, and code sample must exist")

    results = []
    with tempfile.TemporaryDirectory(prefix="oath-needle-") as workdir:
        needle_file = Path(workdir) / "needle.ts"
        for context in args.contexts:
            for mode in args.modes:
                measurements, errors = [], []
                for run in range(args.runs):
                    try:
                        measurements.append(run_probe(
                            args.runtime_bin, args.model, args.code_filler, needle_file, context=context,
                            output_budget=args.max_tokens, mode=mode, run=run, seed=args.seed,
                            timeout=args.timeout_seconds, allow_fallback=args.allow_fallback,
                        ))
                    except (RuntimeError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
                        errors.append(str(error))
                        break
                results.append({"context_capacity": context, "mode": mode, "completed": len(measurements),
                                "retrieved": sum(m.matched_needle for m in measurements), "errors": errors,
                                "median_decode_tok_s": statistics.median(m.decode_tok_s for m in measurements) if measurements else None,
                                "runs": [asdict(m) for m in measurements]})

    report = {"workload": "synthetic code repetition and randomized key retrieval; each run loads a fresh runtime",
              "soft_fallback_allowed": args.allow_fallback, "measures_dedicated_vram": False,
              "results": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.out_json), "conditions": len(results)}))
    return 0 if all(row["completed"] == row["retrieved"] == args.runs for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
