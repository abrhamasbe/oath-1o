"""SHA-256 Artifact Verification Manifest & Honest Model Card Generator (`checksums.py`)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
from typing import Mapping


@dataclass(frozen=True)
class ChecksumEntry:
    relative_path: str
    size_bytes: int
    sha256: str


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(directory: str | Path, manifest_name: str = "SHA256SUMS") -> list[ChecksumEntry]:
    """Hash every artifact file in `directory` and write standard `sha256sum -c` compatible manifest."""
    root = Path(directory)
    entries: list[ChecksumEntry] = []
    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.name == manifest_name:
            continue
        rel = file_path.relative_to(root).as_posix()
        digest = compute_file_sha256(file_path)
        entries.append(ChecksumEntry(relative_path=rel, size_bytes=file_path.stat().st_size, sha256=digest))

    lines = [f"{e.sha256}  {e.relative_path}" for e in entries]
    (root / manifest_name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return entries


def verify_sha256_manifest(
    directory: str | Path, manifest_name: str = "SHA256SUMS", *, require_complete: bool = False,
) -> tuple[bool, list[str]]:
    """Verify checksums and optionally reject files not covered by the manifest."""
    root = Path(directory).resolve()
    manifest_file = root / manifest_name
    if not manifest_file.is_file() or manifest_file.is_symlink():
        return False, ["manifest_missing_or_unsafe"]

    mismatches: list[str] = []
    seen: set[str] = set()
    for number, line in enumerate(manifest_file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not match:
            mismatches.append(f"invalid_line:{number}")
            continue
        expected_hash, relative = match.groups()
        rel = PurePosixPath(relative)
        key = rel.as_posix()
        if not rel.parts or rel.is_absolute() or ".." in rel.parts or "\\" in relative or key in seen:
            mismatches.append(f"invalid_path:{relative}")
            continue
        seen.add(key)
        target = root / key
        if target.resolve() != target or not target.is_file():
            mismatches.append(f"missing_or_unsafe:{relative}")
        elif compute_file_sha256(target) != expected_hash.lower():
            mismatches.append(f"corrupt:{relative}")
    if not seen:
        mismatches.append("manifest_empty")
    if require_complete:
        for path in sorted(root.rglob("*")):
            key = path.relative_to(root).as_posix()
            if key != manifest_name and (path.is_file() or path.is_symlink()) and key not in seen:
                mismatches.append(f"unlisted:{key}")
    return not mismatches, mismatches


def generate_model_card(
    output_path: str | Path,
    eval_metrics: Mapping[str, float] | None = None,
    shipping_gate_passed: bool | None = None,
) -> Path:
    """Write honest Apache-2.0 Model Card recording only measured metrics (never fabricated numbers)."""
    out = Path(output_path)
    metrics_block = "_Pending held-out evaluation run via `python -m eval.eval_suite`._\n"
    if eval_metrics:
        rows = "\n".join(f"| `{k}` | `{v:.4f}` |" for k, v in sorted(eval_metrics.items()))
        gate_str = "PASSED" if shipping_gate_passed else ("FAILED" if shipping_gate_passed is not None else "UNCHECKED")
        metrics_block = f"**Predeclared Shipping Gate Status:** `{gate_str}`\n\n| Metric | Measured Value |\n|---|---|\n{rows}\n"

    card = f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
  - octanon-labs
  - oath-1o
  - gated-deltanet
  - manifold-constrained-hyper-connections
  - birkhoff-sinkhorn
  - rocm-mi355x
---

# Oath 1.o — Octanon Labs

**Oath 1.o** (`oath-1o`) is a ~3.5B text-only hybrid reasoning model derived from `Qwen/Qwen3.5-4B`
(Apache-2.0) equipped with a **Contractive Manifold-Constrained Latent Reasoning Core (`ContractiveMHCLoop`)**
across hybrid layers 8–23 (`S = 4` Birkhoff-polytope Sinkhorn-Knopp residual streams, input-anchored
damping, adaptive energy halting across `none` / `low` / `high` modes, and post-loop DeltaNet/KV cache commit).

## Local Hardware Contract
- **Target GPU:** 4 GB VRAM (`Intel Arc A530M` via Vulkan `oath-runtime`) + 16 GB Host RAM.
- **Context Window:** Up to **524,288 (512K)** tokens via YaRN RoPE on the 8 Gated Attention layers,
  constant **25.17 MB** FP16 DeltaNet state across the 24 linear layers, and 2-tier Q4_0 sparse block paging.
- **Max Output:** Up to **131,072** tokens in `high` mode.

## Measured Held-Out Evaluation
{metrics_block}
"""
    out.write_text(card, encoding="utf-8")
    return out
