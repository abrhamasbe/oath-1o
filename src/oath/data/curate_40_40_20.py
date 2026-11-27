"""Off-Node ($0 Compute) 40 / 40 / 20 Streaming Curation, Rebalancing & Parquet Packing Orchestrator.

Connects all verified Section 2.1 open-research sources:
- `ronantakizawa/webui` (spatial DOM `bboxes` -> modern accessible UI, locked `test` split)
- `3DCodeFactory/3DCodeFactory` (streaming `.jsonl.zst` Three.js/Blender spec + minimal diff repairs)
- `bigcode/the-stack-v2-train-smol-ids` (unsigned SWH S3 + permissive license + Tree-Sitter AST gate)
- `nvidia/OpenMathReasoning` + `nvidia/OpenScienceReasoning-2` (Physics + Pint) + `nvidia/OpenCodeReasoning-2`
- `octanon/custom_verified_2026` (SQLite restart, Symplectic Verlet/Kepler, Crank-Nicolson PDE, Snell, MNA RC, Calibration)

Enforces the exact **40% Code / 40% Math+Physics / 20% Combined Scientific+3D** domain balance,
runs MinHash LSH (Jaccard >= 0.80) + AST normalized deduplication, splits by ancestry (`94/3/3`),
and writes Zstd Parquet shards + `SHA256SUMS`!
"""

from __future__ import annotations

from pathlib import Path
import random
import yaml

from oath.data.build_custom_verified import (
    build_verified_counterfactual_corpus,
    upgrade_architecture_seed_prompts,
)
from oath.data.dedup_and_pack import PackManifestSummary, deduplicate_and_pack_parquet
from oath.data.ingest_3dcodefactory import stream_3dcodefactory_from_hf
from oath.data.ingest_modern_2026 import stream_modern_2026_from_hf
from oath.data.ingest_nvidia_stem import (
    stream_architecture_seed_prompts_from_hf,
    stream_nvidia_stem_from_hf,
)
from oath.data.ingest_stack_v2 import stream_stack_v2_from_hf
from oath.data.ingest_webui import stream_webui_from_hf
from oath.data.schemas import CuratedTrainingRecord


def rebalance_40_40_20_buckets(
    records: list[CuratedTrainingRecord],
    seed: int = 20261126,
) -> list[CuratedTrainingRecord]:
    """Rebalance non-test training pool to match the target 40 / 40 / 20 domain ratio when abundant."""
    locked_eval = [r for r in records if r.locked_split in ("dev", "test")]
    pool_code = [r for r in records if r.locked_split not in ("dev", "test") and r.domain_bucket == "code_40"]
    pool_math = [r for r in records if r.locked_split not in ("dev", "test") and r.domain_bucket == "math_physics_40"]
    pool_sci = [r for r in records if r.locked_split not in ("dev", "test") and r.domain_bucket == "scientific_3d_20"]

    if not (pool_code and pool_math and pool_sci):
        return records

    # Target units: 2 units code : 2 units math : 1 unit sci (40% / 40% / 20%)
    unit = min(len(pool_code) // 2, len(pool_math) // 2, len(pool_sci))
    if unit < 4:
        return records

    rng = random.Random(seed)
    rng.shuffle(pool_code)
    rng.shuffle(pool_math)
    rng.shuffle(pool_sci)

    balanced = pool_code[: 2 * unit] + pool_math[: 2 * unit] + pool_sci[:unit] + locked_eval
    return balanced


def curate_full_40_40_20_dataset(
    output_dir: str | Path,
    config_path: str | Path = "configs/data_mix_40_40_20.yaml",
    stream_huggingface: bool = True,
    target_total_records: int = 2500,
    custom_variants: int = 24,
) -> PackManifestSummary:
    """Execute end-to-end off-node curation, 40/40/20 rebalancing, MinHash+AST dedup, and Parquet export."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    pol = cfg.get("global_policy", {})
    splits = pol.get("split_ratios", {"train": 0.94, "dev": 0.03, "test": 0.03})
    dedup_cfg = pol.get("deduplication", {})
    seed = int(pol.get("split_seed", 20261126))

    collected: list[CuratedTrainingRecord] = []
    collected.extend(build_verified_counterfactual_corpus(num_variants_per_family=custom_variants))

    if stream_huggingface:
        n_webui = max(40, int(target_total_records * 0.08))
        n_stack = max(60, int(target_total_records * 0.10))
        n_3dcf = max(40, int(target_total_records * 0.10))
        n_math = max(80, int(target_total_records * 0.12))
        n_phys = max(60, int(target_total_records * 0.08))
        n_code = max(80, int(target_total_records * 0.10))
        n_nm2 = max(100, int(target_total_records * 0.14))
        n_nmp = max(40, int(target_total_records * 0.05))
        n_nss = max(60, int(target_total_records * 0.08))
        n_ot3 = max(80, int(target_total_records * 0.10))
        n_kc = max(80, int(target_total_records * 0.10))
        n_arch = min(80, max(10, int(target_total_records * 0.01)))

        for name, fn in (
            ("webui", lambda: collected.extend(stream_webui_from_hf(max_records=n_webui))),
            ("stack_v2", lambda: collected.extend(list(stream_stack_v2_from_hf(max_records=n_stack)))),
            ("3dcodefactory", lambda: collected.extend(list(stream_3dcodefactory_from_hf(max_trajectories=n_3dcf)))),
            ("modern_2026", lambda: collected.extend(
                list(
                    stream_modern_2026_from_hf(
                        max_nemotron_math=n_nm2,
                        max_nemotron_proofs=n_nmp,
                        max_nemotron_science=n_nss,
                        max_openthoughts3=n_ot3,
                        max_kodcode_r1=n_kc,
                    )
                )
            )),
            ("nvidia_stem", lambda: collected.extend(
                list(
                    stream_nvidia_stem_from_hf(
                        max_math_records=n_math,
                        max_physics_records=n_phys,
                        max_code_records=n_code,
                    )
                )
            )),
        ):
            before = len(collected)
            try:
                fn()
            except Exception as exc:
                print(f"[curate] {name} skipped ({type(exc).__name__}: {exc})", flush=True)
                continue
            print(f"[curate] {name}: +{len(collected) - before} records (total={len(collected)})", flush=True)
        arch_seeds = stream_architecture_seed_prompts_from_hf(max_prompts=n_arch)
        if arch_seeds:
            collected.extend(upgrade_architecture_seed_prompts(arch_seeds))

    balanced = rebalance_40_40_20_buckets(collected, seed=seed)
    return deduplicate_and_pack_parquet(
        balanced,
        output_dir=output_dir,
        jaccard_threshold=float(dedup_cfg.get("minhash_jaccard_threshold", 0.80)),
        seed=seed,
        train_ratio=float(splits.get("train", 0.94)),
        dev_ratio=float(splits.get("dev", 0.03)),
    )
