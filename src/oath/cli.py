"""Unified Command-Line Interface (`oath`) for Octanon Labs Oath 1.o."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from oath.data.build_custom_verified import build_verified_counterfactual_corpus
from oath.data.curate_40_40_20 import curate_full_40_40_20_dataset
from oath.data.dedup_and_pack import deduplicate_and_pack_parquet
from oath.export.checksums import generate_model_card, write_sha256_manifest
from oath.export.merge_and_quantize import export_oath_gguf_bundle
from oath.model.config import MemoryBudget512K, OathConfig
from oath.model.oath_for_causal_lm import OathForCausalLM
from oath.model.surgery import pull_and_strip_qwen35_from_hub, strip_safetensors_directory


def cmd_budget(args: argparse.Namespace) -> int:
    cfg = OathConfig.from_yaml(args.config) if args.config else OathConfig()
    budget = MemoryBudget512K.compute(cfg, hot_vram_tokens=args.hot_tokens)
    print(json.dumps(budget.__dict__, indent=2))
    return 0 if (budget.fits_4gb_vram and budget.fits_16gb_ram) else 1


def cmd_surgery(args: argparse.Namespace) -> int:
    if args.from_hub:
        out_dir, rep = pull_and_strip_qwen35_from_hub(
            repo_id=args.input_dir,
            revision=args.revision,
            output_dir=args.output_dir,
        )
        print(json.dumps({"output_dir": str(out_dir), "report": rep.__dict__ if rep else "cached"}, indent=2))
        return 0
    report = strip_safetensors_directory(args.input_dir, args.output_dir)
    print(json.dumps(report.__dict__, indent=2))
    return 0


def cmd_build_sample_shards(args: argparse.Namespace) -> int:
    records = build_verified_counterfactual_corpus(num_variants_per_family=args.variants)
    summary = deduplicate_and_pack_parquet(
        records,
        output_dir=args.output_dir,
        train_ratio=0.70,
        dev_ratio=0.15,
    )
    print(
        json.dumps(
            {
                "kept_records": summary.kept_records,
                "dropped_duplicates": summary.dropped_duplicates,
                "split_counts": summary.split_counts,
                "bucket_counts": summary.bucket_counts,
                "files": [str(p) for p in summary.parquet_files],
            },
            indent=2,
        )
    )
    return 0


def cmd_curate_40_40_20(args: argparse.Namespace) -> int:
    summary = curate_full_40_40_20_dataset(
        output_dir=args.output_dir,
        config_path=args.config,
        stream_huggingface=not args.offline_only,
        target_total_records=args.target_records,
        custom_variants=args.custom_variants,
    )
    print(
        json.dumps(
            {
                "kept_records": summary.kept_records,
                "dropped_duplicates": summary.dropped_duplicates,
                "split_counts": summary.split_counts,
                "bucket_counts": summary.bucket_counts,
                "files": [str(p) for p in summary.parquet_files],
            },
            indent=2,
        )
    )
    return 0


def cmd_export_fixture(args: argparse.Namespace) -> int:
    torch.manual_seed(20261126)
    cfg = OathConfig.tiny_fixture()
    model = OathForCausalLM(cfg, include_teacher_bridges=True)
    out_dir = Path(args.output_dir)
    summary = export_oath_gguf_bundle(model, out_dir, quant_mode=args.quant)
    generate_model_card(out_dir / "MODEL_CARD.md")
    write_sha256_manifest(out_dir)
    print(
        json.dumps(
            {
                "oath_file": str(summary.oath_file),
                "oath_size_bytes": summary.oath_size_bytes,
                "static_gguf_file": str(summary.static_gguf_file),
                "tensor_count": summary.tensor_count,
                "quantized_tensor_count": summary.quantized_tensor_count,
                "embedded_vocab_tokens": summary.embedded_vocab_tokens,
            },
            indent=2,
        )
    )
    return 0


def cmd_smoke_train(args: argparse.Namespace) -> int:
    from oath.distill.trainer_rocm import run_local_cpu_smoke_pipeline

    report = run_local_cpu_smoke_pipeline(args.output_dir)
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oath",
        description="Oath 1.o (Octanon Labs) — Architecture, Data Verification, Distillation & Export CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_budget = sub.add_parser("memory-budget", help="Verify 512K context memory physics on 4 GB VRAM + 16 GB RAM")
    p_budget.add_argument("--config", type=str, default="configs/model_oath_1o_mhc.yaml")
    p_budget.add_argument("--hot-tokens", type=int, default=65536)
    p_budget.set_defaults(func=cmd_budget)

    p_surg = sub.add_parser("surgery", help="Strip multimodal vision weights from Qwen/Qwen3.5-4B safetensors")
    p_surg.add_argument("--input-dir", type=str, required=True, help="Local directory or HF repo ID (with --from-hub)")
    p_surg.add_argument("--output-dir", type=str, required=True)
    p_surg.add_argument("--from-hub", action="store_true", help="Pull directly from HuggingFace Hub via hf_transfer")
    p_surg.add_argument("--revision", type=str, default="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    p_surg.set_defaults(func=cmd_surgery)

    p_data = sub.add_parser("build-verified-shards", help="Generate & pack local counterfactual zero-mock Parquet shards")
    p_data.add_argument("--output-dir", type=str, default="shards/verified_smoke")
    p_data.add_argument("--variants", type=int, default=6)
    p_data.set_defaults(func=cmd_build_sample_shards)

    p_curate = sub.add_parser("curate-40-40-20", help="Stream & verify full 40/40/20 HF + Custom Parquet shards")
    p_curate.add_argument("--output-dir", type=str, default="shards/curated_40_40_20")
    p_curate.add_argument("--config", type=str, default="configs/data_mix_40_40_20.yaml")
    p_curate.add_argument("--target-records", type=int, default=2500)
    p_curate.add_argument("--custom-variants", type=int, default=24)
    p_curate.add_argument("--offline-only", action="store_true", help="Run strictly offline counterfactual verification")
    p_curate.set_defaults(func=cmd_curate_40_40_20)

    p_exp = sub.add_parser("export-fixture", help="Export step-0 micro .oath + static GGUF v3 bundle")
    p_exp.add_argument("--output-dir", type=str, default="artifacts/micro_oath")
    p_exp.add_argument("--quant", type=str, default="q4_0", choices=["q4_0", "q4_k_m"])
    p_exp.set_defaults(func=cmd_export_fixture)

    p_smoke = sub.add_parser("smoke-train", help="Run full $0 CPU Stage 0-4 distillation + QAT + .oath export smoke")
    p_smoke.add_argument("--output-dir", type=str, default="artifacts/smoke_pipeline")
    p_smoke.set_defaults(func=cmd_smoke_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
