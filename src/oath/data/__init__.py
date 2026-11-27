"""Off-node ($0 compute) data curation, deduplication, and Parquet packing submodule."""

from oath.data.build_custom_verified import build_verified_counterfactual_corpus
from oath.data.curate_40_40_20 import curate_full_40_40_20_dataset, rebalance_40_40_20_buckets
from oath.data.dedup_and_pack import (
    MinHashLSHIndex,
    PackManifestSummary,
    assign_ancestry_split,
    compute_ast_structural_hash,
    deduplicate_and_pack_parquet,
)
from oath.data.ingest_3dcodefactory import (
    compute_minimal_unified_diff,
    extract_3dcodefactory_records,
    stream_3dcodefactory_from_hf,
    stream_jsonl_zst,
)
from oath.data.ingest_modern_2026 import (
    filter_kodcode_r1_row,
    filter_nemotron_math_v2_row,
    filter_nemotron_science_v2_row,
    filter_openthoughts3_row,
    stream_modern_2026_from_hf,
)
from oath.data.ingest_nvidia_stem import (
    filter_open_code_reasoning_row,
    filter_open_math_reasoning_row,
    filter_open_science_physics_row,
    mine_architecture_seed_prompts,
    stream_nvidia_stem_from_hf,
)
from oath.data.ingest_stack_v2 import (
    fetch_swh_unsigned_blob,
    filter_and_pack_stack_v2_repo,
    is_permissive_license,
    stream_stack_v2_from_hf,
)
from oath.data.ingest_webui import filter_webui_row, serialize_dom_bbox_tree, stream_webui_from_hf
from oath.data.schemas import CURATED_PARQUET_SCHEMA, CuratedTrainingRecord, format_three_mode_chat

__all__ = [
    "CURATED_PARQUET_SCHEMA",
    "CuratedTrainingRecord",
    "format_three_mode_chat",
    "serialize_dom_bbox_tree",
    "filter_webui_row",
    "stream_webui_from_hf",
    "stream_jsonl_zst",
    "compute_minimal_unified_diff",
    "extract_3dcodefactory_records",
    "stream_3dcodefactory_from_hf",
    "is_permissive_license",
    "fetch_swh_unsigned_blob",
    "filter_and_pack_stack_v2_repo",
    "stream_stack_v2_from_hf",
    "filter_open_math_reasoning_row",
    "filter_open_science_physics_row",
    "filter_open_code_reasoning_row",
    "mine_architecture_seed_prompts",
    "stream_nvidia_stem_from_hf",
    "build_verified_counterfactual_corpus",
    "curate_full_40_40_20_dataset",
    "rebalance_40_40_20_buckets",
    "MinHashLSHIndex",
    "PackManifestSummary",
    "assign_ancestry_split",
    "compute_ast_structural_hash",
    "deduplicate_and_pack_parquet",
]
