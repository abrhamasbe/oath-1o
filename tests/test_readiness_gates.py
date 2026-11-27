from dataclasses import asdict
from hashlib import sha256
import json

import pytest
import torch
from torch import nn

from eval.benchmark_loq import parse_measurement
from eval.eval_suite import build_smoke_eval_manifest, load_predictions, load_sealed_manifest
from oath.export.checksums import verify_sha256_manifest, write_sha256_manifest
from oath.model.lora import LoRALinear
from oath.model.qat import QATLinearWrapper, disable_stage3_qat, enable_stage3_qat


def test_qat_wraps_lora_once_and_preserves_gradients():
    base = nn.Linear(8, 8)
    lora = LoRALinear(base, r=4)
    model = nn.Sequential(lora)
    assert enable_stage3_qat(model, group_size=4) == 1
    assert enable_stage3_qat(model, group_size=4) == 0
    assert isinstance(model[0], QATLinearWrapper)
    assert lora.base_layer is base
    model(torch.ones(2, 8)).sum().backward()
    assert lora.lora_B.grad is not None and lora.lora_B.grad.abs().sum() > 0
    assert disable_stage3_qat(model) == 1
    assert model[0] is lora


def test_checksums_reject_unlisted_manipulated_and_outside_paths(tmp_path):
    path = tmp_path / "train_0.parquet"
    path.write_bytes(b"fixture")
    manifest = tmp_path / "SHA256SUMS"
    manifest.touch()
    assert verify_sha256_manifest(tmp_path) == (False, ["manifest_empty"])
    write_sha256_manifest(tmp_path)
    assert verify_sha256_manifest(tmp_path, require_complete=True) == (True, [])
    extra = tmp_path / "unlisted.parquet"
    extra.touch()
    assert verify_sha256_manifest(tmp_path, require_complete=True) == (False, ["unlisted:unlisted.parquet"])
    path.write_bytes(b"changed")
    with manifest.open("a", encoding="utf-8") as f:
        f.write(f"{'a' * 64}  ../outside\n")
    assert {"invalid_path:../outside", "corrupt:train_0.parquet"} <= set(verify_sha256_manifest(tmp_path)[1])


def test_sealed_eval_rejects_bundled_smoke_cases(tmp_path):
    manifest = tmp_path / "tasks.jsonl"
    tasks = build_smoke_eval_manifest()
    raw = "\n".join(json.dumps(asdict(task)) for task in tasks).encode()
    manifest.write_bytes(raw)
    with pytest.raises(ValueError, match="digest"):
        load_sealed_manifest(manifest, "0" * 64)
    with pytest.raises(ValueError, match="bundled-smoke"):
        load_sealed_manifest(manifest, sha256(raw).hexdigest())


def test_predictions_cannot_silently_drop_or_duplicate_work(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    good = json.dumps({"task_id": "a", "response": "answer"}) + "\n"
    predictions.write_text(good, encoding="utf-8")
    assert load_predictions(predictions, {"a"}) == {"a": "answer"}
    with pytest.raises(ValueError, match="missing 1 predictions"):
        load_predictions(predictions, {"a", "b"})
    predictions.write_text(good * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_predictions(predictions, {"a"})


def test_retrieval_requires_exact_budget_and_separates_vram_estimate():
    stdout = (
        "[oath-runtime backend] vulkan: software\n"
        "[oath-runtime usage] prompt_tokens=252 completion_tokens=4 finish_reason=length\n"
        "[oath-runtime telemetry] mode=none | estimated_vram_mb=12.50 | "
        "cold_kv_payload_mb=0.12 | prefill_tok_s=10.0 | decode_tok_s=4.0\n"
        "[oath-runtime decoded_output (4 tokens)] OATH-XYZ\n"
    )
    result = parse_measurement(stdout, context=256, output_budget=4, mode="none", needle="OATH-XYZ")
    assert result.matched_needle and result.measured_peak_dedicated_vram_mb is None
    with pytest.raises(RuntimeError, match="expected exact budget"):
        parse_measurement(stdout, context=257, output_budget=4, mode="none", needle="OATH-XYZ")
