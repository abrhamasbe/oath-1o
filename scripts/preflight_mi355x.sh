#!/usr/bin/env bash
set -euo pipefail

case "${1:-122b}" in
    122b|397b) teacher="${1:-122b}" ;;
    *) echo "Usage: $0 [122b|397b]" >&2; exit 2 ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${root}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

smoke_seconds="${STAGE0_ABORT_SECONDS:-885}"
if [[ ! "$smoke_seconds" =~ ^[1-9][0-9]{0,2}$ ]] || (( smoke_seconds > 885 )); then
    echo "Stage-0 probe timeout must be 1–885 seconds (leaving 15 seconds for forced shutdown)." >&2
    exit 2
fi

if [[ -n "$(find "$root" -maxdepth 3 \( -name '.env' -o -name '.env.*' -o -name '*.pem' -o -name 'id_rsa*' \) -print -quit)" ]]; then
    echo 'Potential credential file found. Do not transfer it to a shared node.' >&2
    exit 2
fi

if ! python3 -c 'import torch; assert torch.version.hip and torch.cuda.is_available(), "ROCm/HIP is required"; assert torch.cuda.device_count() == 8, "Exactly eight GPUs required"; assert all(torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] == "gfx950" for i in range(8)), "All eight GPUs must be gfx950"'; then
    echo 'Hardware/software preflight failed. If a Marshall lease is active, release it now.' >&2
    exit 2
fi

probe="$(mktemp -t oath-mi355x-probe.XXXXXXXX.py)"
trap 'rm -f -- "$probe"' EXIT
cat > "$probe" <<'PY'
import datetime
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from oath.distill.losses import masked_cross_entropy
from oath.model.config import OathConfig
from oath.model.oath_for_causal_lm import OathForCausalLM

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
try:
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    assert dist.get_world_size() == 8
    group_test = torch.tensor(rank + 1, device="cuda", dtype=torch.int64)
    dist.all_reduce(group_test)
    assert group_test.item() == 36, "Eight-rank RCCL all-reduce mismatch"
    cfg = OathConfig.tiny_fixture()
    model = OathForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    model = DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)
    ids = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
    output = model(input_ids=ids, thinking_mode="high", compute_mtp=True, mtp_target_ids=ids)
    loss = masked_cross_entropy(output.logits, ids)
    for logits in output.mtp_logits:
        loss = loss + 0.1 * masked_cross_entropy(logits, ids)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and torch.isfinite(loss).item() and all(torch.isfinite(g).all().item() for g in grads)
    dist.barrier()
    print(f"[rank {rank}] HIP {torch.version.hip}, {torch.cuda.get_device_name(rank)}: RCCL and finite BF16 backward passed", flush=True)
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
PY

if ! timeout --kill-after=15s "${smoke_seconds}s" python3 -m torch.distributed.run --standalone --nproc-per-node=8 "$probe"; then
    echo 'Eight-rank smoke test failed or timed out. Stop and release any active Marshall lease.' >&2
    exit 3
fi

printf 'Hardware smoke passed for %s. This did not load production weights, verify data, or certify a paid run.\n' "$teacher"
echo 'A process timeout does not end billing. Verify the provider session is ended in Marshall.'
