# Oath 1.o: training-readiness audit

**Decision: proceed with off-node development. Do not start the paid MI355X run from this snapshot.**

This is real training software, not just a proposal: the CPU trainer changes weights, a quantized fixture loads in the native runner, and all 30 supplied Python tests passed here. But the code implements a different cache rule from the one you specified, can accept incorrect answers as verified, and does not establish the memory or performance claims on either target machine. Those are independent reasons not to spend the credit yet.

**What you would be training:** a text-only derivative of pretrained Qwen3.5-4B, using trainable low-rank adapters, a recurrent middle section, a halting head, and teacher-alignment bridges. This is distillation and fine-tuning, **not pretraining a new foundation model from scratch**. The ZIP contains source code and tests, not a trained Oath model, pretrained weights, or the production corpus.

## What was audited

- Replaced the starter working tree with the ZIP contents, preserving workspace Git metadata. Verified all **77 files** against their archived bytes after testing. ZIP SHA-256: `d1548c65d1ec4644ee068fdc7e09a4d9c2dd462d97e50f7310349270cc647b53`.
- Compared the supplied master plan to the production entry point, not just to the README or matching filenames. Traced model loading, forward/cache behavior, corpus-to-batch flow, teacher RPC, losses and optimization, rollout acceptance, QAT, export, runtime generation, evaluation and copy-back.
- Tests used a disposable Linux CPU environment, Python 3.13.17, PyTorch 2.15.0+cpu and GNU C++ 11.5.0. Read pinned public model metadata; **did not download large weights, start a lease, launch production training, or touch your compute account**. No implementation fixes were applied.

## Evidence from fresh runs

| Check | Observed result | What it proves |
|---|---|---|
| Python suite (`pytest`, source checkout) | **30 passed in 45.22 s** | The bundled fixture assertions pass. Not proof against an independent pretrained Qwen implementation. |
| `oath smoke-train` | Overfit loss **61.5836 → 7.7641**; four Stage 1 updates; two QAT losses **51.8226, 50.7356**; a checkpoint was selected and a `.oath` file written | A real, small optimization/export path works. It uses a synthetic teacher, top-32 targets, and group-32 QAT here, not the production teacher, top-128 and group-128. |
| Stage 2 inside that same smoke run | **0 accepted trajectories, 0 distilled steps** | The smoke command succeeds even when the verified-repair learning path contributes nothing. Not a prediction that real-weight rollouts will always fail. |
| BF16 CPU probe | Tiny LoRA-enabled high-mode forward with MTP and bridges, then backward on logits, completed | Some BF16 operations work; not a ROCm/distributed composite-loss test. |
| Offline seed-data CLI, 6 variants | **68** kept records; **43 train / 16 dev / 9 test**; all three Parquet checksums passed | Packing and integrity verification work. The 29 code / 18 math / 21 combined records are a seed fixture, not the full corpus or proof of its mix. |
| Linux release build + `oath_runtime_tests` on newly exported Q4 fixture | Built runtime and tests; Sinkhorn, KV, Vulkan dispatch and model generation checks passed. Vulkan device was **llvmpipe**. Fixture was **374,656 bytes**, 512 vocabulary entries. | Real native execution and binary loading, **not** Windows Arc, real tokenizer parity, or dedicated-VRAM measurement. |
| Source checks | All **46** Python files parsed; both shell scripts passed `bash -n`. Ruff F821 found missing `Any` at `distill/dataset.py:242,243,290`. | A real low-priority typing issue, not a demonstrated training crash: annotations are postponed. |

## Findings that change the go/no-go decision

### 1. Both training and inference commit the wrong latent iteration relative to your spec

**Reproduced.** Plan §1.3 requires each token to persist its **final halted iteration’s** DeltaNet/KV state. `src/oath/model/contractive_loop.py:231–236,292–309` saves the first iteration’s state, discards later ones, and returns the first as `committed_core_states`. `runtime/ggml_oath_ops.cpp:1429–1435,1544–1548` likewise captures only `step_idx == 0` and commits that buffer after the loop.

I supplied the loop with a core that marks its proposed cache by iteration. Four executed iterations produced markers `[1, 2, 3, 4]`; the committed marker was **`[1]`**, not `[4]`. The distinction is **which state** gets written, not **how many times** it gets written. Batched and incremental paths can agree while both implement the first-pass rule; that is why the green parity test does not settle this.

**Exit test:** compare against an independent, token-by-token final-state reference with deliberately distinct provisional states and mixed halting depths. Check the actual persisted KV and DeltaNet tensors as well as next-token logits, in Python and native inference. If you prefer first-pass memory for performance, document that as a deliberate architecture change *before* training.

### 2. “Verified” is not a uniform correctness guarantee

**Reproduced.** I passed `default_domain_verifier` a math task asking for `2+2`, with no machine-checkable payload. A sentence explicitly concluding **`2 + 2 = 5`** returned `passed=True, diagnostic='derivation_verified', score=0.0`. Acceptance checks `passed`, not score. `src/oath/distill/on_policy_rollout.py:160–176,248–262`: the fallback looks for sufficient text, an operator, and absence of stub markers. The generic code path checks syntax/anti-stub rules rather than task behavior. Real pytest, persistence and symbolic verifiers also exist; the problem is silently treating weaker checks as equivalent to them.

This is reachable from data ingestion, not just an artificial API misuse: `data/ingest_nvidia_stem.py:166–175,189–195` can retain an answer with `{}` verifier payload and an `open_math_sympy_gate` label even when no symbolic comparison ran. In the repair branch, `distill/on_policy_rollout.py:268ff` rebuilds the prompt from the task and diagnostic without the failed response itself; that is a retry, not necessarily a repair of a supplied artifact.

**Exit test:** records without an independent answer or executable acceptance test may be training text, but must not count as verified wins. Show one correct win, one wrong-but-well-formed rejection, and one failed candidate repaired and learned from end to end. Log checker type, accepted counts and optimizer updates.

### 3. The local weight budget is based on the wrong parameter count

**Checked without downloading weights.** The pinned official student config matches 32 layers, width 2,560, vocabulary 248,320, and tied embeddings. The pinned upstream safetensors index matches all **441** expected text/MTP parameter names, including **15 MTP tensors**, with no extra or missing names after stripping. This is good evidence the loader targets a real checkpoint; it does **not** compare tensor values or logits.

Instantiating the production configuration on PyTorch’s metadata-only device and counting unique parameters gave **4,326,350,848 text + MTP**, including **120,599,552 MTP**. Even excluding MTP that is **4,205,751,296**, not 3.4–3.6B. With the default teacher width and adapters, I counted **182,851,437 trainable parameters**, including **130,203,648 LoRA parameters**. The training mechanism is substantial.

Applying the exporter's actual tensor-type and padding rules (`export/merge_and_quantize.py:315–349`) to the bridge-free configured model yields **2,521,632,256 bytes** of aligned tensor payload alone, before GGUF metadata/tokenizer. This is a file-size calculation, **not** a VRAM measurement. The plan’s 2.10 GB weight assumption understates this implementation. It does **not** follow that 4 GB inference is impossible.

### 4. The long-context training path has a concrete memory problem, not merely an unmeasured speed claim

At the default per-rank batch of 2, sequence length 131,072 and vocabulary 248,320, a single dense FP32 full-vocabulary tensor is **242.5 GiB**. `teacher_server.py:162–169` computes dense logits, casts them to FP32, then applies full-vocabulary log-softmax *before* selecting 128 items. The FP32 input and result of that out-of-place operation alone require **485 GiB on the logits device** on this eager path, before model weights. The configured MI355X has 288 GB per GPU. Sharding transformer layers is not vocabulary sharding of this operation.

The student also produces full-vocabulary logits (`model/oath_for_causal_lm.py:414–426`), builds dense CE/KL intermediates (`distill/losses.py:45–60,85–86`), and materializes a quadratic boolean attention mask for the trainer’s 2-D padding mask (`model/layers.py:860–866`). These are shape-derived findings, **not** a fabricated GPU OOM trace. Short batches exercising the same source need not fail. Conversely, a run that never sees long records has not performed the requested calibration.

**Exit test:** chunk or otherwise bound logits/loss/mask memory, and measure peak allocated/reserved HBM at the actual batch size and lengths. The configured 5% long-context fraction is not enforced by `build_curriculum_batches`: it groups existing examples by length and mode; it cannot create or guarantee the long examples. Audit actual token-length and batch histograms.

### 5. The production corpus and external verifier boundary are prerequisites, not bundled deliverables

The production CLI checks a complete checksum manifest and requires train/dev Parquet files (`trainer_rocm.py:896–902`). The archive supplies neither production shards nor their manifest. Real streaming adapters and dedup/packing code are present, but `data/curate_40_40_20.py` balances **records before** deduplication/split assignment and returns the input unchanged for undersupplied buckets. It does not certify the final training mixture. Hashing a composite `(repo, family, template)` for non-custom records (`dedup_and_pack.py:123–141`) does not by itself guarantee a repo cannot occur in more than one split.

There is also a concrete provenance mismatch worth correcting before redistribution: `ingest_webui.py:245,264` defaults missing row licenses to `Apache-2.0`; the [upstream WebUI dataset card](https://huggingface.co/datasets/ronantakizawa/webui) advertised **MIT** at revision `71982976513a2d0faa88930dc57169b0d59b878b` when checked. That is a fallback mismatch, not an allegation about every row or its underlying website assets. Verify source-specific rights, attribution and sharing terms rather than inferring them from a successful download.

`verify/sandbox.py` supplies a temporary directory, limits, timeout and reduced environment, **not filesystem or network isolation**. `--confirm-isolated-verifier-host` is an operator attestation; the training code does not provision the boundary. The rollout pool uses local threads. Do not attest to isolation merely to unlock the command.

## Other integration and hardware gates

| Area | Implemented | Remaining gap / evidence required |
|---|---|---|
| Model and objective | Real hybrid layers, Sinkhorn routing, three depth policies, teacher hooks/top-k, Procrustes, CKA, masked CE, KL, ponder, MTP and QAT code. | Tiny baseline parity is not independent parity with pinned HF logits. The strict loader explicitly exempts missing `mtp.*` (`oath_for_causal_lm.py:173–195`); enforce completeness. A spectral bound on the mixing matrix alone does not prove the entire nonlinear loop is contractive. |
| Distributed teacher | Both pinned teacher configs resolved: 122B model, 48 layers/3,072 width; 397B option, 60/4,096. Real ROCm guards, DDP and packet transport are wired. `nccl` is PyTorch’s normal backend name for RCCL here. | The loader uses one `device_map="balanced"` model; the leader services student ranks sequentially (`teacher_server.py:219–225,276–308`). A YAML replica-mode label does not implement two independent FP8 mirrors or tensor parallelism. No eight-rank throughput, full-weight gradient or recovery evidence here. |
| Stage 0 / Stage 2 coordination | Production does overfit, calibration, profiling and teacher scoring. | Default batch size is 2; the overfit gate receives `train_batches[0]`, not an explicitly assembled eight-example batch (`trainer_rocm.py:839,1092–1106`). In Stage 2, a rank with no local rollout tasks returns before `all_gather_object` while nonempty peers enter it (`:501–502,517–535`): a conditional collective mismatch if task allocation is uneven enough to leave a rank empty. Not observed on hardware. |
| QAT and export | Grouped STE QAT, real binary export, bridge removal, LoRA merge and two output filenames. | The `q4_k_m` writer selects Q4_K/Q4_0/F32, not the usual mixed K-quant recipe. The static file removes mHC/MTP and folds a scalar gain into copied layers (`merge_and_quantize.py:497–524`); file existence is not stock-reader compatibility or numerical equivalence. Load it in the intended independent reader. |
| Laptop runtime | Native generation, Vulkan shader dispatch, cache paging, MTP acceptance checks and three latent loop modes exist. | The README acknowledges host-memory paging and estimated VRAM. Native prefill uses `none` for every prompt token except the last (`ggml_oath_ops.cpp:1743–1747`), unlike full-sequence training in the selected mode. Native emission checks EOS and total length, not the `none`/384-token explicit-thinking caps (`:1756–1783`). MTP verifies serially; no measured speedup. |
| Evaluation | Private manifest hash checking, category minimums, five prediction sets, paired comparisons and shipping thresholds exist. | Bundled 105 cases are explicitly smoke-only. `eval/benchmark_loq.py` uses synthetic retrieval, disables MTP, and sets measured peak VRAM to `None`. It cannot by itself establish the requested warm baseline, multi-file refactor quality, 512K usefulness, 131K output quality or model improvement. No final quality scores available. |
| Cost and recovery | Periodic checkpoint save, async rsync launch, final export sync/compare and manual release reminder exist. | Intermediate syncs are launched without waiting for their exit status (`trainer_rocm.py:686–690`); the final blocking sync covers `final_export`, not the whole run directory (`:1274–1298`). Verify the selected checkpoint, metrics, ledger and logs separately. The schedule ends at **215 minutes**, but the cap is **210**. Stage 2 checks its deadline after rollout collection; Stage 4 evaluates candidates before its remaining-time check. A Python guard is not a provider billing cutoff. |

## What to do before spending the credit

1. **Correct and prove the cache rule and verifier acceptance.** Keep the existing 30 tests and add the two counterexamples above. Add selected-mode Python/native prefill parity and explicit-thinking-limit checks.
2. **Prepare the actual training inputs off-node.** Pin source revisions and software versions, record attribution, hash the final shards, and audit post-dedup train ratios, source coverage, token lengths and ancestry overlap. Seal private evaluation prompts and answers before training. Keep private material off a public node.
3. **Prove real-model fidelity and local deployment.** Compare the stripped step-zero student with upstream Qwen on fixed token IDs. Verify all MTP tensors, tokenizer IDs, saved/reloaded logits, and both export readers. On the **Windows A530M**, collect independent peak dedicated VRAM, system RAM, exact context lengths, retrieval/refactor correctness, draft-on/off warm speed and the untouched-model baseline.
4. **Make the paid path bounded.** Fix dense long-context allocations, provision a genuinely isolated verifier worker, test uneven-rank coordination, and rehearse copy-back/restore. Fit the *entire* schedule, including exit and release, inside 210 minutes. Set an external cutoff independent of the trainer.
5. **Only after those off-node gates pass**, confirm eligibility and the live whole-node quote with Marshall. The screenshot shows **$100 credit**, eight MI355X per node, **$3/GPU-hour**, marked public-sector-only. At that displayed rate the arithmetic is **$24/node-hour; $84 for 3.5 hours**. It is not a reservation, eligibility confirmation or throughput benchmark. Under an explicitly approved lease, stop if the 15-minute real forward/backward gate fails, verify off-node copies, and confirm the lease actually ended.

**Bottom line:** the repository is worth continuing. It is ready for fixture-scale experiments today. It is **not** ready for the specified paid training run or for a claim that the resulting model will meet the laptop or quality targets. No audit can certify zero bugs; in this case there are already reproducible reasons not to proceed as-is.
