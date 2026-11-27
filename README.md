# `Oath 1.o` — Octanon Labs

**Full-Depth Spatial-to-Temporal Extraction + Contractive Manifold-Constrained Latent Loops (`ContractiveMHCLoop`) on AMD MI355X (ROCm) -> 4 GB Intel Arc A530M Local Runtime**

License: **Apache-2.0**

---

## 1. Architecture Summary

`Oath 1.o` (`oath-1o`) transforms the text-only backbone of `Qwen/Qwen3.5-4B` (~3.5B text parameters across 32 hybrid layers: `8 × [3 × Gated DeltaNet -> 1 × Gated Attention]`, hidden width `2560`, vocab `248,320`, native Multi-Token Prediction head) into a recurrent latent reasoning model:

- **Physical Zone Partition:**
  - **Prelude (`layers[0:8]`):** Syntactic/AST parsing, symbol & unit extraction.
  - **Recurrent Reasoning Core (`layers[8:24]`):** Unrolled $t \in \{1, \dots, T\}$ ($T \le 4$) over $S = 4$ residual streams mixed via $K = 10$ log-domain **Sinkhorn-Knopp Birkhoff projections** ($M_t \in \mathcal{B}_4$, $\|M_t\|_2 \le 1$) and an input-anchored contractive update:
    $$H^{(t)} = (1 - \beta_t)\,\big(M_t H^{(t-1)}\big) + \beta_t\,H^{(0)} + \alpha_t \odot \text{RMSNorm}\big(w_{\text{write}, t} \otimes y_t\big)$$
  - **Coda (`layers[24:32]` + `norm` + tied `lm_head` + `mtp`):** Final synthesis and 2-token speculative self-drafting.
- **Causal Post-Loop State Commit Invariant:** Inside latent steps $t = 1 \dots T$, Gated DeltaNet and Gated Attention layers read frozen committed states $0 \dots n-1$ without mutating persistent caches; state is committed **exactly once** upon loop exit.
- **Exact 3 Thinking Modes:**
  - `none` (`<|think_mode:none|>`): Fixed $T = 1$, $0$ explicit `<think>` tokens.
  - `low` (`<|think_mode:low|>`): Embedded latent $T = 2$ ($\epsilon = 0.08$) + compact $\le 384$-token micro-plan.
  - `high` (`<|think_mode:high|>`): Adaptive latent $T \in [2, 4]$ ($\epsilon = 0.03$) + verified derivations/code up to `131,072` output tokens across `524,288` (`512K`) YaRN context.

---

## 2. $0 Off-Node Verification & Local Build Quickstart

### 2.1 Install Python Package & Run All 5 Mandatory Unit Test Suites
```bash
pip install -e ".[dev]"
pytest -v
```

### 2.2 Build CustomVerified Seed Corpus & Export Step-0 `.oath` / GGUF Fixtures
```bash
oath memory-budget
oath build-verified-shards --output-dir ./shards/verified_smoke --variants 6
oath export-fixture --output-dir ./artifacts/fixture_export --quant q4_k_m
oath smoke-train --output-dir ./artifacts/smoke_pipeline
```

### 2.3 Compile & Test `oath-runtime` (C++20 / Vulkan)
**Linux / WSL2:**
```bash
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build --parallel
./runtime/build/oath_runtime_tests ./artifacts/fixture_export/oath-1o-q4_k_m.oath
```

**Windows 11 Lenovo LOQ (`Intel Core i5-12450HX`, `16 GB RAM`, `Intel Arc A530M 4 GB`):**
```powershell
powershell -ExecutionPolicy Bypass -File .\runtime\scripts\run_loq_arc.ps1 `
  -ModelPath .\artifacts\oath-1o-q4_k_m.oath `
  -ThinkingMode low `
  -CtxSize 524288 `
  -MaxTokens 131072 `
  -MtpDraft 2 `
  -Port 8081
```

---

## 3. AMD MI355X (8 × 288 GB = 2,304 GB HBM3e) Execution Ledger

| Resource | Rate | Working Ceiling | Safety Buffer |
|---|---|---|---|
| National Compute `8 × MI355X` Whole Node | `$24.00 / hr` (`$3.00 / GPU-hr`) | **3.5 hours = `$84.00`** | **`$16.00` untouched** (from `$100.00` credit) |

**Do not lease from this snapshot on the strength of fixture tests.** Eight-rank ROCm, real-weight throughput, verified corpus coverage, a disposable Stage 2 verifier boundary, and Windows Arc A530M measurements are separate acceptance gates. The current runtime pages KV in host memory and reports a memory estimate, not measured dedicated VRAM. Speculative drafts are checked serially; no batched MTP speedup has been demonstrated.

- The eight-rank `scripts/preflight_mi355x.sh` probe is for an already approved MI355X session. It tests a small BF16 model and RCCL, not full-size throughput. An external provider-side timeout or alarm and manual confirmation of the lease ending are still required.
- Production training requires explicit acknowledgement, prepacked train and dev shards covered by `SHA256SUMS`, a verified off-node rsync destination, and OS-level isolation for generated code. A stripped subprocess environment is not isolation. Do not supply the isolation acknowledgement unless a separate security boundary is actually in place.
- `eval/benchmark_loq.py` runs exact-budget synthetic code retrieval probes. The checked-in evaluation prompts are smoke fixtures; shipping evaluation requires a separately sealed private manifest and five prediction files. A manifest hash is not a leakage audit.
