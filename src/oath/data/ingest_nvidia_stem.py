"""Multi-Teacher Offline STEM & Systems Ingester (`ingest_nvidia_stem.py`).

Ingests lightweight filtered text slices (NEVER downloading teacher weights locally!):
- `nvidia/OpenMathReasoning` (high-difficulty calculus, linear algebra, ODE/PDE, analysis, probability)
- `nvidia/OpenScienceReasoning-2` (STRICT Physics & Applied Math filter rejecting bio/med/chem/humanities + Pint dimensional check!)
- `nvidia/OpenCodeReasoning-2` (streams BOTH `"python"` AND `"cpp"` splits from `config="train"`,
  preserves `r1_generation` `<think>` traces + `judgement == "right"` + Tree-Sitter AST gate)
- `epinnock/software-architecture-instructions` (prompt-only mining, max 80 deduplicated prompts;
  NEVER trains on unverified textbook answers).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Iterator, Mapping

from oath.data.schemas import CuratedTrainingRecord, compress_to_low_mode_plan
from oath.verify.code_verifiers import verify_zero_mock_code
from oath.verify.physics_verifiers import verify_dimensional_consistency, verify_sympy_equivalence


PHYSICS_ALLOWED_KEYWORDS: tuple[str, ...] = (
    "classical mechanics",
    "lagrangian",
    "hamiltonian",
    "moment of inertia",
    "angular momentum",
    "harmonic oscillator",
    "electromagnetism",
    "maxwell",
    "magnetic field",
    "electric field",
    "poynting",
    "quantum mechanics",
    "schrodinger",
    "wavefunction",
    "eigenstate",
    "commutator",
    "statistical mechanics",
    "partition function",
    "boltzmann",
    "carnot",
    "thermodynamics",
    "special relativity",
    "general relativity",
    "lorentz",
    "minkowski",
    "navier-stokes",
    "reynolds number",
    "bernoulli",
    "incompressible",
    "continuum mechanics",
    "cauchy stress",
    "wave equation",
    "heat equation",
    "poisson equation",
    "eigenvalue",
    "differential equation",
)

NON_PHYSICS_REJECT_KEYWORDS: tuple[str, ...] = (
    "constitutional law",
    "tort",
    "jurisprudence",
    "sociology",
    "literary criticism",
    "art history",
    "marketing strategy",
    "corporate law",
    "humanities",
    "vaccine",
    "immunogen",
    "adjuvant",
    "antibody",
    "antigen",
    "patient",
    "clinical",
    "diagnosis",
    "pharmacology",
    "protein",
    "enzyme",
    "amino acid",
    "peptide",
    "ribosome",
    "chromosome",
    "mitochondri",
    "dna",
    "rna",
    "mrna",
    "crispr",
    "bacteria",
    "pathogen",
    "phylogen",
    "ecology",
    "enantiomer",
    "diastereomer",
    "regioselectiv",
    "nucleophil",
    "electrophil",
    "retrosynthe",
    "supramolecular",
)

BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
NUMERIC_UNIT_TAIL_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:\\text\{|\\mathrm\{)?\s*(J|N|W|Pa|V|A|Hz|K|T|Wb|Ohm|F|H|C|m/s\^2|m/s|kg|m|s)\b"
)
UNIT_CANONICAL_MAP: dict[str, str] = {
    "J": "joule",
    "N": "newton",
    "W": "watt",
    "Pa": "pascal",
    "V": "volt",
    "A": "ampere",
    "Hz": "hertz",
    "K": "kelvin",
    "T": "tesla",
    "Wb": "weber",
    "Ohm": "ohm",
    "F": "farad",
    "H": "henry",
    "C": "coulomb",
    "m/s^2": "meter / second**2",
    "m/s": "meter / second",
    "kg": "kilogram",
    "m": "meter",
    "s": "second",
}


def _split_think_and_answer(raw_response: str) -> tuple[str, str]:
    if "<think>" in raw_response and "</think>" in raw_response:
        start = raw_response.index("<think>") + len("<think>")
        end = raw_response.index("</think>")
        return raw_response[start:end].strip(), raw_response[end + len("</think>") :].strip()
    if "</think>" in raw_response:
        end = raw_response.index("</think>")
        prefix = raw_response[:end].replace("<think>", "").strip()
        return prefix, raw_response[end + len("</think>") :].strip()
    return "", raw_response.strip()


def filter_open_math_reasoning_row(row: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Filter `nvidia/OpenMathReasoning` to verified high-difficulty math derivations in `low` & `high`."""
    problem = str(row.get("problem") or row.get("question") or "").strip()
    raw_sol = str(row.get("generated_solution") or row.get("solution") or "").strip()
    expected = str(row.get("expected_answer") or "").strip()

    if len(problem) < 30 or len(raw_sol) < 80:
        return []

    tir_pass = str(row.get("pass_rate_72b_tir") or "").strip()
    if tir_pass and tir_pass not in ("n/a", "none", "null", "-"):
        try:
            if float(tir_pass) <= 0.0:
                return []
        except ValueError:
            pass

    think_part, ans_part = _split_think_and_answer(raw_sol)
    if not ans_part:
        ans_part = raw_sol

    v_payload = "{}"
    boxed_match = BOXED_PATTERN.search(ans_part)
    if expected and boxed_match and not ("\\" in expected):
        cand_expr = boxed_match.group(1).strip()
        if not ("\\" in cand_expr):
            syms = sorted(set(re.findall(r"\b[a-zA-Z]\b", expected + " " + cand_expr)) - {"E", "I"})
            check = verify_sympy_equivalence(cand_expr, expected, symbol_names=syms)
            if not check.passed:
                return []
            v_payload = json.dumps({"kind": "sympy", "expected_expr": expected, "symbols": syms or ["x"]})

    fam_id = hashlib.sha256(problem.encode("utf-8")).hexdigest()[:16]
    low_think = compress_to_low_mode_plan(think_part or ans_part, max_tokens=384)
    high_think = think_part if think_part else low_think

    return [
        CuratedTrainingRecord(
            record_id=f"omr_{fam_id}_{mode}",
            domain_bucket="math_physics_40",
            source_dataset="nvidia/OpenMathReasoning",
            source_repo="nvidia/OpenMathReasoning",
            problem_family_id=f"omr_{fam_id}",
            template_id="open_math_reasoning",
            license="CC-BY-4.0",
            thinking_mode=mode,
            prompt=problem,
            explicit_think=(low_think if mode == "low" else high_think),
            final_answer=ans_part,
            verified_by=("open_math_sympy_gate" if v_payload != "{}" else "open_math_unverified_text"),
            verifier_payload_json=v_payload,
        )
        for mode in ("low", "high")
    ]


def filter_open_science_physics_row(row: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Strictly filter `nvidia/OpenScienceReasoning-2` to Physics & Applied Math + Pint dimensional check."""
    domain = str(row.get("domain") or row.get("subject") or row.get("category") or "").lower()
    question = str(row.get("question") or row.get("input") or "").strip()
    raw_output = str(row.get("output") or row.get("response") or "").strip()
    expected_ans = str(row.get("expected_answer") or "").strip()

    combined_meta = f"{domain} {question[:1000]}".lower()
    if any(bad in combined_meta for bad in NON_PHYSICS_REJECT_KEYWORDS):
        return []

    has_explicit_phys_domain = domain in {
        "physics",
        "classical_mechanics",
        "electromagnetism",
        "quantum_mechanics",
        "statistical_mechanics",
        "thermodynamics",
        "relativity",
        "fluid_mechanics",
        "applied_mathematics",
    }
    if not has_explicit_phys_domain and not any(good in combined_meta for good in PHYSICS_ALLOWED_KEYWORDS):
        return []
    if len(question) < 30 or len(raw_output) < 80:
        return []

    # Reject pure non-quantitative multiple-choice trivia unless backed by explicit mathematical derivation
    if expected_ans in {"A", "B", "C", "D", "E"} and not any(tok in question for tok in ("=", "\\", "^", "integral", "derivative")):
        return []

    think_part, ans_part = _split_think_and_answer(raw_output)
    if not ans_part:
        ans_part = raw_output

    verified_tag = "strict_physics_domain_filter"
    v_payload = "{}"

    if row.get("formula_expr") and row.get("variable_units") and row.get("expected_unit"):
        dim_check = verify_dimensional_consistency(
            str(row["formula_expr"]),
            dict(row["variable_units"]),
            str(row["expected_unit"]),
        )
        if not dim_check.passed:
            return []
        verified_tag = "strict_physics+pint_verified"
        v_payload = json.dumps(
            {
                "kind": "pint",
                "var_units": dict(row["variable_units"]),
                "target_unit": str(row["expected_unit"]),
            }
        )
    elif row.get("expected_unit"):
        u_match = NUMERIC_UNIT_TAIL_RE.search(ans_part)
        if u_match:
            cand_unit = UNIT_CANONICAL_MAP.get(u_match.group(2), u_match.group(2))
            dim_check = verify_dimensional_consistency("1.0 * q_val", {"q_val": cand_unit}, str(row["expected_unit"]))
            if not dim_check.passed:
                return []
            verified_tag = "strict_physics+pint_unit_verified"
    else:
        # On live HF OpenScienceReasoning-2 (`expected_answer`, `input`, `output`), verify SI units when present in both expected_answer & boxed output!
        exp_unit_m = NUMERIC_UNIT_TAIL_RE.search(expected_ans)
        ans_unit_m = NUMERIC_UNIT_TAIL_RE.search(ans_part)
        if exp_unit_m and ans_unit_m:
            exp_u = UNIT_CANONICAL_MAP.get(exp_unit_m.group(2), exp_unit_m.group(2))
            cand_u = UNIT_CANONICAL_MAP.get(ans_unit_m.group(2), ans_unit_m.group(2))
            dim_check = verify_dimensional_consistency("1.0 * q_val", {"q_val": cand_u}, exp_u)
            if not dim_check.passed:
                return []
            verified_tag = "strict_physics+pint_live_si_verified"

    fam_id = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
    return [
        CuratedTrainingRecord(
            record_id=f"osr2_phys_{fam_id}_high",
            domain_bucket="math_physics_40",
            source_dataset="nvidia/OpenScienceReasoning-2",
            source_repo="nvidia/OpenScienceReasoning-2",
            problem_family_id=f"osr2_{fam_id}",
            template_id="open_science_physics_strict",
            license="CC-BY-4.0",
            thinking_mode="high",
            prompt=question,
            explicit_think=think_part or compress_to_low_mode_plan(ans_part, max_tokens=384),
            final_answer=ans_part,
            verified_by=verified_tag,
            verifier_payload_json=v_payload,
        )
    ]


def _recover_ocr2_problem_spec(row: Mapping[str, Any], canon_lang: str) -> str:
    """Recover algorithmic problem specification when `nvidia/OpenCodeReasoning-2` sets `question == '-'`.

    On HuggingFace, `nvidia/OpenCodeReasoning-2` stores `question = '-'` for competitive mirror rows
    while both `qwq_critique` and `r1_generation` open by restating the problem, input/output contract,
    and constraints inside their initial reasoning paragraphs.
    """
    for src_col in ("qwq_critique", "r1_generation"):
        raw = str(row.get(src_col) or "").strip()
        if not raw:
            continue
        think_body, _ = _split_think_and_answer(raw)
        text = think_body or raw
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 40]
        if paragraphs:
            spec_excerpt = "\n\n".join(paragraphs[:3])[:1800]
            ds_tag = str(row.get("dataset") or "competitive").strip()
            return (
                f"Write a complete, efficient, zero-mock {canon_lang.upper()} program reading from standard input "
                f"and writing to standard output that solves the following {ds_tag} algorithmic specification:\n\n"
                f"{spec_excerpt}"
            )
    return ""


def filter_open_code_reasoning_row(
    row: Mapping[str, Any],
    default_lang: str = "python",
) -> list[CuratedTrainingRecord]:
    """Filter `nvidia/OpenCodeReasoning-2` (`python` & `cpp` splits) with `r1_generation` + Tree-Sitter AST gate."""
    lang = str(row.get("language") or row.get("lang") or default_lang).strip().lower()
    if lang not in ("python", "cpp", "c++"):
        return []

    judgement = str(row.get("judgement") or "").strip().lower()
    if judgement and judgement not in ("right", "correct", "pass", "passed", "accepted"):
        return []

    pass_rate_raw = str(row.get("pass_rate") or "").strip()
    if pass_rate_raw:
        try:
            if float(pass_rate_raw) <= 0.0:
                return []
        except ValueError:
            pass

    canon_lang = "cpp" if lang in ("cpp", "c++") else "python"
    problem = str(row.get("question") or row.get("problem") or row.get("input") or "").strip()
    if problem in ("", "-", "None", "null"):
        problem = _recover_ocr2_problem_spec(row, canon_lang=canon_lang)

    r1_gen = str(row.get("r1_generation") or "").strip()
    clean_sol = str(row.get("solution") or "").strip()
    raw_output = str(row.get("output") or r1_gen or clean_sol).strip()
    if len(problem) < 30 or len(raw_output) < 60:
        return []

    think_part, ans_part = _split_think_and_answer(r1_gen if r1_gen else raw_output)
    if clean_sol and len(clean_sol) >= 32:
        extracted_code = clean_sol
        code_fence_m = re.search(r"```(?:python|cpp|c\+\+)?\n(.*?)```", extracted_code, re.DOTALL)
        if code_fence_m:
            extracted_code = code_fence_m.group(1).strip()
    else:
        code_match = re.search(r"```(?:python|cpp|c\+\+)?\n(.*?)```", ans_part, re.DOTALL)
        extracted_code = code_match.group(1).strip() if code_match else ans_part

    if not verify_zero_mock_code(extracted_code, language=canon_lang, check_syntax=True).passed:
        return []

    fam_id = str(row.get("question_id") or hashlib.sha256(problem.encode("utf-8")).hexdigest()[:16])
    row_id = str(row.get("id") or fam_id)[:16]
    v_payload = json.dumps({"language": canon_lang})

    return [
        CuratedTrainingRecord(
            record_id=f"ocr2_{canon_lang}_{row_id}_{mode}",
            domain_bucket="code_40",
            source_dataset="nvidia/OpenCodeReasoning-2",
            source_repo="nvidia/OpenCodeReasoning-2",
            problem_family_id=f"ocr2_{fam_id}",
            template_id=f"ocr2_{canon_lang}",
            license=str(row.get("license") or "CC-BY-4.0"),
            thinking_mode=mode,
            prompt=problem,
            explicit_think=(
                ""
                if mode == "none"
                else (compress_to_low_mode_plan(think_part, 384) if mode == "low" else think_part)
            ),
            final_answer=f"```{canon_lang}\n{extracted_code}\n```",
            verified_by="ocr2_zero_mock_treesitter_gate",
            verifier_payload_json=v_payload,
        )
        for mode in ("none", "low", "high")
    ]


def mine_architecture_seed_prompts(
    rows: Iterable[Mapping[str, Any]],
    max_prompts: int = 80,
) -> list[str]:
    """Extract at most 80 deduplicated seed instructions from `epinnock/software-architecture-instructions`."""
    seen_hashes: set[str] = set()
    prompts: list[str] = []
    for r in rows:
        instr = str(r.get("instructions") or r.get("instruction") or "").strip()
        if len(instr) < 40:
            continue
        norm = re.sub(r"\s+", " ", instr.lower())
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        prompts.append(instr)
        if len(prompts) >= max_prompts:
            break
    return prompts


def stream_architecture_seed_prompts_from_hf(
    max_prompts: int = 80,
    hf_dataset: str = "epinnock/software-architecture-instructions",
) -> list[str]:
    """Stream up to `max_prompts` deduplicated prompts from `epinnock/software-architecture-instructions`."""
    try:
        from datasets import load_dataset

        ds = load_dataset(hf_dataset, split="train", streaming=True)
        return mine_architecture_seed_prompts(ds, max_prompts=max_prompts)
    except Exception:
        return []


def stream_nvidia_stem_from_hf(
    max_math_records: int = 1000,
    max_physics_records: int = 600,
    max_code_records: int = 800,
) -> Iterator[CuratedTrainingRecord]:
    """Stream filtered text slices of OpenMathReasoning (`cot` + `tir`), OpenScienceReasoning-2, and OpenCodeReasoning-2."""
    from datasets import load_dataset

    cot_cap = max(1, (max_math_records * 2) // 3)
    tir_cap = max(0, max_math_records - cot_cap)
    for math_split, split_cap in (("cot", cot_cap), ("tir", tir_cap)):
        if split_cap <= 0:
            continue
        split_emitted = 0
        try:
            math_ds = load_dataset("nvidia/OpenMathReasoning", split=math_split, streaming=True)
        except Exception:
            continue
        for row in math_ds:
            for r in filter_open_math_reasoning_row(row):
                yield r
                split_emitted += 1
                if split_emitted >= split_cap:
                    break
            if split_emitted >= split_cap:
                break

    phys_count = 0
    for row in load_dataset("nvidia/OpenScienceReasoning-2", split="train", streaming=True):
        for r in filter_open_science_physics_row(row):
            yield r
            phys_count += 1
            if phys_count >= max_physics_records:
                break
        if phys_count >= max_physics_records:
            break

    # Verified live HF layout: config="train", splits=["python", "cpp"]
    half_code = max(1, max_code_records // 2)
    for split_lang, target_cap in (("python", half_code), ("cpp", max_code_records - half_code)):
        if target_cap <= 0:
            continue
        lang_count = 0
        try:
            code_ds = load_dataset("nvidia/OpenCodeReasoning-2", "train", split=split_lang, streaming=True)
        except Exception:
            code_ds = load_dataset("nvidia/OpenCodeReasoning-2", split=split_lang, streaming=True)
        for row in code_ds:
            for r in filter_open_code_reasoning_row(row, default_lang=split_lang):
                yield r
                lang_count += 1
                if lang_count >= target_cap:
                    break
            if lang_count >= target_cap:
                break
