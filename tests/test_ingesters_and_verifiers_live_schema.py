"""Regression Test Suite 6: Real HuggingFace Dataset Schemas & Counterfactual Verifier Payloads.

Validates:
1. `ronantakizawa/webui` columnar dict-of-lists `bboxes` serialization & legacy Angular/button rejection.
2. `3DCodeFactory/3DCodeFactory` multi-turn OpenAI `messages` + `tool_calls` extraction (`spec_to_scene` & `error_to_diff`).
3. `nvidia/OpenCodeReasoning-2` `question == '-'` specification recovery + `r1_generation` `<think>` trace retention.
4. `nvidia/OpenScienceReasoning-2` non-physics (vaccine/biology) rejection vs genuine physics retention.
5. `build_verified_counterfactual_corpus` structural diversity across MinHash/AST deduplication and 100% `verifier_payload_json` coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

from oath.data.build_custom_verified import build_verified_counterfactual_corpus
from oath.data.dedup_and_pack import deduplicate_and_pack_parquet
from oath.data.ingest_3dcodefactory import extract_3dcodefactory_records
from oath.data.ingest_nvidia_stem import (
    filter_open_code_reasoning_row,
    filter_open_science_physics_row,
)
from oath.data.ingest_webui import filter_webui_row, serialize_dom_bbox_tree


def test_webui_columnar_bboxes_and_legacy_rejection() -> None:
    columnar_bboxes = {
        "tag": ["main", "header", "section"],
        "x": [0.0, 12.0, 12.0],
        "y": [0.0, 10.0, 90.0],
        "width": [1280.0, 1256.0, 1256.0],
        "height": [800.0, 64.0, 640.0],
        "text": ["", "Octanon Telemetry", "Active Metrics"],
    }
    tree_txt = serialize_dom_bbox_tree(columnar_bboxes)
    assert "<main> bbox=[x:0, y:0, w:1280, h:800]" in tree_txt
    assert "<header> bbox=[x:12, y:10, w:1256, h:64]" in tree_txt

    # Reject legacy Angular + isolated button snippet
    angular_btn_row = {
        "id": "w_bad_0",
        "framework": "angular",
        "css_framework": "tailwind",
        "component_type": "button",
        "bboxes": columnar_bboxes,
        "html": "<!doctype html><html><body><main style='display:flex'><button>Click</button></main></body></html>",
    }
    assert filter_webui_row(angular_btn_row) == []

    # Accept clean semantic modern full page
    modern_page_row = {
        "id": "w_good_1",
        "domain": "analytics",
        "framework": "react",
        "css_framework": "tailwind",
        "component_type": "page",
        "design_style": "editorial_dark",
        "bboxes": columnar_bboxes,
        "html": (
            "<!doctype html><html lang='en'><head><style>"
            "main { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; background: #0d1117; color: #e6edf3; }"
            "</style></head><body><header><h1>Octanon Node</h1></header>"
            "<main><section><label for='f1'>Window</label><input id='f1' name='w' /></section>"
            "<section><h2>Latency</h2><p>3.8 ms</p></section></main></body></html>"
        ),
    }
    recs = filter_webui_row(modern_page_row)
    assert len(recs) == 2
    assert {r.thinking_mode for r in recs} == {"none", "low"}
    assert recs[0].domain_bucket == "code_40"
    assert "<main> bbox=" in recs[0].prompt
    assert json.loads(recs[0].verifier_payload_json)["kind"] == "ui_craft"


def test_3dcodefactory_multiturn_tool_call_extraction() -> None:
    clean_scene_html = """<!doctype html>
<html lang="en">
<body>
<canvas id="scene"></canvas>
<script type="module">
import * as THREE from 'three';
const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('scene'), antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 200);
camera.position.set(3, 4, 6);
const mesh = new THREE.Mesh(new THREE.TorusKnotGeometry(1.0, 0.3, 96, 16), new THREE.MeshStandardMaterial({ metalness: 0.6, roughness: 0.25 }));
scene.add(mesh);
function animate() {
  requestAnimationFrame(animate);
  mesh.rotation.y += 0.01;
  renderer.render(scene, camera);
}
animate();
</script>
</body>
</html>"""
    broken_scene_html = clean_scene_html.replace("mesh.rotation.y += 0.01;", "mesh.rotaton_typo.y += 0.01;")

    live_like_row = {
        "task_id": "task_0042",
        "category": "architectural_geometry",
        "messages": [
            {"role": "system", "content": "You are an autonomous 3D WebGL engineering agent."},
            {
                "role": "user",
                "content": "Create a real-time interactive Three.js WebGL scene rendering a metallic torus-knot sculpture with perspective camera.",
            },
            {
                "role": "assistant",
                "content": "<think>Draft initial geometry and lighting setup.</think>",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "index.html", "content": broken_scene_html}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "TypeError: Cannot read properties of undefined (reading 'y') at index.html:17",
            },
            {
                "role": "assistant",
                "content": "<think>Fix `mesh.rotaton_typo` property access to `mesh.rotation.y` and re-verify render loop.</think>",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "index.html", "content": clean_scene_html}),
                        },
                    }
                ],
            },
        ],
    }
    recs = extract_3dcodefactory_records(live_like_row)
    templates = {r.template_id for r in recs}
    assert "3dcf_spec_to_scene" in templates
    assert "3dcf_error_to_diff" in templates
    assert all(r.domain_bucket == "scientific_3d_20" for r in recs)


def test_ocr2_redacted_question_and_openscience_physics_filter() -> None:
    ocr2_row = {
        "id": "ocr2_sample_99",
        "question_id": "q_99",
        "dataset": "code_contests",
        "question": "-",
        "judgement": "right",
        "pass_rate": "1.0",
        "qwq_critique": (
            "<think>\nThe problem asks us to compute the minimum number of operations to sort a permutation "
            "of length N (1 <= N <= 2e5) read from standard input and print the integer count.\n\n"
            "The cycle decomposition approach runs in O(N) time and O(N) auxiliary space.\n</think>\nLooks good."
        ),
        "r1_generation": (
            "<think>\nDecompose the permutation into disjoint cycles; each cycle of length k needs k - 1 swaps.\n</think>\n"
            "```python\nimport sys\n\ndef solve() -> None:\n    data = list(map(int, sys.stdin.read().split()))\n"
            "    if not data:\n        return\n    n = data[0]\n    arr = [x - 1 for x in data[1:n + 1]]\n"
            "    seen = [False] * n\n    swaps = 0\n    for i in range(n):\n        if not seen[i]:\n"
            "            cur = i\n            length = 0\n            while not seen[cur]:\n"
            "                seen[cur] = True\n                cur = arr[cur]\n                length += 1\n"
            "            swaps += length - 1\n    print(swaps)\n\nif __name__ == '__main__':\n    solve()\n```"
        ),
        "solution": "",
    }
    ocr_recs = filter_open_code_reasoning_row(ocr2_row, default_lang="python")
    assert len(ocr_recs) == 3
    high_rec = [r for r in ocr_recs if r.thinking_mode == "high"][0]
    assert "disjoint cycles" in high_rec.explicit_think
    assert "permutation" in high_rec.prompt

    # Biology/immunology row MUST be rejected by OpenScience physics filter
    vaccine_row = {
        "input": "Which vaccine adjuvant best activates dendritic TLR4 receptors to boost IgG antibody titers in mice?",
        "output": "<think>Consider monophosphoryl lipid A activating innate immunity cytokines.</think>\\boxed{MPLA}",
        "expected_answer": "MPLA",
    }
    assert filter_open_science_physics_row(vaccine_row) == []

    # Genuine analytical mechanics / electromagnetism row MUST pass
    physics_row = {
        "input": (
            "A relativistic charged particle of rest mass m and charge q enters a uniform magnetic field B "
            "perpendicular to its momentum p. Express the cyclotron gyroradius r_g in terms of p, q, and B."
        ),
        "output": (
            "<think>Equate relativistic Lorentz force magnitude q v B to dp/dt = v p / r_g, cancelling velocity v "
            "to obtain r_g = p / (q B).</think>\nThe relativistic gyroradius is $\\boxed{\\frac{p}{q B}}$."
        ),
        "expected_answer": "\\frac{p}{q B}",
    }
    phys_recs = filter_open_science_physics_row(physics_row)
    assert len(phys_recs) == 1
    assert all(r.domain_bucket == "math_physics_40" for r in phys_recs)


def test_custom_counterfactual_diversity_and_verifier_payloads(tmp_path: Path) -> None:
    records = build_verified_counterfactual_corpus(num_variants_per_family=12)
    assert all(r.verifier_payload_json not in ("", "{}") for r in records)
    summary = deduplicate_and_pack_parquet(records, output_dir=tmp_path / "packed")
    assert summary.kept_records >= 45
    assert set(summary.bucket_counts.keys()) == {"code_40", "math_physics_40", "scientific_3d_20"}


def test_modern_2026_ingesters_live_schemas() -> None:
    import json
    from oath.data.ingest_modern_2026 import (
        filter_kodcode_r1_row,
        filter_nemotron_math_v2_row,
        filter_nemotron_science_v2_row,
        filter_openthoughts3_row,
    )

    # 1. Nemotron-Math-v2 with SymPy expected_answer
    nm2_recs = filter_nemotron_math_v2_row(
        {
            "uuid": "nm2_001",
            "problem": "Compute the derivative of f(x) = x**3 + 2*x with respect to x.",
            "expected_answer": "3*x**2 + 2",
            "license": "cc-by-4.0",
            "messages": [
                {"role": "user", "content": "Compute the derivative of f(x) = x**3 + 2*x."},
                {"role": "assistant", "content": "<think>Apply power rule term by term.</think>The derivative is \\boxed{3*x**2 + 2}."},
            ],
        }
    )
    assert len(nm2_recs) == 2
    assert nm2_recs[0].verified_by == "nemotron_math_sympy_gate"

    # 2. Nemotron-SFT-Science-v2 rejects law, keeps physics
    assert filter_nemotron_science_v2_row(
        {
            "uuid": "law_001",
            "metadata": {"domain": "law"},
            "messages": [
                {"role": "user", "content": "Explain contract consideration under common law."},
                {"role": "assistant", "content": "Consideration requires a bargained-for exchange of legal value."},
            ],
        }
    ) == []
    phys_recs = filter_nemotron_science_v2_row(
        {
            "uuid": "phys_001",
            "metadata": {"domain": "classical_mechanics"},
            "messages": [
                {"role": "user", "content": "Find the kinetic energy of a 2 kg mass moving at 3 m/s."},
                {"role": "assistant", "content": "<think>Use KE = 0.5*m*v^2 = 0.5*2*3^2.</think>The kinetic energy is KE = 9 J."},
            ],
        }
    )
    assert len(phys_recs) == 2

    # 3. OpenThoughts3-1.2M
    ot3_recs = filter_openthoughts3_row(
        {
            "domain": "code",
            "conversations": [
                {"from": "human", "value": "Write a Python function to reverse a list in place."},
                {"from": "gpt", "value": "<think>Swap endpoints moving inward.</think>\n```python\ndef rev(xs):\n    xs.reverse()\n    return xs\n```"},
            ],
        }
    )
    assert len(ot3_recs) == 2 and ot3_recs[0].domain_bucket == "code_40"

    # 4. KodCode-V1-SFT-R1 rejects r1_correctness=False, keeps True with pytest payload
    assert filter_kodcode_r1_row({"r1_correctness": False, "question": "q", "r1_solution": "def f(): return 1", "test": "assert True"}) == []
    kc_recs = filter_kodcode_r1_row(
        {
            "question_id": "Leetcode_3_I",
            "question": "Return the maximum product of two distinct integers in nums.",
            "r1_correctness": True,
            "r1_solution": "def max_product(nums):\n    nums.sort()\n    return max(nums[0]*nums[1], nums[-1]*nums[-2])\n",
            "test": "from solution import max_product\ndef test_mp(): assert max_product([1, 5, 3, 7, 9]) == 63\n",
            "conversations": [{"from": "gpt", "value": "<think>Sort and check both ends for negatives.</think>"}],
        }
    )
    assert len(kc_recs) == 3
    assert json.loads(kc_recs[0].verifier_payload_json)["language"] == "python"
