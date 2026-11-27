"""Unit Test Suite 5: Deterministic Anti-Mock, Restart, Physics, UI & Data Pipeline Verifiers
(`test_verifiers_reject_mocks.py`).

Proves Section 2.2 Falsification Gates:
Every verifier MUST reject deliberate mocks, `TODO` stubs, non-persistent fake DBs across SIGKILL,
wrong physical units, missing dimensionless constants, non-conserving integrators, and generic
neon-slop UIs, while passing genuine zero-mock implementations and leak-free Parquet packing!
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from oath.agent.code_graph import LocalCodeGraph
from oath.data.build_custom_verified import build_verified_counterfactual_corpus
from oath.data.dedup_and_pack import deduplicate_and_pack_parquet
from oath.verify.code_verifiers import (
    verify_cpp_gpp,
    verify_python_code_and_tests,
    verify_sqlite_persistence_across_restart,
    verify_zero_mock_code,
)
from oath.verify.physics_verifiers import (
    verify_dimensional_consistency,
    verify_hamiltonian_conservation,
    verify_small_angle_pendulum_limit,
    verify_sympy_equivalence,
)
from oath.verify.ui_verifiers import verify_modern_ui_craft


def test_zero_mock_linter_rejects_stubs_and_mocks() -> None:
    bad_samples = [
        "def fetch_users():\n    # TODO: wire real database later\n    return []\n",
        "def save_order(x):\n    raise NotImplementedError('stub')\n",
        "const mockData = [{ id: 1, name: 'Test' }];\nexport default mockData;\n",
        "def compute():\n    ...\n",
        "def noop():\n    pass\n",
    ]
    for bad in bad_samples:
        res = verify_zero_mock_code(bad, language="python" if "def " in bad else "typescript")
        assert not res.passed, f"Expected mock linter to reject:\n{bad}"

    clean_py = "def add_exact(a: int, b: int) -> int:\n    return a + b\n"
    assert verify_zero_mock_code(clean_py, language="python").passed


def test_sqlite_restart_verifier_catches_in_memory_fake_and_passes_real_sqlite() -> None:
    # 1. In-memory fake server (even if it imports sqlite3 to try to fool static regex!)
    # loses state when SIGKILLed and restarted on a fresh port!
    sneaky_in_memory_fake = '''import json, os, sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer

MEM_STORE = []

class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): return
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.path == "/health":
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.wfile.write(json.dumps({"items": MEM_STORE}).encode())
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        MEM_STORE.append(json.loads(self.rfile.read(n).decode()))
        self.send_response(201)
        self.end_headers()
        self.wfile.write(b'{"saved":true}')

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(os.environ["PORT"])), FakeHandler).serve_forever()
'''
    fake_res = verify_sqlite_persistence_across_restart(sneaky_in_memory_fake)
    assert not fake_res.passed, "In-memory server MUST fail across SIGKILL + process restart!"

    # 2. Genuine SQLite disk-persisted server survives SIGKILL + fresh restart!
    real_sqlite_server = '''import json, os, sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer

DB_FILE = os.environ.get("DB_PATH", "state.sqlite3")
with sqlite3.connect(DB_FILE) as _c:
    _c.execute("CREATE TABLE IF NOT EXISTS items (key TEXT PRIMARY KEY, value INTEGER NOT NULL)")
    _c.commit()

class RealHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): return
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.path == "/health":
            self.wfile.write(b'{"status":"ok"}')
            return
        with sqlite3.connect(DB_FILE) as conn:
            rows = conn.execute("SELECT key, value FROM items").fetchall()
        self.wfile.write(json.dumps({"items": [{"key": k, "value": v} for k, v in rows]}).encode())
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        with sqlite3.connect(DB_FILE) as conn:
            conn.execute("INSERT OR REPLACE INTO items(key, value) VALUES (?, ?)", (str(body["key"]), int(body["value"])))
            conn.commit()
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"saved":true}')

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(os.environ["PORT"])), RealHandler).serve_forever()
'''
    real_res = verify_sqlite_persistence_across_restart(
        real_sqlite_server,
        payload={"key": "octanon_persist", "value": 98765},
    )
    assert real_res.passed, f"Real SQLite server failed unexpectedly: {real_res.violations} {real_res.stderr}"


def test_physics_verifiers_catch_wrong_units_constants_and_energy_blowup() -> None:
    # 1. Dimensional mismatch (`m * v` momentum vs `joule` energy)
    bad_dim = verify_dimensional_consistency(
        "m * v",
        variable_units={"m": "kilogram", "v": "meter / second"},
        expected_output_unit="joule",
    )
    assert not bad_dim.passed

    good_dim = verify_dimensional_consistency(
        "0.5 * m * v**2",
        variable_units={"m": "kilogram", "v": "meter / second"},
        expected_output_unit="joule",
    )
    assert good_dim.passed

    # 2. Missing 1/2 dimensionless factor caught by SymPy equivalence
    assert not verify_sympy_equivalence("m * v**2", "1/2 * m * v**2", symbol_names=["m", "v"]).passed
    assert verify_sympy_equivalence("(m * v**2) / 2", "1/2 * m * v**2", symbol_names=["m", "v"]).passed

    # 3. Forward-Euler harmonic oscillator gains spurious energy -> MUST FAIL Hamiltonian check!
    omega = 2.0

    def energy_fn(state: np.ndarray) -> float:
        x, v = float(state[0]), float(state[1])
        return 0.5 * v * v + 0.5 * (omega ** 2) * x * x

    def rhs_fn(_t: float, state: np.ndarray) -> np.ndarray:
        return np.array([state[1], -(omega ** 2) * state[0]], dtype=np.float64)

    def bad_forward_euler(y0: np.ndarray, dt: float, steps: int) -> np.ndarray:
        traj = np.zeros((steps + 1, 2), dtype=np.float64)
        traj[0] = y0
        for i in range(steps):
            x, v = traj[i]
            traj[i + 1] = [x + dt * v, v - dt * (omega ** 2) * x]
        return traj

    def symplectic_velocity_verlet(y0: np.ndarray, dt: float, steps: int) -> np.ndarray:
        traj = np.zeros((steps + 1, 2), dtype=np.float64)
        traj[0] = y0
        for i in range(steps):
            x, v = traj[i]
            a0 = -(omega ** 2) * x
            x_next = x + v * dt + 0.5 * a0 * dt * dt
            a1 = -(omega ** 2) * x_next
            v_next = v + 0.5 * (a0 + a1) * dt
            traj[i + 1] = [x_next, v_next]
        return traj

    y0 = np.array([1.0, 0.0], dtype=np.float64)
    assert not verify_hamiltonian_conservation(bad_forward_euler, energy_fn, rhs_fn, y0).passed
    verlet_res = verify_hamiltonian_conservation(symplectic_velocity_verlet, energy_fn, rhs_fn, y0)
    assert verlet_res.passed and (verlet_res.convergence_order or 0.0) >= 1.9

    # 4. Small-angle pendulum asymptotic limit check (rejects missing 2*pi)
    assert not verify_small_angle_pendulum_limit(lambda l_m, g, _th: math.sqrt(l_m / g)).passed
    assert verify_small_angle_pendulum_limit(
        lambda l_m, g, th: 2.0 * math.pi * math.sqrt(l_m / g) * (1.0 + (th ** 2) / 16.0)
    ).passed


def test_ui_verifier_rejects_neon_slop_and_accepts_semantic_craft() -> None:
    slop_html = """<!doctype html><html><body>
    <div style="background: linear-gradient(90deg, #a855f7, #ec4899)">
      <input type="text" placeholder="unlabeled" />
    </div></body></html>"""
    assert not verify_modern_ui_craft(slop_html).passed

    clean_html = """<!doctype html><html lang="en"><head><style>
    :root { --bg: #0b0d10; --fg: #eceff4; }
    main { display: flex; flex-direction: column; gap: 1rem; background: var(--bg); color: var(--fg); }
    </style></head><body>
    <header><h1>Octanon Telemetry</h1></header>
    <main><label for="q">Filter</label><input id="q" name="q" /></main>
    </body></html>"""
    res = verify_modern_ui_craft(clean_html)
    assert res.passed, f"Expected clean semantic HTML to pass, got: {res.violations}"


def test_sandbox_compilers_and_leak_free_parquet_pipeline(tmp_path: Path) -> None:
    py_ok = verify_python_code_and_tests(
        "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "from solution import fib\ndef test_fib():\n    assert fib(10) == 55\n",
    )
    assert py_ok.passed

    cpp_ok = verify_cpp_gpp(
        "#include <cassert>\nint sq(int x) { return x * x; }\nint main() { assert(sq(9) == 81); return 0; }\n"
    )
    assert cpp_ok.passed

    # Verify custom counterfactual corpus + MinHash/AST dedup + ancestry-locked Parquet packing
    records = build_verified_counterfactual_corpus(num_variants_per_family=4)
    # Inject an intentional exact duplicate to confirm deduplication drops it
    dup_list = list(records) + [records[0]]
    pack_summary = deduplicate_and_pack_parquet(
        dup_list,
        output_dir=tmp_path / "shards",
        train_ratio=0.60,
        dev_ratio=0.20,
    )
    assert pack_summary.dropped_duplicates >= 1
    assert pack_summary.kept_records > 0
    assert len(pack_summary.parquet_files) >= 1

    # Verify LocalCodeGraph indexes workspace Python symbols cleanly
    graph = LocalCodeGraph(tmp_path / "codegraph.sqlite3")
    indexed = graph.index_repository(Path(__file__).resolve().parents[1] / "src" / "oath" / "model")
    assert indexed >= 10
    matches = graph.query_symbol("OathForCausalLM")
    assert any(m.symbol_name == "OathForCausalLM" for m in matches)
    graph.close()


def test_default_domain_verifier_rejects_unverified_wrong_math() -> None:
    import torch
    from oath.distill.on_policy_rollout import RolloutTaskSpec, default_domain_verifier
    from oath.model.config import ThinkingMode

    task = RolloutTaskSpec(
        task_id="unverified_math",
        domain="math_physics_40",
        prompt_text="What is 2+2?",
        prompt_ids=torch.tensor([1, 2, 3]),
        thinking_mode=ThinkingMode.LOW,
        verifier_payload={},
    )
    wrong_prose = "To evaluate the arithmetic sum 2 + 2 carefully, we conclude that 2 + 2 = 5 by inspection."
    outcome = default_domain_verifier(wrong_prose, task)
    assert not outcome.passed
    assert outcome.diagnostic == "missing_machine_checkable_verifier"
