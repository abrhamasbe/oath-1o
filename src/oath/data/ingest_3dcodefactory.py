"""Streaming `.jsonl.zst` Ingester for `3DCodeFactory/3DCodeFactory` (`ingest_3dcodefactory.py`).

Per Section 2.1 & verified live HuggingFace `3DCodeFactory/3DCodeFactory` schema:
- NEVER downloads all 303 GB onto the GPU node; streams `.jsonl.zst` shards selectively off-node.
- Supports BOTH:
  (A) Live HuggingFace `3DCodeFactory` multi-turn Claude-Agent tool-call trajectories
      (`{'id': str, 'messages': list[dict], 'tools': list[dict]}` with `Write`, `Edit`, `Bash`,
      `<system-reminder>`, `reasoning_content`, and runtime/render `Traceback`/`Exit code 1` turns),
      replaying virtual file edits to reconstruct verified final Three.js / Blender code AND
      intermediate error-to-repair unified diffs!
  (B) Pre-extracted structured dicts (`prompt`, `final_code`, `turns`) for unit verification.
- Compresses raw ~1.09M-token trajectories into two high-signal supervised views:
  1. `(Spec -> Clean Final Verified 3D Three.js / Blender Code)`
  2. `(Broken Scene + Playwright/Visual/Blender Error -> Exact Minimal Unified Repair Diff)`
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any, BinaryIO, Iterator, Mapping

import zstandard as zstd

from oath.data.schemas import CuratedTrainingRecord
from oath.verify.code_verifiers import verify_zero_mock_code


_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
_SCENE_CODE_EXTS: tuple[str, ...] = (".py", ".tsx", ".ts", ".jsx", ".js", ".mjs", ".html")
_INFRA_SKIP_MARKERS: tuple[str, ...] = (
    "synthetic infrastructure fixture, never training data",
    "simplehttprequesthandler",
)
_BASH_HEREDOC_WRITE_RE = re.compile(
    r"cat\s+<<['\"]?([A-Za-z0-9_]+)['\"]?\s*>\s*([^\s;&|]+)\n(.*?)\n\1",
    re.DOTALL,
)


def stream_jsonl_zst(source: str | Path | BinaryIO) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a `.jsonl.zst` file or binary stream in constant RAM."""
    dctx = zstd.ZstdDecompressor()
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    stripped = line.strip()
                    if stripped:
                        yield json.loads(stripped)
    else:
        with dctx.stream_reader(source) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")
            for line in text_stream:
                stripped = line.strip()
                if stripped:
                    yield json.loads(stripped)


def compute_minimal_unified_diff(broken_code: str, verified_code: str, filename: str = "scene.js") -> str:
    """Produce an exact unified repair diff without restating unchanged 1,000-line scene boilerplate."""
    diff_lines = list(
        difflib.unified_diff(
            broken_code.splitlines(keepends=True),
            verified_code.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=3,
        )
    )
    return "".join(diff_lines).strip()


def _clean_user_spec(raw_content: Any) -> str:
    if isinstance(raw_content, list):
        parts = [
            str(item.get("text", ""))
            for item in raw_content
            if isinstance(item, Mapping) and item.get("type") == "text"
        ]
        text = "\n".join(parts)
    else:
        text = str(raw_content or "")
    text = _SYSTEM_REMINDER_RE.sub("", text).strip()
    return text


def _is_candidate_3d_source_file(path_str: str, content: str) -> bool:
    lower_path = path_str.lower()
    if not lower_path.endswith(_SCENE_CODE_EXTS):
        return False
    if any(skip in lower_path for skip in ("/tmp/", "node_modules/", "package-lock")):
        return False
    lower_body = content[:600].lower()
    if any(marker in lower_body for marker in _INFRA_SKIP_MARKERS):
        return False
    return True


def _reconstruct_from_agent_messages(
    messages: list[Any],
) -> tuple[str, str, str, str, str, str, str]:
    """Replay `Write`/`Edit`/`Bash` tool calls across `messages` to extract spec, final 3D code, & repair pair.

    Returns:
        (spec, engine, target_filename, final_code, reasoning_summary, broken_code, broken_error)
    """
    spec = ""
    extra_spec_doc = ""
    virtual_fs: dict[str, str] = {}
    pre_error_snapshot: dict[str, tuple[str, str]] = {}  # path -> (broken_content, diagnostic)
    last_written_path = ""
    reasoning_snippets: list[str] = []
    pending_read_paths: dict[str, str] = {}  # tool_call_id -> file_path

    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "")

        if role == "user" and not spec:
            cand_spec = _clean_user_spec(msg.get("content"))
            if len(cand_spec) >= 40:
                spec = cand_spec

        elif role == "assistant":
            rc = str(msg.get("reasoning_content") or "").strip()
            if rc and len(reasoning_snippets) < 3:
                reasoning_snippets.append(rc[:600])

            tcalls = msg.get("tool_calls") or []
            if isinstance(tcalls, list):
                for tc in tcalls:
                    if not isinstance(tc, Mapping):
                        continue
                    tc_id = str(tc.get("id") or "")
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    raw_args = fn_obj.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        continue
                    if not isinstance(args, Mapping):
                        continue

                    if fn_name in ("Read", "read_file"):
                        fp = str(args.get("file_path") or args.get("path") or "")
                        if fp.endswith("scene_spec.md") and tc_id:
                            pending_read_paths[tc_id] = fp

                    elif fn_name in ("Write", "write_file", "create_file"):
                        fp = str(args.get("file_path") or args.get("path") or "")
                        content = str(args.get("content") or args.get("file_text") or "")
                        if fp and content and _is_candidate_3d_source_file(fp, content):
                            virtual_fs[fp] = content
                            last_written_path = fp

                    elif fn_name in ("Edit", "edit_file", "str_replace_editor"):
                        fp = str(args.get("file_path") or args.get("path") or "")
                        old_s = str(args.get("old_string") or args.get("old_str") or "")
                        new_s = str(args.get("new_string") or args.get("new_str") or "")
                        rep_all = bool(args.get("replace_all", False))
                        if fp in virtual_fs and old_s and old_s in virtual_fs[fp]:
                            if rep_all:
                                virtual_fs[fp] = virtual_fs[fp].replace(old_s, new_s)
                            else:
                                virtual_fs[fp] = virtual_fs[fp].replace(old_s, new_s, 1)
                            last_written_path = fp

                    elif fn_name == "Bash":
                        cmd = str(args.get("command") or "")
                        for m in _BASH_HEREDOC_WRITE_RE.finditer(cmd):
                            fp = m.group(2).strip("'\"")
                            body = m.group(3)
                            if _is_candidate_3d_source_file(fp, body):
                                virtual_fs[fp] = body
                                last_written_path = fp

        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            raw_c = msg.get("content")
            if isinstance(raw_c, list):
                # Skip base64 rendered frame payloads
                text_items = [
                    str(it.get("text", ""))
                    for it in raw_c
                    if isinstance(it, Mapping) and it.get("type") == "text"
                ]
                tool_text = "\n".join(text_items).strip()
            else:
                tool_text = str(raw_c or "").strip()

            if tc_id in pending_read_paths and tool_text and "image_url" not in tool_text:
                extra_spec_doc = tool_text[:2500]
                continue

            if (
                last_written_path
                and last_written_path in virtual_fs
                and "image_url" not in tool_text
                and any(
                    err_tok in tool_text
                    for err_tok in ("Traceback (most recent call last)", "Exit code 1", "SyntaxError:", "TypeError:", "ReferenceError:", "Error:")
                )
            ):
                if last_written_path not in pre_error_snapshot:
                    pre_error_snapshot[last_written_path] = (
                        virtual_fs[last_written_path],
                        tool_text[:1200],
                    )

    if extra_spec_doc and len(spec) < 3000:
        spec = f"{spec}\n\nScene Specification Details:\n{extra_spec_doc}".strip()

    if not virtual_fs:
        return spec, "threejs", "scene.js", "", "", "", ""

    # Prefer primary 3D scene builder file (`scene`, `build`, `main`, `index`, `app`) over helper scripts
    def _rank_file(item: tuple[str, str]) -> tuple[int, int]:
        path_k, body_v = item
        name_l = Path(path_k).name.lower()
        has_3d_api = any(
            tok in body_v
            for tok in ("import bpy", "bpy.ops", "bpy.data", "THREE.", "from 'three'", 'from "three"', "WebGLRenderer", "PerspectiveCamera")
        )
        is_primary_name = any(w in name_l for w in ("scene", "build", "main", "index", "app", "render"))
        return (1 if has_3d_api else 0, (20000 if is_primary_name else 0) + min(len(body_v), 50000))

    best_path, final_code = max(virtual_fs.items(), key=_rank_file)
    lower_all = f"{spec[:1000]} {best_path} {final_code[:1000]}".lower()
    engine = "blender" if ("bpy" in final_code or ("blender" in lower_all and best_path.endswith(".py"))) else "threejs"

    broken_code = ""
    broken_err = ""
    if best_path in pre_error_snapshot:
        cand_b, cand_e = pre_error_snapshot[best_path]
        if cand_b != final_code:
            broken_code, broken_err = cand_b, cand_e
    else:
        for p_other, (cand_b, cand_e) in pre_error_snapshot.items():
            if p_other in virtual_fs and virtual_fs[p_other] != cand_b:
                # If repair happened on a companion asset/geometry module, allow diffing that exact file
                broken_code = cand_b
                broken_err = cand_e
                best_path = p_other
                final_code = virtual_fs[p_other]
                break

    reasoning_joined = "\n".join(reasoning_snippets).strip()
    return spec, engine, Path(best_path).name, final_code.strip(), reasoning_joined, broken_code, broken_err


def extract_3dcodefactory_records(trajectory: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Compress a verified 3DCodeFactory multi-turn trajectory into clean spec & repair tasks."""
    if not bool(trajectory.get("verified", True)):
        return []

    spec = str(trajectory.get("prompt") or trajectory.get("specification") or "").strip()
    turns = trajectory.get("turns") or []
    messages = trajectory.get("messages") or []
    final_code = str(trajectory.get("final_code") or "").strip()
    broken_code = ""
    broken_error = ""
    reasoning_hint = ""
    engine = str(trajectory.get("engine") or trajectory.get("environment") or "").lower()
    target_filename = ""

    if isinstance(turns, list) and turns and (spec or final_code):
        if not engine:
            engine = "threejs"
        if not final_code:
            for t in reversed(turns):
                if isinstance(t, Mapping) and t.get("code") and t.get("passed", False):
                    final_code = str(t["code"]).strip()
                    break
        for t in reversed(turns):
            if isinstance(t, Mapping) and t.get("code") and t.get("error"):
                cand_broken = str(t["code"]).strip()
                if cand_broken and cand_broken != final_code:
                    broken_code = cand_broken
                    broken_error = str(t["error"]).strip()
                    break
    elif isinstance(messages, list) and messages:
        (
            rec_spec,
            rec_engine,
            rec_fname,
            rec_final,
            rec_reason,
            rec_broken,
            rec_err,
        ) = _reconstruct_from_agent_messages(messages)
        spec = spec or rec_spec
        engine = engine or rec_engine
        target_filename = rec_fname
        final_code = final_code or rec_final
        reasoning_hint = rec_reason
        broken_code = rec_broken
        broken_error = rec_err

    if not engine:
        engine = "threejs"
    if engine not in ("threejs", "three.js", "blender", "bpy", "webgl"):
        return []

    if not spec or len(final_code) < 120 or len(final_code) > 96000:
        return []

    if target_filename.endswith(".py") or engine in ("blender", "bpy"):
        lang = "python"
        ext = "py"
    elif target_filename.endswith(".html") or final_code.lstrip().lower().startswith(("<!doctype", "<html")):
        lang = "html"
        ext = "html"
    else:
        lang = "tsx"
        ext = "tsx"

    if not verify_zero_mock_code(final_code, language=lang).passed:
        return []

    traj_id = str(
        trajectory.get("trajectory_id")
        or trajectory.get("id")
        or hashlib.sha256((spec[:512] + final_code[:512]).encode("utf-8")).hexdigest()[:16]
    )
    fname_clean = target_filename or f"scene.{ext}"
    v_payload = json.dumps({"language": lang})
    records: list[CuratedTrainingRecord] = []

    plan_3d = reasoning_hint[:900] if reasoning_hint else (
        f"1. Target 3D runtime: {engine}; establish right-handed coordinate frame, camera frustum, and lighting.\n"
        f"2. Construct procedural geometry/materials with explicit disposal and finite NaN-free transforms.\n"
        f"3. Ensure animation/physics step uses bounded dt clamping."
    )
    records.append(
        CuratedTrainingRecord(
            record_id=f"3dcf_{traj_id}_spec_high",
            domain_bucket="scientific_3d_20",
            source_dataset="3DCodeFactory/3DCodeFactory",
            source_repo=f"3dcodefactory:{traj_id}",
            problem_family_id=f"3dcf_family_{traj_id}",
            template_id="3dcf_spec_to_scene",
            license=str(trajectory.get("license") or "Apache-2.0"),
            thinking_mode="high",
            prompt=f"Build a complete, self-contained {engine} 3D module (`{fname_clean}`) satisfying:\n\n{spec[:6000]}",
            explicit_think=plan_3d,
            final_answer=f"```{ext}\n{final_code}\n```" if not final_code.startswith("```") else final_code,
            verified_by="3dcodefactory_verified_final",
            verifier_payload_json=v_payload,
        )
    )

    if broken_code and broken_error:
        patch = compute_minimal_unified_diff(broken_code, final_code, filename=fname_clean)
        if patch and len(patch) < len(final_code):
            repair_prompt = (
                f"Fix the following {engine} 3D scene defect using a minimal unified diff.\n\n"
                f"Specification:\n{spec[:3000]}\n\n"
                f"Runtime / Visual Diagnostic:\n{broken_error[:1200]}\n\n"
                f"Current Broken Source (`{fname_clean}`):\n```{ext}\n{broken_code}\n```"
            )
            repair_think = (
                f"Root cause from diagnostic: {broken_error.splitlines()[0][:200]}.\n"
                f"Compute minimal unified diff transforming broken scene to verified geometry/shader state."
            )
            records.append(
                CuratedTrainingRecord(
                    record_id=f"3dcf_{traj_id}_repair_low",
                    domain_bucket="scientific_3d_20",
                    source_dataset="3DCodeFactory/3DCodeFactory",
                    source_repo=f"3dcodefactory:{traj_id}",
                    problem_family_id=f"3dcf_family_{traj_id}",
                    template_id="3dcf_error_to_diff",
                    license=str(trajectory.get("license") or "Apache-2.0"),
                    thinking_mode="low",
                    prompt=repair_prompt,
                    explicit_think=repair_think,
                    final_answer=f"```diff\n{patch}\n```",
                    verified_by="3dcodefactory_verified_repair_diff",
                )
            )
    return records


def stream_3dcodefactory_from_hf(
    max_trajectories: int = 1800,
    hf_dataset: str = "3DCodeFactory/3DCodeFactory",
    max_wall_seconds: float = 120.0,
) -> Iterator[CuratedTrainingRecord]:
    """Stream `.jsonl.zst` shards over HTTP (or `datasets` streaming fallback) without downloading 303 GB."""
    import time
    import urllib.request
    from huggingface_hub import HfApi, hf_hub_url

    t_start = time.monotonic()
    kept_trajectories = 0
    try:
        api = HfApi()
        repo_files = api.list_repo_files(repo_id=hf_dataset, repo_type="dataset")
        zst_shards = sorted(f for f in repo_files if f.endswith(".jsonl.zst"))
    except Exception:
        zst_shards = []

    if zst_shards:
        for shard_rel in zst_shards:
            if (time.monotonic() - t_start) > max_wall_seconds:
                return
            url = hf_hub_url(repo_id=hf_dataset, filename=shard_rel, repo_type="dataset")
            try:
                with urllib.request.urlopen(url, timeout=45) as resp:
                    for traj in stream_jsonl_zst(resp):
                        if (time.monotonic() - t_start) > max_wall_seconds:
                            return
                        recs = extract_3dcodefactory_records(traj)
                        if recs:
                            kept_trajectories += 1
                            for r in recs:
                                yield r
                            if kept_trajectories >= max_trajectories:
                                return
            except Exception:
                continue
        return

    from datasets import load_dataset

    ds = load_dataset(hf_dataset, split="train", streaming=True)
    for traj in ds:
        recs = extract_3dcodefactory_records(traj)
        if recs:
            kept_trajectories += 1
            for r in recs:
                yield r
            if kept_trajectories >= max_trajectories:
                return
