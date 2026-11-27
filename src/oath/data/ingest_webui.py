"""`ronantakizawa/webui` Ingester (`ingest_webui.py`) with Spatial DOM BBox Tree Serialization.

Per Section 2.1 & verified live HuggingFace `ronantakizawa/webui` schema:
- Drops raw `image` / screenshot columns before decoding PIL images.
- Handles BOTH the live HuggingFace columnar struct-of-arrays `bboxes` schema
  (`{'tag': [...], 'x': [...], 'y': [...], 'width': [...], 'height': [...], 'parent_index': [...]}`)
  AND row-oriented list-of-dicts `bboxes` fixtures.
- Filters out legacy `angular`/`angularjs`/`bootstrap-3`/`bootstrap-4`/`jquery` rows AND isolated
  trivial widget rows (`component_type` in `{'button', 'icon', 'badge', 'spinner'}`).
- Combines `html` + `css` + `js` cleanly when stored in separate columns.
- Strictly locks `split == "test"` rows so they are reserved exclusively for held-out evaluation.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from oath.data.schemas import CuratedTrainingRecord
from oath.verify.code_verifiers import verify_zero_mock_code
from oath.verify.ui_verifiers import verify_modern_ui_craft


LEGACY_BANNED_TOKENS: tuple[str, ...] = (
    "ng-app",
    "ng-controller",
    "bootstrap.min.css",
    "col-xs-",
    "jquery-1.",
    "jquery-2.",
)

LEGACY_FRAMEWORKS: frozenset[str] = frozenset(
    {
        "angular",
        "angularjs",
        "angular-1",
        "backbone",
        "ember",
        "jquery",
        "jquery-ui",
        "bootstrap-3",
        "bootstrap-4",
        "bootstrap3",
        "bootstrap4",
    }
)

ISOLATED_TRIVIAL_COMPONENTS: frozenset[str] = frozenset(
    {
        "button",
        "icon",
        "badge",
        "spinner",
        "loader",
        "checkbox",
        "radio",
        "toggle",
        "tooltip",
    }
)


def _columnar_bboxes_to_nodes(col_map: Mapping[str, Any], max_nodes: int) -> list[dict[str, Any]]:
    tags = col_map.get("tag")
    xs = col_map.get("x")
    ys = col_map.get("y")
    ws = col_map.get("width", col_map.get("w"))
    hs = col_map.get("height", col_map.get("h"))
    if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes)):
        return []
    n = len(tags)
    classes = col_map.get("class")
    ids = col_map.get("id")
    parents = col_map.get("parent_index")

    out: list[dict[str, Any]] = []
    for i in range(min(n, max_nodes * 3)):
        w_val = ws[i] if isinstance(ws, Sequence) and i < len(ws) else 0
        h_val = hs[i] if isinstance(hs, Sequence) and i < len(hs) else 0
        x_val = xs[i] if isinstance(xs, Sequence) and i < len(xs) else 0
        y_val = ys[i] if isinstance(ys, Sequence) and i < len(ys) else 0
        cls_val = classes[i] if isinstance(classes, Sequence) and i < len(classes) else ""
        id_val = ids[i] if isinstance(ids, Sequence) and i < len(ids) else ""
        par_val = parents[i] if isinstance(parents, Sequence) and i < len(parents) else -1
        out.append(
            {
                "tag": tags[i],
                "x": x_val,
                "y": y_val,
                "width": w_val,
                "height": h_val,
                "class": cls_val,
                "id": id_val,
                "parent_index": par_val,
            }
        )
        if len(out) >= max_nodes:
            break
    return out


def serialize_dom_bbox_tree(bboxes: Any, max_nodes: int = 48) -> str:
    """Convert `ronantakizawa/webui` columnar or row-wise `bboxes` into a compact spatial layout spec."""
    if isinstance(bboxes, str):
        try:
            bboxes = json.loads(bboxes)
        except Exception:
            return ""

    nodes: list[Any]
    if isinstance(bboxes, Mapping):
        if isinstance(bboxes.get("tag"), list) or isinstance(bboxes.get("width"), list):
            nodes = _columnar_bboxes_to_nodes(bboxes, max_nodes=max_nodes)
        elif isinstance(bboxes.get("nodes"), list):
            nodes = bboxes["nodes"]
        elif isinstance(bboxes.get("elements"), list):
            nodes = bboxes["elements"]
        else:
            nodes = [bboxes]
    elif isinstance(bboxes, list):
        nodes = bboxes
    else:
        return ""

    lines: list[str] = []
    for node in nodes:
        if len(lines) >= max_nodes:
            break
        if not isinstance(node, Mapping):
            continue
        raw_w = node.get("width", node.get("w", 0))
        raw_h = node.get("height", node.get("h", 0))
        raw_x = node.get("x", 0)
        raw_y = node.get("y", 0)
        if isinstance(raw_w, (list, dict)) or isinstance(raw_h, (list, dict)):
            continue
        try:
            x = int(round(float(raw_x or 0)))
            y = int(round(float(raw_y or 0)))
            w = int(round(float(raw_w or 0)))
            h = int(round(float(raw_h or 0)))
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        tag = str(node.get("tag") or node.get("type") or "div").strip().lower() or "div"
        role = str(node.get("role") or node.get("landmark") or "").strip()
        parent_idx = node.get("parent_index")
        depth_indent = "    " if isinstance(parent_idx, int) and parent_idx >= 0 else "  "
        role_suffix = f" role={role}" if role else ""
        lines.append(f"{depth_indent}- <{tag}> bbox=[x:{x}, y:{y}, w:{w}, h:{h}]{role_suffix}")
    return "\n".join(lines)


def _assemble_webui_code(row: Mapping[str, Any]) -> str:
    direct = str(row.get("code") or row.get("tsx") or "").strip()
    if direct:
        return direct
    html = str(row.get("html") or "").strip()
    css = str(row.get("css") or "").strip()
    js = str(row.get("js") or "").strip()
    if not html:
        return ""
    if css and "<style" not in html.lower():
        style_block = f"  <style>\n{css}\n  </style>\n"
        if "</head>" in html:
            html = html.replace("</head>", f"{style_block}</head>", 1)
        else:
            html = f"<style>\n{css}\n</style>\n{html}"
    if js and "<script" not in html.lower():
        script_block = f"  <script type=\"module\">\n{js}\n  </script>\n"
        if "</body>" in html:
            html = html.replace("</body>", f"{script_block}</body>", 1)
        else:
            html = f"{html}\n<script type=\"module\">\n{js}\n</script>"
    return html


def filter_webui_row(row: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Audit a single `ronantakizawa/webui` row (ignoring binary images) and emit verified records."""
    fw = str(row.get("framework") or "").strip().lower()
    css_fw = str(row.get("css_framework") or "").strip().lower()
    comp_type = str(row.get("component_type") or "").strip().lower()
    if fw in LEGACY_FRAMEWORKS or css_fw in LEGACY_FRAMEWORKS:
        return []
    if comp_type in ISOLATED_TRIVIAL_COMPONENTS:
        return []

    elem_cnt = row.get("element_count")
    if isinstance(elem_cnt, (int, float)) and int(elem_cnt) < 6:
        return []

    code = _assemble_webui_code(row)
    if len(code) < 180:
        return []

    lowered = code.lower()
    if any(legacy in lowered for legacy in LEGACY_BANNED_TOKENS):
        return []

    lang = "html" if code.lstrip().lower().startswith(("<!doctype", "<html", "<style", "<div", "<main", "<header")) else "tsx"
    if not verify_zero_mock_code(code, language=lang).passed:
        return []
    if not verify_modern_ui_craft(code, run_playwright_if_available=False).passed:
        return []

    bbox_spec = serialize_dom_bbox_tree(row.get("bboxes") or row.get("layout_tree") or [])
    if not bbox_spec:
        return []

    raw_split = str(row.get("split") or "").strip().lower()
    locked_split = "test" if raw_split == "test" else ("dev" if raw_split in ("val", "valid", "validation", "dev") else "")

    row_id = str(
        row.get("sample_id")
        or row.get("id")
        or hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    )
    spec_desc = str(row.get("description") or row.get("title") or "Responsive editorial web interface").strip()
    viewport = str(row.get("viewport") or "responsive").strip()
    prompt = (
        f"Implement a complete, accessible, zero-mock modern UI ({viewport} viewport) matching the "
        f"following specification and spatial DOM bounding-box hierarchy:\n\n"
        f"Specification: {spec_desc}\n"
        f"Spatial Layout Tree:\n{bbox_spec}"
    )
    low_plan = (
        "1. Preserve semantic landmarks (<header>, <main>, <section>) aligned with bounding boxes.\n"
        "2. Use Flexbox/Grid responsive tokens without hardcoded viewport clipping or neon gradient slop.\n"
        "3. Ensure every interactive control carries accessible labels."
    )
    v_payload = json.dumps({"kind": "ui_craft"})

    if locked_split == "test":
        return [
            CuratedTrainingRecord(
                record_id=f"webui_{row_id}_test",
                domain_bucket="code_40",
                source_dataset="ronantakizawa/webui",
                source_repo=f"webui:{row_id}",
                problem_family_id=f"webui_family_{row_id}",
                template_id="webui_bbox_to_ui",
                license=str(row.get("license") or "MIT"),
                thinking_mode="high",
                prompt=prompt,
                explicit_think=low_plan,
                final_answer=code,
                locked_split="test",
                verified_by="zero_mock+ui_craft",
                verifier_payload_json=v_payload,
            )
        ]

    return [
        CuratedTrainingRecord(
            record_id=f"webui_{row_id}_{mode}",
            domain_bucket="code_40",
            source_dataset="ronantakizawa/webui",
            source_repo=f"webui:{row_id}",
            problem_family_id=f"webui_family_{row_id}",
            template_id="webui_bbox_to_ui",
            license=str(row.get("license") or "MIT"),
            thinking_mode=mode,
            prompt=prompt,
            explicit_think=low_plan,
            final_answer=code,
            locked_split=locked_split,
            verified_by="zero_mock+ui_craft",
            verifier_payload_json=v_payload,
        )
        for mode in ("none", "low")
    ]


_WEBUI_TEXT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "html",
    "css",
    "js",
    "viewport",
    "source_name",
    "source_url",
    "description",
    "framework",
    "css_framework",
    "component_type",
    "element_count",
    "has_animations",
    "bboxes",
)


def stream_webui_from_hf(
    max_records: int = 400,
    hf_dataset: str = "ronantakizawa/webui",
) -> list[CuratedTrainingRecord]:
    """Stream `ronantakizawa/webui` off-node, dropping `image` column before PIL decode."""
    from datasets import load_dataset

    collected: list[CuratedTrainingRecord] = []
    for split_name in ("train", "validation", "test"):
        try:
            ds = load_dataset(hf_dataset, split=split_name, streaming=True)
            if hasattr(ds, "column_names") and ds.column_names:
                keep_cols = [c for c in _WEBUI_TEXT_COLUMNS if c in ds.column_names]
                if keep_cols:
                    ds = ds.select_columns(keep_cols)
        except Exception:
            continue
        for row in ds:
            lightweight_row = {
                k: v for k, v in row.items() if k not in ("image", "screenshot_png", "raw_pixels")
            }
            if "split" not in lightweight_row:
                lightweight_row["split"] = split_name
            for rec in filter_webui_row(lightweight_row):
                collected.append(rec)
                if len(collected) >= max_records:
                    return collected
    return collected
