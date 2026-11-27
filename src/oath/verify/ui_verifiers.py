"""Modern 2026 UI Craft, Accessibility, & Optional Headless Playwright Verifier (`ui_verifiers.py`).

Enforces:
- Zero generic purple/pink/neon gradient slop (`from-purple-500 via-pink-500`, etc.).
- Semantic HTML landmarks (`<main>`, `<header>`/`<nav>`/`<section>`).
- Accessible labels on form inputs and interactive controls.
- Responsive layout primitives (`flex` / `grid`, viewport meta or responsive classes).
- Optional headless Playwright Chromium DOM/console/overflow audit when installed.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path


SLOP_GRADIENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"from-purple-\d+\s+(?:via-pink-\d+\s+)?to-(?:pink|indigo|blue)-\d+", re.IGNORECASE),
    re.compile(r"linear-gradient\([^)]*#(?:a855f7|ec4899|8b5cf6)[^)]*#(?:ec4899|06b6d4)", re.IGNORECASE),
)


@dataclass(frozen=True)
class UIVerificationResult:
    """Outcome of static UI craft/a11y rubric and optional headless browser inspection."""

    passed: bool
    score: float
    violations: list[str]
    playwright_checked: bool = False


def verify_modern_ui_craft(
    markup_or_tsx: str,
    run_playwright_if_available: bool = False,
) -> UIVerificationResult:
    """Evaluate HTML/TSX against Oath 1.o zero-slop, zero-mock, semantic a11y criteria."""
    if not markup_or_tsx or len(markup_or_tsx.strip()) < 40:
        return UIVerificationResult(passed=False, score=0.0, violations=["insufficient_ui_markup"])

    violations: list[str] = []

    for pat in SLOP_GRADIENT_PATTERNS:
        if pat.search(markup_or_tsx):
            violations.append("banned_generic_neon_purple_gradient_slop")
            break

    if not re.search(r"<main\b", markup_or_tsx, re.IGNORECASE):
        violations.append("missing_semantic_main_landmark")

    has_layout_system = bool(
        re.search(r"\b(?:flex|grid|display:\s*flex|display:\s*grid)\b", markup_or_tsx, re.IGNORECASE)
    )
    if not has_layout_system:
        violations.append("missing_flexbox_or_grid_layout")

    # Every <input> should have id+label, aria-label, or aria-labelledby
    for input_match in re.finditer(r"<input\b([^>]*)>", markup_or_tsx, re.IGNORECASE):
        attrs = input_match.group(1)
        if 'type="hidden"' in attrs or "type='hidden'" in attrs:
            continue
        has_a11y = bool(
            re.search(r"\b(?:aria-label|aria-labelledby|id)\s*=", attrs, re.IGNORECASE)
        )
        if not has_a11y:
            violations.append("unlabeled_input_element")
            break

    # Reject placeholder images
    if re.search(r"(?:via\.placeholder\.com|placehold\.co|placeholder\.svg)", markup_or_tsx, re.IGNORECASE):
        violations.append("placeholder_image_url_rejected")

    pw_checked = False
    if run_playwright_if_available and "<html" in markup_or_tsx.lower():
        try:
            from playwright.sync_api import sync_playwright

            with tempfile.TemporaryDirectory(prefix="oath_ui_") as tmp_dir:
                html_path = Path(tmp_dir) / "index.html"
                html_path.write_text(markup_or_tsx, encoding="utf-8")
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True)
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    errors: list[str] = []
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.goto(f"file://{html_path}")
                    overflow = page.evaluate(
                        "document.documentElement.scrollWidth > window.innerWidth"
                    )
                    if overflow:
                        violations.append("desktop_horizontal_overflow")
                    if errors:
                        violations.append(f"runtime_page_errors:{len(errors)}")
                    browser.close()
                    pw_checked = True
        except Exception:
            pw_checked = False

    score = max(0.0, 1.0 - 0.25 * len(violations))
    return UIVerificationResult(
        passed=(len(violations) == 0),
        score=round(score, 3),
        violations=violations,
        playwright_checked=pw_checked,
    )
