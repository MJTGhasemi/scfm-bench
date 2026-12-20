"""The release documents (README, article, website card) are generated, not typed."""

import re
from pathlib import Path

import pytest

from scfm_bench.report import release

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "docs" / "report"
# A score, an interval bound, a percentage or a price typed into a template by hand.
HAND_TYPED = re.compile(r"(?<![\w.{/-])\d+\.\d{2,}(?![\w./])|\d\s?%|\$\s?\d")


def test_render_fills_facts_and_blocks_and_rejects_unknown_names() -> None:
    text = release.render("a {{fact}} b {{block}}", {"block": lambda: "T"}, {"fact": "0.5"})
    assert text == "a 0.5 b T"
    with pytest.raises(KeyError, match="nope"):
        release.render("{{nope}}", {}, {})


@pytest.mark.parametrize("name", sorted(release.OUTPUTS))
def test_templates_hold_no_hand_typed_result(name: str) -> None:
    template = (TEMPLATES / name).read_text()
    assert HAND_TYPED.findall(template) == []


def test_hand_typed_pattern_catches_a_score() -> None:
    assert HAND_TYPED.findall("scores 0.858 here, 12% there, $3 each")


def test_committed_documents_match_the_templates_and_results() -> None:
    """README, ARTICLE and WEBSITE_CARD on disk are what the generator writes."""
    made = release.Release(
        ROOT / "results" / "analysis",
        ROOT / "results" / "summary.parquet",
        ROOT / "results" / "timing" / "timings.parquet",
        ROOT / "docs" / "figures",
        ROOT / "docs" / "repro_check.json",
        ROOT / "data" / "manifest.json",
    )
    for out, text in release.render_all(made, TEMPLATES).items():
        assert (ROOT / out).read_text() == text, f"{out} is out of date: run make release-docs"


def test_article_length_is_within_the_plan() -> None:
    """docs/PLAN.md section 14: 1,200 to 1,800 words. Table rows are not counted."""
    lines = (ROOT / "docs" / "ARTICLE.md").read_text().splitlines()
    prose = [ln for ln in lines if not ln.startswith(("|", "<!--", "!["))]
    assert 1200 <= len(" ".join(prose).split()) <= 1800


def test_readme_holds_the_stage9_predictions_word_for_word() -> None:
    """Section 7 of docs/PLAN_STAGE9.md, from its first sentence after the acceptance
    note to the end of the fallback sentence, is in the README unchanged."""
    plan = (ROOT / "docs" / "PLAN_STAGE9.md").read_text()
    start = plan.index("Each is stated so that it can fail.")
    last = "model's probe, and every table says so."
    block = plan[start : plan.index(last) + len(last)]
    for marker in ("- **E1 ", "- **E2 ", "- **E3 ", "**Where the claim rests"):
        assert marker in block
    assert block in (ROOT / "README.md").read_text()
