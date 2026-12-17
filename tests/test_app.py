"""Tests for the Streamlit app (app/streamlit_app.py) with streamlit.testing.v1.AppTest.
No API key and no network: get_api_key is patched to return None."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.agents import graph as G

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
HEADLINE = ("The headline is the Sharpe ratio over T-bills. "
            "The Sharpe ratio with rf = 0 is shown for comparison only.")


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(G, "get_api_key", lambda: None)


def _run() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _texts(at: AppTest) -> str:
    parts = []
    for coll in (at.markdown, at.info, at.warning, at.error, at.success, at.caption):
        parts += [str(x.value) for x in coll]
    return "\n".join(parts)


def test_starts_without_key_and_shows_banner():
    at = _run()
    assert any("language model is unavailable" in w.value for w in at.warning)
    banner = " ".join(w.value for w in at.warning)
    assert "default fixed sentences" in banner and "switched off" not in banner
    assert len(at.tabs) == 2
    assert at.tabs[0].label == "Portfolio Builder" and at.tabs[1].label == "Backtest results"
    assert len(at.multiselect[0].value) == 20  # default: all 20 ETFs
    assert at.slider[0].value == -35


def test_backtest_tab_loads_with_headline_note_and_labels():
    at = _run()
    text = _texts(at)
    assert HEADLINE in " ".join(i.value for i in at.info)
    assert "net of 5 bp per side" in text.lower()
    assert "robustness only" in text
    assert "2006-02-01..2025-12-31" in text
    assert "ties for the largest weight" in text and "shows 0" in text
    assert "19 backtested configurations" in text
    assert "1 abandoned design note" in text
    # primary table then sensitivity table; 7 primary and 12 sensitivity rows
    sizes = [len(df.value) for df in at.dataframe]
    assert 7 in sizes and 12 in sizes


def test_build_with_defaults_renders_veto_before_proposal():
    at = _run()
    at.button[0].click().run()  # the Build button
    assert not at.exception, [e.value for e in at.exception]
    errors = [e.value for e in at.error]
    veto_idx = [i for i, e in enumerate(errors) if "vetoed by the Risk agent" in e]
    assert veto_idx, errors
    # document order: every veto message appears before the first proposal text
    flat = _flatten(at)
    first_proposal = next(i for i, s in enumerate(flat) if s.startswith("**Proposal for"))
    first_veto = next(i for i, s in enumerate(flat) if "vetoed by the Risk agent" in s)
    assert first_veto < first_proposal
    # the rejected portfolio (weights, "current weights") is shown before the proposal
    first_weights = next(i for i, s in enumerate(flat) if s.startswith("**Current weights**"))
    assert first_weights < first_proposal
    # Agree / Decline buttons for each proposal; the default selection vetoes hrp, nco, min_var (SHY)
    labels = [b.label for b in at.button]
    assert labels.count("Agree") >= 1 and labels.count("Agree") == labels.count("Decline")
    # the 1/N portfolio passes and awaits Approve / Reject
    assert "Approve" in labels and "Reject" in labels
    assert "illustrative replay" in _texts(at).lower()
    assert "not an out-of-sample result" in _texts(at)
    assert "costs are not applied" in _texts(at).lower()


def _flatten(at: AppTest) -> list[str]:
    """Text of markdown / error / success elements in document order."""
    out = []

    def walk(node):
        for child in node:
            kids = getattr(child, "children", None)
            if kids:
                walk(kids.values())
            elif child.type in ("markdown", "error", "success", "warning", "info"):
                out.append(str(child.value))
    walk(at.main.children.values())
    return out


def test_agree_triggers_rebuild_and_decline_rejects():
    at = _run()
    at.button[0].click().run()
    agree = [b for b in at.button if b.label == "Agree"][0]
    agree.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("You answered **agree**" in c.value for c in at.caption)
    decline = [b for b in at.button if b.label == "Decline"]
    if decline:
        decline[0].click().run()
        assert any("You answered **decline**" in c.value for c in at.caption)
        assert any("rejected" in str(df.value.to_dict()).lower() for df in at.dataframe)


def test_no_fit_or_backtest_in_app_dir():
    bad = []
    for path in (ROOT / "app").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for pat in (r"\.fit\(", r"run_backtest"):
            if re.search(pat, text):
                bad.append((str(path.relative_to(ROOT)), pat))
    assert bad == []


def test_app_has_no_key_literal():
    text = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert not re.search(r"sk-ant-[A-Za-z0-9_-]{10,}", text)
    assert not (ROOT / ".streamlit" / "secrets.toml").exists()


def test_window_dates_come_from_results_summary(monkeypatch):
    """Change oos dates of the window-504 rows in the CSV the app reads; the caption must follow."""
    import pandas as pd
    real = pd.read_csv
    marker = "results_summary.csv"

    def fake(path, *a, **k):
        df = real(path, *a, **k)
        if str(path).endswith(marker):
            df.loc[df["window"] == 504, ["oos_start", "oos_end"]] = ["2007-03-01", "2024-06-28"]
        return df

    import streamlit as st
    st.cache_data.clear()  # load_report is cached across runs
    monkeypatch.setattr(pd, "read_csv", fake)
    try:
        text = _texts(_run())
    finally:
        st.cache_data.clear()
    assert "2007-03-01..2024-06-28" in text
    assert "2006-02-01..2025-12-31" not in text
    assert "window 504 configurations cover" in text


def test_shy_note_fallback_shows_file_values_without_arithmetic():
    """Non-tied 1/N rows: the note must quote the file's own values, not a mean or a percentage."""
    import pandas as pd
    from app.streamlit_app import shy_note
    summary = pd.DataFrame({"config_id": ["eq_a", "eq_b"], "method": ["equal_weight"] * 2})
    conc = pd.DataFrame({
        "config_id": ["eq_a", "eq_b"],
        "share_rebalances_shy_largest": [0.2, 0.6],
        "avg_shy_weight": [0.04, 0.08],
        "avg_max_weight": [0.07, 0.11],
    })
    note = shy_note(conc, summary)
    for v in ("0.2", "0.6", "0.04", "0.08", "0.07", "0.11"):
        assert any(f"= {v}{e}" in note for e in (",", ";", "."))
    assert "eq_a" in note and "eq_b" in note
    assert "0.4" not in note and "0.06" not in note and "0.09" not in note  # mean of each column
    assert "%" not in note


def test_template_texts_are_visible_and_ordered():
    """Without a key every text is a template: stress, explanation, risk and proposal must be on screen."""
    at = _run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    flat = _flatten(at)
    fixed = "(fixed sentence, values from tools)"
    names = "(fixed sentence, names from tools)"
    for label in ("Stress", "Risk", "Allocation agent"):
        assert any(s.startswith(f"**{label}** {fixed}") for s in flat), label
    assert any(s.startswith(f"**Explanation** {names}") for s in flat)
    assert not any(s.startswith(f"**Explanation** {fixed}") for s in flat)
    assert any("illustrative replay" in s.lower() and s.startswith("**Stress**") for s in flat)
    assert not any("written by the language model" in s for s in flat)
    assert not [w for w in at.warning if "🚩" in str(w.icon)]
    # order: veto message, then the rejected portfolio's risk text, then the proposal and its text
    veto = next(i for i, s in enumerate(flat) if "vetoed by the Risk agent" in s)
    risk = next(i for i, s in enumerate(flat) if i > veto and s.startswith("**Risk** " + fixed))
    prop = next(i for i, s in enumerate(flat) if s.startswith("**Proposal for"))
    prop_text = next(i for i, s in enumerate(flat) if s.startswith("**Allocation agent** " + fixed))
    assert veto < risk < prop < prop_text


def test_stress_follow_up_answer_is_shown():
    at = _run()
    at.button[0].click().run()
    # resolve every pending decision so the follow-up box appears
    for _ in range(12):
        btns = [b for b in at.button if b.label in ("Decline", "Reject")]
        if not btns:
            break
        btns[0].click().run()
    if not [t for t in at.text_input if t.key == "followup"]:
        pytest.skip("follow-up box not shown for this selection")
    [t for t in at.text_input if t.key == "followup"][0].input("What happened in the 2008 crisis replay?")
    [b for b in at.button if b.label == "Ask"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "You asked:" in " ".join(str(m.value) for m in at.markdown)


def test_labels_in_source_never_say_the_model_wrote_text():
    src = Path(APP).read_text(encoding="utf-8")
    assert "fixed sentences chosen by the language model, names from tools" in src
    assert "written by the language model" not in src
    assert "The model's choice was not valid, so the default fixed sentences are shown." in src


def test_llm_choice_text_shows_its_label_with_a_fake_llm(monkeypatch):
    """A fake model injected through graph.make_llm: the Explainer text is rendered by Python."""
    from tests.test_agents import FakeLLM
    monkeypatch.setattr(G, "get_api_key", lambda: "placeholder-not-a-key")
    monkeypatch.setattr(G, "make_llm", lambda: FakeLLM())
    at = _run()
    assert not any("default fixed sentences" in w.value for w in at.warning)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    flat = _flatten(at)
    label = "(fixed sentences chosen by the language model, names from tools)"
    assert any(s.startswith(f"**Explanation** {label}") for s in flat)
    assert not any("written by the language model" in s for s in flat)
