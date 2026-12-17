"""Explainer sentence catalogue (spec: app/agents.md, Explainer agent, "Safe by design (no free text)").

The language model writes no shown text. It returns only a structured choice:

    {"sentences": [{"id": "<sentence id>", "slots": ["<name>", ...], "portfolio": "<method>"}, ...]}

Python validates every item and renders every shown word from the fixed templates below. A slot
value must be exactly one of the allowed names: a chosen ticker (tickers_used) or a cluster name
built in Python from dendrogram_data ("the XLK–SPY cluster"). Where a sentence states a fact
(which ticker has the largest weight, which tickers cluster together, a ticker with no weight ...),
Python checks it against the tool results before rendering; a false fact drops the item. Any item
that is not valid is ignored; if no valid item remains, the default sentences (chosen by Python
from dendrogram_data) are shown. The model's raw output is never stored or shown.

Every template is words only: no digits, no quantity words and no vague size claims (tested).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from app.agents.templates import METHOD_WORDS, cluster_names

TOL = 1e-12
MAX_ITEMS = 6            # items read from one choice; later items are ignored
SLOT_KINDS = ("ticker", "cluster", "group")  # group = a ticker or a cluster name
PROMPT_SLOT = {"ticker": "<ticker>", "cluster": "<cluster>", "group": "<ticker or cluster>"}

# Fixed reason codes for ignored items (stored in the text record; never model text).
R_NOT_JSON = "not_a_json_choice"
R_BAD_ITEM = "malformed_item"
R_UNKNOWN_ID = "unknown_sentence_id"
R_SLOT_COUNT = "wrong_slot_count"
R_SLOT_NAME = "slot_not_an_allowed_name"
R_PORTFOLIO = "unknown_portfolio"
R_FALSE = "fact_not_true_for_this_data"
R_DUPLICATE = "duplicate"
R_TOO_MANY = "too_many_sentences"
R_EMPTY = "no_sentence_chosen"
R_CHOICE_ERROR = "choice_check_failed"  # any unexpected error while checking a choice (graph.write_explanations)


# ====================================================================== context (Python only)
def _v(block):
    return block.get("value") if isinstance(block, dict) else block


def explainer_context(version: dict, method: str) -> dict:
    """Everything the fact checks need, from the tool results of one portfolio version. It stays in
    Python: it is never sent to the language model (weights live here, not in the prompt)."""
    w = version["tools"]["weights"]
    ctx: dict[str, Any] = {"method": method, "ok": w.get("status") == "ok", "tickers": [],
                           "weights": {}, "clusters": [], "members": {}, "root": None}
    if not ctx["ok"]:
        return ctx
    ctx["tickers"] = list(w["tickers_used"])
    ctx["weights"] = {t: float(x) for t, x in _v(w["weights"]).items()}
    names = cluster_names(version["tools"].get("dendrogram") or {})
    ctx["clusters"] = names["clusters"]
    ctx["members"] = {c["name"]: frozenset(c["members"]) for c in names["clusters"]}
    ctx["root"] = names["clusters"][len(names["clusters"]) - 1]["name"] if names["clusters"] else None
    return ctx


def allowed_names(ctx: dict, kind: str) -> list[str]:
    if kind == "ticker":
        return list(ctx["tickers"])
    if kind == "cluster":
        return list(ctx["members"])
    return list(ctx["tickers"]) + list(ctx["members"])


def _members(ctx, name) -> frozenset:
    return ctx["members"].get(name) or frozenset([name])


def _lowest_common(ctx, names) -> str | None:
    """The tightest cluster that holds every member of `names` (clusters are tightest first)."""
    need = frozenset().union(*(_members(ctx, n) for n in names))
    return next((c["name"] for c in ctx["clusters"] if need <= frozenset(c["members"])), None)


def _w(ctx, t) -> float:
    return ctx["weights"].get(t, 0.0)


def _unique_largest(ctx, t, among) -> bool:
    others = [o for o in among if o != t]
    return bool(others) and all(_w(ctx, t) > _w(ctx, o) + TOL for o in others)


def _all_equal(ctx) -> bool:
    vals = list(ctx["weights"].values())
    return bool(vals) and max(vals) - min(vals) <= TOL


# ====================================================================== the catalogue
# id -> (slot kinds, template, fact check). Templates use {} placeholders filled by Python with an
# allowed name. "general" sentences need no portfolio.
Check = Callable[[dict, list], bool]
CATALOGUE: dict[str, dict] = {
    "tree_groups": {
        "slots": (), "text": ("The clustering tree groups the funds in this portfolio by how alike "
                              "their past returns moved over the recent window, so funds that moved alike sit "
                              "close together in the tree."),
        "check": lambda c, s: bool(c["clusters"])},
    "pair_close": {
        "slots": ("ticker", "ticker"), "text": "{} and {} cluster together: the tree joins them directly.",
        "check": lambda c, s: s[0] != s[1] and any(set(k["joins"]) == set(s) for k in c["clusters"])},
    "same_branch": {
        "slots": ("ticker", "ticker"),
        "text": ("Funds are grouped when their past returns moved alike, so {} and {} sit on the same branch "
                 "of the tree below its top."),
        "check": lambda c, s: s[0] != s[1] and _lowest_common(c, s) not in (None, c["root"])},
    "in_cluster": {
        "slots": ("ticker", "cluster"), "text": "{} sits in {}.",
        "check": lambda c, s: s[0] in c["members"].get(s[1], ())},
    "apart_until_top": {
        "slots": ("group", "group"), "text": "{} and {} join only at the top of the tree.",
        "check": lambda c, s: (s[0] != s[1] and not (_members(c, s[0]) & _members(c, s[1]))
                               and c["root"] is not None and _lowest_common(c, s) == c["root"])},
    "top_split": {
        "slots": ("group", "group"), "text": "At the top of the tree, {} and {} join.",
        "check": lambda c, s: (c["root"] is not None and s[0] != s[1]
                               and set(s) == set(c["clusters"][len(c["clusters"]) - 1]["joins"]))},
    "largest_weight": {
        "slots": ("ticker",), "text": "{} carries the largest current weight in this portfolio.",
        "check": lambda c, s: _unique_largest(c, s[0], c["tickers"])},
    "largest_in_cluster": {
        "slots": ("cluster", "ticker"), "text": "Within {}, {} carries the largest current weight.",
        "check": lambda c, s: (s[1] in c["members"].get(s[0], ())
                               and _unique_largest(c, s[1], c["members"][s[0]]))},
    "larger_than": {
        "slots": ("ticker", "ticker"), "text": "{} has a larger current weight than {}.",
        "check": lambda c, s: s[0] != s[1] and _w(c, s[0]) > _w(c, s[1]) + TOL},
    "no_weight": {
        "slots": ("ticker",), "text": "{} receives no current weight in this portfolio.",
        "check": lambda c, s: _w(c, s[0]) <= TOL},
    "equal_weights": {
        "slots": (), "text": "The funds in this portfolio have equal current weights.",
        "check": lambda c, s: _all_equal(c)},
    "method_hrp": {
        "slots": (), "text": ("Hierarchical risk parity orders the funds along this clustering tree, "
                              "then splits the ordered list into parts again and again and gives "
                              "the less risky part more weight."),
        "check": lambda c, s: c["method"] == "hrp"},
    "method_nco": {
        "slots": (), "text": ("Nested clustered optimisation groups the funds with its own clustering "
                              "step, which can differ from this tree, sets minimum variance weights "
                              "inside the groups and then sets minimum variance weights across the "
                              "groups."),
        "check": lambda c, s: c["method"] == "nco"},
    "method_min_var": {
        "slots": (), "text": ("Minimum variance chooses the weights with the lowest estimated portfolio "
                              "risk over the window, without short positions; it does not use the "
                              "clustering tree."),
        "check": lambda c, s: c["method"] == "min_var"},
    "method_equal_weight": {
        "slots": (), "text": ("Equal weight ignores the clustering tree and gives the funds in "
                                    "this portfolio equal weights."),
        "check": lambda c, s: c["method"] == "equal_weight"},
    "no_clustering": {
        "slots": (), "text": "The clustering is not available for these current weights.",
        "check": lambda c, s: not c["clusters"]},
    "table_figures": {
        "slots": (), "general": True, "text": "The table and the charts show the figures.",
        "check": lambda c, s: True},
    "out_of_scope": {
        "slots": (), "general": True,
        "text": "This assistant can only explain the clustering and the weights of these portfolios.",
        "check": lambda c, s: True},
}

PORTFOLIO_PREFIX = {m: f"For the {w} portfolio: " for m, w in METHOD_WORDS.items()}


def catalogue_for_prompt() -> str:
    """One line per sentence id with its wording; slots shown as <ticker>, <cluster> ..."""
    lines = []
    for sid, e in CATALOGUE.items():
        text = e["text"].format(*(PROMPT_SLOT[k] for k in e["slots"]))
        kinds = ", ".join(e["slots"]) if e["slots"] else "none"
        lines.append(f"- {sid} (slots: {kinds}): {text}")
    return "\n".join(lines)


# ====================================================================== parsing and validation
_FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.DOTALL)


def parse_choice(raw: str) -> list | None:
    """The model's output must be one JSON object {"sentences": [...]} (optionally inside a single
    ```json fence). Anything else returns None. The raw text is not kept."""
    try:  # any error (wrong type, RecursionError from deep nesting, ...) means no valid choice
        if not isinstance(raw, str):
            return None
        s = raw.strip()
        m = _FENCE.match(s)
        if m:
            s = m.group(1).strip()
        obj = json.loads(s)
        if not isinstance(obj, dict) or set(obj) != {"sentences"} or not isinstance(obj["sentences"], list):
            return None
        return obj["sentences"]
    except Exception:  # noqa: BLE001
        return None


def _render(sid: str, slots: list[str], prefix: str = "") -> str:
    text = CATALOGUE[sid]["text"].format(*slots)
    text = text[0].upper() + text[1:] if text[0].islower() else text
    if prefix:
        text = prefix + text
    return text


def validate_items(items: list, ctxs: dict[str, dict], method: str | None) -> tuple[list, list]:
    """Validate the model's items. `ctxs`: {method: context}. `method`: the portfolio of the build
    step (its items need no "portfolio" key; if given it must equal `method`), or None for a
    follow-up answer (each non-general item needs a "portfolio" key naming a built portfolio).
    Returns (accepted [(portfolio or None, id, canonical slot names)], reason codes of ignored items)."""
    accepted, reasons, seen = [], [], set()

    def drop(code):
        reasons.append(code)

    for pos, item in enumerate(items):
        if pos >= MAX_ITEMS:
            drop(R_TOO_MANY)
            continue
        if not isinstance(item, dict) or not set(item) <= {"id", "slots", "portfolio"} or "id" not in item:
            drop(R_BAD_ITEM)
            continue
        sid, slots = item["id"], item.get("slots", [])
        if not isinstance(sid, str) or sid not in CATALOGUE:
            drop(R_UNKNOWN_ID)
            continue
        entry = CATALOGUE[sid]
        if not isinstance(slots, list) or len(slots) != len(entry["slots"]):
            drop(R_SLOT_COUNT)
            continue
        port = item.get("portfolio")
        # type check before any membership test: a portfolio value that is not a string (list, dict,
        # number, bool) means the item is ignored, for general and non-general sentences alike.
        # (id is checked as a str above, slots as a list above, each slot value as a str below.)
        if port is not None and not isinstance(port, str):
            drop(R_PORTFOLIO)
            continue
        if method is not None:
            if port is not None and port != method:
                drop(R_PORTFOLIO)
                continue
            port = method
        elif entry.get("general"):
            if port is not None and port not in ctxs:
                drop(R_PORTFOLIO)
                continue
            port = None
        elif not isinstance(port, str) or port not in ctxs:
            drop(R_PORTFOLIO)
            continue
        ctx = ctxs[port] if port is not None else {"method": None, "tickers": [], "weights": {},
                                                    "clusters": [], "members": {}, "root": None}
        canon = []
        for kind, value in zip(entry["slots"], slots):
            names = allowed_names(ctx, kind)
            # exact match only: any extra or missing character fails; the Python name is used
            match = next((n for n in names if isinstance(value, str) and value == n), None)
            if match is None:
                break
            canon.append(match)
        if len(canon) != len(entry["slots"]):
            drop(R_SLOT_NAME)
            continue
        if not entry["check"](ctx, canon):
            drop(R_FALSE)
            continue
        key = (None if entry.get("general") else port, sid, tuple(canon))
        if key in seen:
            drop(R_DUPLICATE)
            continue
        seen.add(key)
        accepted.append(key)
    return accepted, reasons


def render(accepted: list, follow_up: bool) -> str:
    """Python writes every word: fixed templates filled with Python's own names."""
    out = []
    for port, sid, slots in accepted:
        prefix = PORTFOLIO_PREFIX.get(port, "") if (follow_up and port) else ""
        out.append(_render(sid, list(slots), prefix))
    return " ".join(out)


# ====================================================================== default sentences
def default_items(ctx: dict) -> list:
    """The default sentences, chosen by Python from dendrogram_data and the weights."""
    m = ctx["method"]
    if not ctx.get("ok"):
        return [(m, "table_figures", ())]
    if not ctx["clusters"]:
        return [(m, "no_clustering", ()), (m, "table_figures", ())]
    tick = set(ctx["tickers"])
    items = [(m, "pair_close", tuple(k["joins"])) for k in ctx["clusters"]
             if set(k["joins"]) <= tick][:3]
    root = ctx["clusters"][len(ctx["clusters"]) - 1]
    if not (set(root["joins"]) <= tick and (m, "pair_close", tuple(root["joins"])) in items):
        items.append((m, "top_split", tuple(root["joins"])))
    if f"method_{m}" in CATALOGUE:
        items.append((m, f"method_{m}", ()))
    if _all_equal(ctx):
        items.append((m, "equal_weights", ()))
    else:
        top = next((t for t in ctx["tickers"] if _unique_largest(ctx, t, ctx["tickers"])), None)
        if top:
            items.append((m, "largest_weight", (top,)))
    items.append((m, "table_figures", ()))
    # every default is a catalogue sentence whose fact is checked like a model choice
    return [it for it in items if CATALOGUE[it[1]]["check"](ctx, list(it[2]))]
