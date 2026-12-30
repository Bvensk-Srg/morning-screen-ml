"""
Name-lookup tests for SarpSergin AI.

    cd ~/Desktop/arcelik-case05 && .venv/bin/python agent/test_names.py          # both parts
    .venv/bin/python agent/test_names.py --tools-only                            # part A only (no API calls)

Part A, the lookup itself (agent/tools.py, no API): staff, stores and models, written as the full name,
first name only, surname only, lowercase, with a typo, extra spaces, special letters, an ambiguous first
name and a name that doesn't exist. Expected names come straight from data/*.csv.
Part B, the whole agent (real Gemini calls): the same kinds of questions about one staff member. The
agent must call a tool and answer with the right person, store and risk (from data/risk_scores.csv), never
"outside the data".
Results: agent/test_names_results.csv.
"""

from __future__ import annotations

import sys
import time
import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent.tools import _norm, compare_with_rival, explain_salesperson, find_entity, get_store_summary  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "agent" / "test_names_results.csv"
staff = pd.read_csv(DATA / "staff.csv").assign(full_name=lambda d: d.full_name.str.strip())
stores = pd.read_csv(DATA / "stores.csv")
risk = pd.read_csv(DATA / "risk_scores.csv")
MONTH = risk.month.max()

THOMAS = "Thomas Nikolaj Brandt"
SEDAS = sorted(staff.full_name[staff.full_name.str.split().str[0] == "Seda"])    # two people called Seda


def staff_name(r):
    return r.get("name") or r.get("full_name")


# ---------------------------------------------------------------------------- Part A: lookup only
TOOL_CASES = [
    # (kind, how written, query, function, expected: a name, a list = "ask which one", or None = not found)
    ("staff", "full name", "Thomas Nikolaj Brandt", explain_salesperson, THOMAS),
    ("staff", "first name only", "Thomas", explain_salesperson, THOMAS),
    ("staff", "first + middle", "Thomas Nikolaj", explain_salesperson, THOMAS),
    ("staff", "surname only", "Brandt", explain_salesperson, THOMAS),
    ("staff", "first + surname", "Thomas Brandt", explain_salesperson, THOMAS),
    ("staff", "all lowercase", "thomas nikolaj brandt", explain_salesperson, THOMAS),
    ("staff", "extra spaces", "  thomas   nikolaj  brandt ", explain_salesperson, THOMAS),
    ("staff", "typo", "Tomas Nikolai Brant", explain_salesperson, THOMAS),
    ("staff", "typo (missing letter)", "thomas nikolaj brand", explain_salesperson, THOMAS),
    ("staff", "Nordic letter ø written as o", "morten leerhoy", explain_salesperson, "Morten Leerhøy"),
    ("staff", "Turkish letters dropped", "isil doga demir reis", explain_salesperson, "Işıl Doğa Demir Reis"),
    ("staff", "typo, Turkish name", "Seda Sahinn", explain_salesperson, "Seda Şahin"),
    ("staff", "ambiguous first name", "Seda", explain_salesperson, SEDAS),
    ("staff", "not in the data", "Johnathan Smithson", explain_salesperson, None),
    ("store", "district only", "Kadıköy", get_store_summary, "Arçelik Kadıköy"),
    ("store", "lowercase, no special letters", "karsiyaka", get_store_summary, "Arçelik Karşıyaka"),
    ("store", "typo", "Bornva", get_store_summary, "Arçelik Bornova"),
    ("store", "with Turkish suffix", "Kadıköy'de", get_store_summary, "Arçelik Kadıköy"),
    ("model", "lowercase", "arçelik wm 8kg", compare_with_rival, "Arçelik WM 8kg"),
    ("model", "typo", "Arcelik WM 9kg Pr", compare_with_rival, "Arçelik WM 9kg Pro"),
    ("any", "find_entity: 'who is' name", "thomas nikolaj brandt", find_entity, THOMAS),
    ("any", "find_entity: not found", "Lionel Messi", find_entity, None),
]


def result_name(r: dict) -> str | None:
    if "matches" in r and r.get("found"):
        return r["matches"][0]["name"] if len(r["matches"]) == 1 else None
    if "error" in r or r.get("found") is False:
        return None
    return r.get("name") or r.get("store") or r.get("our_model")


def run_tool_cases() -> list[dict]:
    rows = []
    for kind, how, q, fn, expected in TOOL_CASES:
        r = fn(q)
        got = result_name(r)
        options = r.get("suggestions") or [m["name"] for m in r.get("matches", [])] or r.get("closest") or []
        if isinstance(expected, list):                    # must list exactly those people and ask
            ok = got is None and sorted(options) == sorted(expected)
            shown = f"asks which one: {options}"
        elif expected is None:                            # must say not found + 3 closest names
            ok = got is None and len(options) == 3
            shown = f"not found; closest: {options}"
        else:
            ok = got is not None and _norm(got) == _norm(expected)
            shown = got or f"[{(r.get('error') or r.get('message') or '')[:60]}] {options}"
        rows.append({"part": "A tool", "kind": kind, "written_as": how, "query": q, "expected": str(expected),
                     "result": shown, "correct": ok})
        print(f"{'✅' if ok else '❌'} [{kind:5}] {how:30} {q!r:32} → {shown}")
    return rows


# ---------------------------------------------------------------------------- Part B: the whole agent
def run_agent_cases() -> list[dict]:
    from agent.agent import Copilot
    t = staff[staff.full_name == THOMAS].iloc[0]
    store = stores.set_index("store_id").store_name[t.store_id]
    p = risk[(risk.month == MONTH) & (risk.staff_id == t.staff_id)].risk_probability.iloc[0]
    expected = f"{THOMAS}, {t.role}, {store}, risk {p:.1%}"
    cases = [("full name", "Who is Thomas Nikolaj Brandt?"),
             ("first name only", "How is Thomas doing this month?"),
             ("surname only", "What is Brandt's risk this month?"),
             ("all lowercase", "who is thomas nikolaj brandt"),
             ("typo", "who is Tomas Nikolai Brant?")]
    bot = Copilot(tomllib.load(open(ROOT / ".streamlit" / "secrets.toml", "rb"))["GEMINI_API_KEY"])
    rows = []
    for how, q in cases:
        r = bot.ask(q)
        for _ in range(2):                                # free-tier quota: wait a minute and retry
            if not (r.get("error") and "429" in r["error"]):
                break
            print("   (Gemini quota used up; waiting 65s)")
            time.sleep(65)
            r = bot.ask(q)
        a = r.get("answer") or f"[ERROR] {r.get('error')}"
        tools = [c["name"] for c in r.get("tool_calls", [])]
        pct = [f"{100 * p:.1f}", f"{100 * p:.2f}", f"{100 * p:.0f}%"]
        problems = []
        if not tools:
            problems.append("no tool called")
        if "outside" in a.lower() or "dışında" in a.lower():
            problems.append("said outside the data")
        if _norm(THOMAS) not in _norm(a):
            problems.append("full name not in answer")
        if not any(x in a.replace(",", ".") for x in pct):
            problems.append("risk % missing")
        ok = not problems and not r.get("error")
        rows.append({"part": "B agent", "kind": "staff", "written_as": how, "query": q, "expected": expected,
                     "result": a.replace("\n", " ")[:300], "tools_called": "; ".join(tools), "correct": ok,
                     "reason": ", ".join(problems)})
        print(f"{'✅' if ok else '❌'} {how:16} {q!r}\n     tools: {', '.join(tools) or 'none'}\n"
              f"     answer: {a.splitlines()[0][:170]}" + (f"\n     problems: {', '.join(problems)}" if problems else ""))
        time.sleep(1)
    return rows


if __name__ == "__main__":
    print("Part A: the lookup in agent/tools.py (no API)\n")
    rows = run_tool_cases()
    a_ok = sum(r["correct"] for r in rows)
    print(f"\nPart A: {a_ok}/{len(rows)} correct")
    if "--tools-only" not in sys.argv:
        print("\nPart B: the whole agent (Gemini)\n")
        b = run_agent_cases()
        rows += b
        print(f"\nPart B: {sum(r['correct'] for r in b)}/{len(b)} correct")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nTotal: {sum(r['correct'] for r in rows)}/{len(rows)} · saved to {OUT.relative_to(ROOT)}")
