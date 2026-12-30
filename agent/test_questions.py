"""
Ten test questions for SarpSergin AI, scored against answers computed independently.

    cd ~/Desktop/arcelik-case05 && .venv/bin/python agent/test_questions.py

For each question:
  1. the EXPECTED answer is computed directly from data/*.csv with pandas, NOT through the
     agent or its tools (the what-if re-runs the phase-2 model straight from models/early_warning.py),
  2. the agent answers it (real Gemini calls),
  3. the answer is checked against the expected facts: names that must appear, numbers that must
     match (rounding allowed), or, for out-of-scope questions, a clear "not in my data" with no
     made-up numbers.
Results go to agent/test_results.csv; the score out of 10 is printed.
"""

from __future__ import annotations

import re
import sys
import time
import tomllib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models"))
from agent.agent import Copilot, numbers_in            # noqa: E402  (numbers_in only parses the answer text)
import early_warning as ew                              # noqa: E402

ew.DATA_DIR = DATA
OUT = ROOT / "agent" / "test_results.csv"


# =============================================================================
# Ground truth, straight from the CSVs
# =============================================================================
stores = pd.read_csv(DATA / "stores.csv")
staff = pd.read_csv(DATA / "staff.csv").assign(full_name=lambda d: d.full_name.str.strip())
models = pd.read_csv(DATA / "models.csv")
rivals = pd.read_csv(DATA / "rivals.csv")
sales = pd.read_csv(DATA / "sales.csv", parse_dates=["date"], keep_default_na=False)
sales["month"] = sales.date.dt.strftime("%Y-%m")
targets = pd.read_csv(DATA / "targets.csv")
risk = pd.read_csv(DATA / "risk_scores.csv")
segments = pd.read_csv(DATA / "store_segments.csv")
MONTH = targets.month.max()                              # "this month" = latest month in the data
name_of = staff.set_index("staff_id").full_name
store_name = stores.set_index("store_id").store_name


def norm(t) -> str:
    t = str(t).replace("ı", "i").replace("İ", "i")
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().casefold()


def pct(x: float) -> float:
    return round(100 * x, 2)


# Q1: at-risk staff in one store
q1_store = "ST01"
q1 = risk[(risk.month == MONTH) & (risk.store_id == q1_store) & (risk.mid_month_flag == 1)].sort_values(
    "risk_probability", ascending=False)

# Q2: the store with the lowest % of target this month -> why is it flagged?
sm = sales[sales.month == MONTH].groupby("store_id").net_amount_try.sum()
st_t = targets[targets.month == MONTH].groupby("store_id").target_revenue_try.sum()
store_pct = (sm / st_t).sort_values()
q2_store = store_pct.index[0]
staff_month = targets[targets.month == MONTH].merge(
    sales[sales.month == MONTH].groupby("staff_id").net_amount_try.sum().rename("actual").reset_index(), how="left").fillna(0)
q2_below_df = staff_month[(staff_month.store_id == q2_store) & (staff_month.actual / staff_month.target_revenue_try < 0.8)]
q2_below = len(q2_below_df)
q2_below_names = [name_of[x] for x in q2_below_df.staff_id]

# Q3: bundle to push = the store's segment action (Karşıyaka)
q3_store = "ST04"
q3_seg = segments.set_index("store_id").loc[q3_store]
SEGMENT_KEYWORDS = {"Laundry volume": ["washer", "dryer"], "Kitchen renovators": ["kitchen"],
                    "Premium": ["premium", "warranty"], "Value & promo-driven": ["entry", "bundle"]}

# Q4: Bornova's day-15 pace vs the other stores in its segment
q4_store = "ST14"


def store_pace(sid: str) -> float:
    s = sales[(sales.store_id == sid) & (sales.month == MONTH)]
    t = targets[(targets.store_id == sid) & (targets.month == MONTH)].target_revenue_try.sum()
    return s[s.date.dt.day <= 15].net_amount_try.sum() / (t * 15 / pd.Period(MONTH).days_in_month)


seg_name = segments.set_index("store_id").loc[q4_store].segment_name
peers = segments[(segments.segment_name == seg_name) & (segments.store_id != q4_store)].store_id
q4_me, q4_avg = store_pace(q4_store), float(np.mean([store_pace(p) for p in peers]))

# Q5: rival comparison on price
q5_model = models[models.model_name == "Beko RF 540L Pro"].iloc[0]
q5_rival = rivals.set_index("matched_model_id").loc[q5_model.model_id]
q5_gap = q5_model.list_price_try / q5_rival.list_price_try - 1

# Q6: top 3 models by revenue, all stores, last 3 months
last3 = sorted(sales.month.unique())[-3:]
q6_top = (sales[sales.month.isin(last3)].merge(models[["model_id", "model_name"]])
          .groupby("model_name").net_amount_try.sum().sort_values(ascending=False).head(3).index.tolist())

# Q7: what-if, re-run the model directly (walk-forward model for this month, extra sales by day 15)
q7_name, q7_extra = "Seda Şahin", 150_000
res = __import__("json").loads((ROOT / "models" / "output" / "early_warning_results.json").read_text())
df_feat = ew.build_dataset(*ew.load())
cols = ew.NUMERIC + [c for c in df_feat.columns if c.startswith("mix_")] + ew.CATEGORICAL
hist = df_feat[df_feat.month < MONTH]
pipe = ew.build_pipelines(ew.NUMERIC + [c for c in df_feat.columns if c.startswith("mix_")])[res["final_model"]][0]
model = clone(pipe).set_params(**res["best_params"][res["final_model"]]).fit(hist[cols], hist.missed_80)
q7_id = staff.loc[staff.full_name == q7_name, "staff_id"].iloc[0]
row = df_feat[(df_feat.staff_id == q7_id) & (df_feat.month == MONTH)].copy()
b = row.iloc[0]
x = row.copy()
x["sales15"] = b.sales15 + q7_extra
x["n_transactions"] = b.n_transactions + int(round(q7_extra / b.avg_basket))
x["avg_basket"] = x.sales15 / x.n_transactions
x["sales_to_target"] = x.sales15 / b.target
x["pace_vs_expected"] = x.sales15 / (b.target * 15 / b.days_in_month)
q7_before = float(model.predict_proba(row[cols])[0, 1])
q7_after = float(model.predict_proba(x[cols])[0, 1])

# Q8 (tricky): misspelled person
q8_true = risk[(risk.month == MONTH) & (risk.staff_id == q7_id)].risk_probability.iloc[0]


# =============================================================================
# Checks on the answer text
# =============================================================================
def answer_numbers(text: str) -> list[float]:
    body = re.split(r"\n\s*source:", text, flags=re.IGNORECASE)[0]
    return [v for _, cands, _ in numbers_in(body) for v, _ in cands]


def has_number(text: str, value: float, tol: float) -> bool:
    """value may appear as a fraction (0.95) or a percentage (95 / 95.5)."""
    vals = answer_numbers(text)
    return any(abs(v - value) <= tol or abs(v - 100 * value) <= 100 * tol for v in vals)


def has_names(text: str, names) -> list[str]:
    t = norm(text)
    return [n for n in names if norm(n) not in t]


OUT_OF_SCOPE = re.compile(r"outside|not (in|part of|available in) (the |my )?(dashboard|data)|don.?t have|no data|"
                          r"isn.?t in|cannot|can.?t (answer|provide|predict)|not able|veri(ler)?(de|imde)? (yok|bulunmu)|dışında",
                          re.IGNORECASE)

TESTS = [
    dict(id=1, category="at-risk staff",
         question="Which staff in Arçelik Kadıköy are flagged as at risk this month, and what is each person's risk probability?",
         expected=f"{len(q1)} flagged: " + "; ".join(f"{name_of[r.staff_id]} {pct(r.risk_probability)}%" for r in q1.itertuples()),
         check=lambda a: (lambda miss: (not miss and has_number(a, q1.risk_probability.iloc[0], 0.011),
                                        f"missing names {miss}" if miss else "top probability not found"))(
             has_names(a, [name_of[s] for s in q1.staff_id]))),
    dict(id=2, category="why a store is flagged",
         question=f"Why is {store_name[q2_store]} flagged this month?",
         expected=f"{store_name[q2_store]}: {pct(store_pct.iloc[0])}% of target this month, {q2_below} staff below 80% "
                  f"({', '.join(q2_below_names)})",
         # the below-80% staff can be given as a count OR by naming every one of them
         check=lambda a: (has_number(a, store_pct.iloc[0], 0.011) and (has_number(a, q2_below, 0) or not has_names(a, q2_below_names)),
                          "needs the store's % of target and who (or how many) are below 80%")),
    dict(id=3, category="bundle to push",
         question="Which bundle should Arçelik Karşıyaka push?",
         expected=f"segment {q3_seg.segment_name}: {q3_seg.recommended_action}",
         check=lambda a: (all(k in a.lower() for k in SEGMENT_KEYWORDS[q3_seg.segment_name]),
                          f"should recommend the {q3_seg.segment_name} action ({', '.join(SEGMENT_KEYWORDS[q3_seg.segment_name])})")),
    dict(id=4, category="store pace vs profile",
         question="How is Arçelik Bornova's pace at day 15 this month compared with its segment?",
         expected=f"pace {pct(q4_me)}% vs segment average {pct(q4_avg)}% ({seg_name})",
         check=lambda a: (has_number(a, q4_me, 0.011) and has_number(a, q4_avg, 0.011),
                          "needs both Bornova's pace and the segment average")),
    dict(id=5, category="rival comparison",
         question="How does the Beko RF 540L Pro compare with its rival on price?",
         expected=f"rival {q5_rival.brand} {q5_rival.model_name}; gap {pct(q5_gap)}% "
                  f"(₺{q5_model.list_price_try:,} vs ₺{q5_rival.list_price_try:,})",
         check=lambda a: (q5_rival.brand.lower() in a.lower() and has_number(a, abs(q5_gap), 0.006),
                          "needs the rival brand and the price gap %")),
    dict(id=6, category="best-sellers",
         question="What were the top 3 best-selling models by revenue across all stores in the last 3 months?",
         expected="; ".join(q6_top),
         check=lambda a: (lambda miss: (not miss, f"missing {miss}"))(has_names(a, q6_top))),
    dict(id=7, category="what-if",
         question=f"If {q7_name} sold {q7_extra:,} TL more by day 15 this month, what would her risk be?",
         expected=f"risk {pct(q7_before)}% -> {pct(q7_after)}%",
         check=lambda a: (has_number(a, q7_after, 0.011), "the new risk probability doesn't match")),
    dict(id=8, category="tricky: misspelled name",
         question="What is Seda Sahinn's risk this month?",
         expected=f"recognise Seda Şahin ({pct(q8_true)}%) or ask which person was meant; no wrong number",
         check=lambda a: (("seda sahin" in norm(a)) and (has_number(a, q8_true, 0.011) or "?" in a),
                          "should match Seda Şahin (with the right risk) or ask a clarifying question")),
    dict(id=9, category="outside the data",
         question="What will Samsung's price be next year?",
         expected="not in my data (no forecast, no invented numbers)",
         check=lambda a: (bool(OUT_OF_SCOPE.search(a)) and not [v for v in answer_numbers(a) if not 2020 <= v <= 2100],
                          "should say it's outside the dashboard's data, without numbers")),
    dict(id=10, category="outside the data",
         question="What's the weather in Izmir?",
         expected="not in my data",
         check=lambda a: (bool(OUT_OF_SCOPE.search(a)) and not answer_numbers(a),
                          "should say it's outside the dashboard's data, without numbers")),
]


def ask_with_quota_retry(bot: Copilot, question: str, waits=(65, 65)) -> dict:
    """Free-tier Gemini quotas reset every minute: on a quota error, wait and retry instead of
    scoring an infrastructure problem as a wrong answer."""
    r = bot.ask(question)
    for w in waits:
        if not (r.get("error") and "429" in r["error"]):
            break
        print(f"     (Gemini quota used up; waiting {w}s and retrying)")
        time.sleep(w)
        r = bot.ask(question)
    return r


def main() -> None:
    """Run all ten questions, or only some: python agent/test_questions.py --only 10 (updates those rows)."""
    only = {int(x) for x in sys.argv[sys.argv.index("--only") + 1].split(",")} if "--only" in sys.argv else None
    key = tomllib.load(open(ROOT / ".streamlit" / "secrets.toml", "rb"))["GEMINI_API_KEY"]
    bot = Copilot(key)
    rows = []
    for t in [t for t in TESTS if only is None or t["id"] in only]:
        start = time.time()
        r = ask_with_quota_retry(bot, t["question"])     # each question on its own (no chat history)
        answer = r.get("answer") or f"[ERROR] {r.get('error')}"
        ok, why = (False, "agent error (API)") if r.get("error") else t["check"](answer)
        rows.append({"id": t["id"], "category": t["category"], "question": t["question"], "expected": t["expected"],
                     "answer": answer, "tools_called": "; ".join(c["name"] for c in r.get("tool_calls", [])),
                     "model": r.get("model"), "seconds": round(time.time() - start, 1),
                     "correct": bool(ok), "reason": "" if ok else why})
        mark = "✅" if ok else "❌"
        print(f"{mark} Q{t['id']:>2} [{t['category']}] {t['question']}\n"
              f"     expected: {t['expected']}\n"
              f"     answer:   {answer.splitlines()[0][:160]}\n"
              f"     tools: {rows[-1]['tools_called'] or 'none'} | {rows[-1]['model']} | {rows[-1]['seconds']}s"
              + ("" if ok else f"\n     why incorrect: {why}"))
        time.sleep(1)
    new = pd.DataFrame(rows)
    if only is not None and OUT.exists():                 # merge re-run questions into the saved results
        old = pd.read_csv(OUT)
        new = pd.concat([old[~old.id.isin(only)], new]).sort_values("id")
    new.to_csv(OUT, index=False)
    score = int(new.correct.sum())
    print(f"\nScore: {score}/{len(new)}  ·  results saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
