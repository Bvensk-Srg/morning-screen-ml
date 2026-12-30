"""
Tools the phase-3 chat agent can call.

Every tool reads the project's data (data/*.csv) or runs the phase-2 models, and returns a
JSON-ready dict with the numbers plus a "source" field naming the files/models used, so the
agent can cite where each answer comes from. Tools never raise on bad input: they return
{"error": ..., "suggestions": [...]} so the agent can ask a follow-up question.

Matching is forgiving: names/stores/models are case-insensitive and ignore Turkish letters
("kadikoy" finds "Arçelik Kadıköy"); IDs (SP05, ST01, ARC-WM-01) work too. Months accept
"2026-10", "Oct 2026", "October 2026" or "latest".

    from agent.tools import TOOLS
    TOOLS["get_at_risk_staff"](month="latest")
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("ARCELIK_DATA_DIR") or PROJECT / "data")
MODEL_OUT = PROJECT / "models" / "output"
sys.path.insert(0, str(PROJECT / "models"))
import early_warning as ew  # noqa: E402  (phase-2 model code: features, pipelines, costs)

ew.DATA_DIR = DATA            # make the model code read the same data as the tools
FLAG_PCT = 0.80               # phase-1 rule: below 80% of target
RISK_DAY = ew.CUTOFF_DAY      # the model scores each month on day 15
FEATURE_LABELS = {
    "sales_to_target": "sales so far ÷ monthly target", "pace_vs_expected": "pace vs expected pace (day 15)",
    "n_transactions": "number of transactions (days 1-15)", "avg_basket": "average basket (days 1-15)",
    "discount_rate": "discount rate (days 1-15)", "bundle_share": "bundle share of baskets (days 1-15)",
    "tenure_months": "tenure (months)", "prev_attainment": "last month's attainment",
    "month_sin": "season (month)", "month_cos": "season (month)",
}


# =============================================================================
# Loading (cached) and small helpers
# =============================================================================
def _src(*names: str) -> list[str]:
    """Human-readable source list: data files are shown relative to the project."""
    return list(names)


@lru_cache(maxsize=1)
def _data() -> dict:
    stores = pd.read_csv(DATA / "stores.csv")
    staff = pd.read_csv(DATA / "staff.csv")
    staff["full_name"] = staff.full_name.str.strip()
    models = pd.read_csv(DATA / "models.csv")
    rivals = pd.read_csv(DATA / "rivals.csv")
    sales = pd.read_csv(DATA / "sales.csv", parse_dates=["date"], keep_default_na=False)
    sales = sales.merge(models[["model_id", "model_name", "brand", "category"]], on="model_id")
    sales["month"] = sales.date.dt.strftime("%Y-%m")
    targets = pd.read_csv(DATA / "targets.csv")
    risk = pd.read_csv(DATA / "risk_scores.csv") if (DATA / "risk_scores.csv").exists() else None
    segments = pd.read_csv(DATA / "store_segments.csv") if (DATA / "store_segments.csv").exists() else None
    results = json.loads((MODEL_OUT / "early_warning_results.json").read_text()) \
        if (MODEL_OUT / "early_warning_results.json").exists() else None
    # Full-month attainment per staff member (the phase-1 "% of target")
    actual = sales.groupby(["staff_id", "month"]).net_amount_try.sum().rename("actual")
    att = targets.merge(actual.reset_index(), on=["staff_id", "month"], how="left").fillna({"actual": 0})
    att["pct_of_target"] = att.actual / att.target_revenue_try
    return dict(stores=stores, staff=staff, models=models, rivals=rivals, sales=sales, targets=targets,
                risk=risk, segments=segments, results=results, att=att, months=sorted(targets.month.unique()))


@lru_cache(maxsize=1)
def _features() -> pd.DataFrame:
    """Day-15 feature rows, built with the same function the model and dashboard use."""
    sales_raw, targets_raw, staff_raw, cats = ew.load()
    return ew.build_dataset(sales_raw, targets_raw, staff_raw, cats)


def _feature_cols() -> list[str]:
    df = _features()
    return ew.NUMERIC + [c for c in df.columns if c.startswith("mix_")] + ew.CATEGORICAL


@lru_cache(maxsize=16)
def _model_for(month: str):
    """The chosen early-warning model, retrained on all months BEFORE `month` (walk-forward),
    with the tuned hyper-parameters saved by models/early_warning.py. Same as data/risk_scores.csv."""
    res = _data()["results"]
    final = res["final_model"]
    df = _features()
    hist = df[df.month < month]
    pipe, _ = ew.build_pipelines(ew.NUMERIC + [c for c in df.columns if c.startswith("mix_")])[final]
    model = clone(pipe).set_params(**res["best_params"][final])
    return model.fit(hist[_feature_cols()], hist.missed_80), hist


_FOLD = str.maketrans({"ı": "i", "İ": "i", "æ": "ae", "Æ": "ae", "ø": "o", "Ø": "o", "å": "a", "Å": "a",
                       "ß": "ss", "đ": "d", "Đ": "d", "ł": "l", "Ł": "l", "œ": "oe", "Œ": "oe", "þ": "th"})


def _norm(text) -> str:
    """Case-insensitive, special letters folded (ı→i, ş→s, ç→c, ğ→g, ö→o, ü→u, æ→ae, ø→o, å→a, ...),
    Turkish suffixes after an apostrophe dropped (Kadıköy'de → kadikoy), punctuation and extra spaces removed."""
    t = str(text).translate(_FOLD)
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().casefold()
    t = re.sub(r"['’`]\w*", "", t)                     # Bornova'nın → bornova
    t = re.sub(r"[^\w\s]", " ", t)                    # hyphens, dots, commas → space
    return re.sub(r"\s+", " ", t).strip()


def _clean(obj):
    """Make results JSON-serialisable (numpy → python, round floats)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if pd.isna(obj) else round(float(obj), 4)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _error(message: str, suggestions=None, source=None) -> dict:
    return _clean({"error": message, "suggestions": suggestions or [], "source": source or []})


def _month(month) -> tuple[str | None, dict | None]:
    months = _data()["months"]
    if month in (None, "", "latest", "current", "this month"):
        return months[-1], None
    m = str(month).strip()
    if not re.fullmatch(r"\d{4}-\d{2}", m):
        try:
            m = pd.to_datetime(m, format="mixed").strftime("%Y-%m")
        except (ValueError, TypeError):
            return None, _error(f"Could not read month '{month}'. Use e.g. '2026-10' or 'Oct 2026'.", months[-3:])
    if m not in months:
        return None, _error(f"No data for {m}. Data covers {months[0]} to {months[-1]}.", months[-3:])
    return m, None


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _token_hit(q: str, name_tokens: list[str]) -> bool:
    """A query word matches a name word exactly, or as its start (≥3 letters: 'brand' → 'brandt')."""
    return any(t == q or (len(q) >= 3 and t.startswith(q)) for t in name_tokens)


def _token_fuzzy(q: str, name_tokens: list[str]) -> float:
    return max((_ratio(q, t) for t in name_tokens), default=0.0)


FUZZY_CUTOFF = 0.8          # average per-word spelling similarity needed for a typo match


def _match(query, table: pd.DataFrame, id_col: str, name_cols: list[str]) -> tuple[list[int], str]:
    """Positions of matching rows and how they matched: 'id', 'exact', 'partial', 'typo' or 'none'.
    Order: exact ID → exact full name → every query word in the name (any order: first name only,
    first + middle, surname only, first + surname) → small typos (difflib)."""
    q = _norm(query)
    if not q:
        return [], "none"
    ids = table[id_col].astype(str).str.casefold().tolist()
    hit = [i for i, x in enumerate(ids) if x == str(query).strip().casefold()]
    if hit:
        return hit, "id"
    names = [[_norm(v) for v in table.iloc[i][name_cols].astype(str)] for i in range(len(table))]
    hit = [i for i, ns in enumerate(names) if q in ns]
    if hit:
        return hit, "exact"
    qt = q.split()
    hit = [i for i, ns in enumerate(names) if any(all(_token_hit(w, n.split()) for w in qt) for n in ns)]
    if hit:
        return hit, "partial"
    scores = []
    for i, ns in enumerate(names):
        per_word = max(sum(_token_fuzzy(w, n.split()) for w in qt) / len(qt) for n in ns)
        whole = max(_ratio(q, n) for n in ns)
        scores.append((max(per_word, whole), i))
    scores.sort(reverse=True)
    good = [(sc, i) for sc, i in scores if sc >= FUZZY_CUTOFF]
    if not good:
        return [], "none"
    best = good[0][0]
    return [i for sc, i in good if sc >= best - 0.05], "typo"         # near-ties → let the user choose


def _closest(query, table: pd.DataFrame, name_cols: list[str], n: int = 3) -> list[str]:
    q = _norm(query)
    qt = q.split() or [q]
    scored = []
    for i in range(len(table)):
        ns = [_norm(v) for v in table.iloc[i][name_cols].astype(str)]
        sc = max(max(_ratio(q, x), sum(_token_fuzzy(w, x.split()) for w in qt) / len(qt)) for x in ns)
        scored.append((sc, str(table.iloc[i][name_cols[0]])))
    return [name for _, name in sorted(scored, reverse=True)[:n]]


def _find_one(query, table: pd.DataFrame, id_col: str, name_cols: list[str], what: str):
    """Returns (row, None) for one match, or (None, error) listing the matches (ask which one)
    or, if nothing matches, 'not found' with the 3 closest names."""
    hit, how = _match(query, table, id_col, name_cols)
    if len(hit) == 1:
        return table.iloc[hit[0]], None
    if len(hit) > 1:
        return None, _error(f"'{query}' matches {len(hit)} {what}s; ask the user which one they mean.",
                            table.iloc[hit][name_cols[0]].astype(str).tolist()[:10])
    return None, _error(f"Not found: no {what} called '{query}'. The 3 closest names are in 'suggestions'; "
                        f"ask whether the user meant one of them.", _closest(query, table, name_cols))


def _find_staff(name):
    d = _data()
    t = d["staff"].merge(d["stores"][["store_id", "store_name"]], on="store_id")
    return _find_one(name, t, "staff_id", ["full_name"], "staff member")


def _find_store(store):
    t = _data()["stores"].assign(district=lambda s: s.store_name.str.replace("Arçelik ", "", regex=False))
    return _find_one(store, t, "store_id", ["store_name", "district"], "store")


def _risk_row(staff_id: str, month: str):
    risk = _data()["risk"]
    if risk is None:
        return None
    r = risk[(risk.staff_id == staff_id) & (risk.month == month)]
    return None if r.empty else r.iloc[0]


def _tier(p: float, thr: float) -> str:
    return "not flagged" if p < thr else "High" if p >= 0.5 else "Elevated" if p >= 0.2 else "Watch"


def _parse_period(period):
    months = _data()["months"]
    if period in (None, "", "all"):
        return months[0], months[-1], None
    p = str(period).strip().lower()
    m = re.fullmatch(r"last (\d+) months?", p)
    if m:
        n = int(m.group(1))
        return months[-n] if n <= len(months) else months[0], months[-1], None
    parts = re.split(r"\s*(?:\.\.|to|–|-(?=\d{4}-))\s*", str(period).strip())
    if len(parts) == 2:
        a, e1 = _month(parts[0])
        b, e2 = _month(parts[1])
        return (a, b, None) if not (e1 or e2) else (None, None, e1 or e2)
    a, err = _month(period)
    return (a, a, None) if not err else (None, None, err)


# =============================================================================
# Tools
# =============================================================================
def get_at_risk_staff(month="latest", store=None) -> dict:
    """Staff flagged for `month`: by the day-15 early-warning model (mid-month risk) and/or by the
    phase-1 rule (finished below 80% of target). Sorted by risk probability."""
    d = _data()
    m, err = _month(month)
    if err:
        return err
    src = _src("data/risk_scores.csv (day-15 walk-forward risk)", "data/sales.csv + data/targets.csv (% of target)",
               "data/staff.csv", "data/stores.csv")
    if d["risk"] is None or m not in set(d["risk"].month):
        return _error(f"No day-15 risk scores for {m} (the model needs 3 months of history first).",
                      sorted(d["risk"].month.unique())[-3:] if d["risk"] is not None else [], src)
    r = d["risk"][d["risk"].month == m].merge(d["att"][["staff_id", "month", "target_revenue_try", "pct_of_target"]],
                                             on=["staff_id", "month"])
    r = r.merge(d["staff"][["staff_id", "full_name", "role"]], on="staff_id").merge(
        d["stores"][["store_id", "store_name"]], on="store_id")
    if store is not None:
        st, err = _find_store(store)
        if err:
            return err
        r = r[r.store_id == st.store_id]
    r["below_80_flag"] = r.pct_of_target < FLAG_PCT
    r["risk_tier"] = [_tier(p, t) for p, t in zip(r.risk_probability, r.threshold)]
    flagged = r[(r.mid_month_flag == 1) | r.below_80_flag].sort_values("risk_probability", ascending=False)
    people = [{"name": x.full_name, "staff_id": x.staff_id, "store": x.store_name, "role": x.role,
               "risk_probability": x.risk_probability, "risk_tier": x.risk_tier,
               "mid_month_flag": bool(x.mid_month_flag), "pace_day15": x.pace_day15,
               "pct_of_target": x.pct_of_target, "below_80_flag": bool(x.below_80_flag)} for x in flagged.itertuples()]
    return _clean({
        "month": m, "store": None if store is None else st.store_name, "staff_in_scope": len(r),
        "counts": {"mid_month_flag": int(r.mid_month_flag.sum()), "high_risk": int((r.risk_probability >= 0.5).sum()),
                   "elevated_risk": int(((r.risk_probability >= 0.2) & (r.risk_probability < 0.5)).sum()),
                   "below_80_phase1": int(r.below_80_flag.sum()),
                   "both_flags": int(((r.mid_month_flag == 1) & r.below_80_flag).sum())},
        "threshold": float(r.threshold.iloc[0]) if len(r) else None, "model": r.model.iloc[0] if len(r) else None,
        "staff": people,
        "notes": f"Mid-month risk is the day-{RISK_DAY} probability of finishing below 80% (known on day {RISK_DAY}); "
                 "pct_of_target is the full-month result (phase-1 flag).",
        "source": src})


def explain_salesperson(name, month="latest") -> dict:
    """One staff member's day-15 picture: pace, target, risk probability, the top drivers of their
    risk, and the phase-1 flag."""
    d = _data()
    person, err = _find_staff(name)
    if err:
        return err
    m, err = _month(month)
    if err:
        return err
    df = _features()
    row = df[(df.staff_id == person.staff_id) & (df.month == m)]
    att = d["att"][(d["att"].staff_id == person.staff_id) & (d["att"].month == m)].iloc[0]
    rr = _risk_row(person.staff_id, m)
    src = _src(f"early-warning model ({d['results']['final_model']}, retrained on months before {m})",
               "data/risk_scores.csv", "data/sales.csv (days 1-15)", "data/targets.csv", "data/staff.csv")
    out = {"name": person.full_name, "staff_id": person.staff_id, "store": person.store_name, "role": person.role,
           "month": m, "monthly_target_try": att.target_revenue_try,
           "sales_by_day15_try": float(row.sales15.iloc[0]), "pace_day15": float(row.pace_vs_expected.iloc[0]),
           "last_month_attainment": row.prev_attainment.iloc[0], "tenure_months": row.tenure_months.iloc[0],
           "phase1": {"pct_of_target_full_month": att.pct_of_target, "below_80_flag": bool(att.pct_of_target < FLAG_PCT)}}
    if rr is None:
        out.update(risk_probability=None, risk_tier=None,
                   notes=f"No day-15 risk score for {m} (the model needs 3 months of history first).", source=src)
        return _clean(out)
    model, hist = _model_for(m)
    cols = _feature_cols()
    x = row[cols]
    p = float(model.predict_proba(x)[0, 1])
    # Top drivers: how much the risk changes when one feature is set to the typical (median) value
    # of the training months. Positive = this feature RAISES the person's risk. Season counts once.
    drivers = []
    for f in [c for c in cols if c not in ew.CATEGORICAL and c != "month_cos"]:
        group = ["month_sin", "month_cos"] if f == "month_sin" else [f]
        x2 = x.copy()
        for g in group:
            x2[g] = hist[g].median()
        effect = p - float(model.predict_proba(x2)[0, 1])
        label = FEATURE_LABELS.get(f, "share of sales: " + f.replace("mix_", "").replace("_", " "))
        drivers.append({"feature": label, "value": x[f].iloc[0], "typical_value": hist[f].median(),
                        "effect_on_risk_pct_points": 100 * effect})
    drivers = sorted(drivers, key=lambda z: abs(z["effect_on_risk_pct_points"]), reverse=True)[:3]
    out.update({"risk_probability": p, "risk_tier": _tier(p, float(rr.threshold)), "mid_month_flag": bool(rr.mid_month_flag),
                "threshold": float(rr.threshold), "top_drivers": drivers,
                "notes": "top_drivers: change in risk (percentage points) when that feature is set to its typical "
                         "value; positive means it raises this person's risk.",
                "source": src})
    return _clean(out)


def get_store_summary(store, month="latest") -> dict:
    """A store's sales vs target (this month and the whole period), its flags, its segment and the
    segment's recommended bundle/action."""
    d = _data()
    st, err = _find_store(store)
    if err:
        return err
    m, err = _month(month)
    if err:
        return err
    a = d["att"][d["att"].store_id == st.store_id]
    month_a, sales = a[a.month == m], d["sales"][d["sales"].store_id == st.store_id]
    risk = d["risk"][(d["risk"].store_id == st.store_id) & (d["risk"].month == m)] if d["risk"] is not None else None
    seg = d["segments"].set_index("store_id").loc[st.store_id] if d["segments"] is not None else None
    return _clean({
        "store": st.store_name, "store_id": st.store_id, "city": st.city, "format": st.store_format, "month": m,
        "staff": int(month_a.staff_id.nunique()),
        "this_month": {"sales_try": month_a.actual.sum(), "target_try": month_a.target_revenue_try.sum(),
                       "pct_of_target": month_a.actual.sum() / month_a.target_revenue_try.sum()},
        "whole_period": {"from": d["months"][0], "to": d["months"][-1], "sales_try": a.actual.sum(),
                         "target_try": a.target_revenue_try.sum(),
                         "pct_of_target": a.actual.sum() / a.target_revenue_try.sum(),
                         "units": int(sales.quantity.sum()), "baskets": int(sales.transaction_id.nunique())},
        "flags": {"staff_below_80_this_month": int((month_a.pct_of_target < FLAG_PCT).sum()),
                  "mid_month_risk_flags": None if risk is None or risk.empty else int(risk.mid_month_flag.sum()),
                  "high_risk_staff": None if risk is None or risk.empty else int((risk.risk_probability >= 0.5).sum())},
        "segment": None if seg is None else {"name": seg.segment_name, "recommended_action": seg.recommended_action,
                                             "fit_silhouette": seg.silhouette},
        "source": _src("data/sales.csv", "data/targets.csv", "data/risk_scores.csv", "data/store_segments.csv (K-Means)",
                       "data/stores.csv")})


def _store_month_profile(store_id: str, month: str) -> dict:
    d = _data()
    s = d["sales"][(d["sales"].store_id == store_id) & (d["sales"].month == month)]
    target = d["targets"][(d["targets"].store_id == store_id) & (d["targets"].month == month)].target_revenue_try.sum()
    dim = pd.Period(month).days_in_month
    first = s[s.date.dt.day <= RISK_DAY].net_amount_try.sum()
    mix = (s.groupby("category").net_amount_try.sum() / max(s.net_amount_try.sum(), 1)).to_dict()
    return {"pace_day15": first / (target * RISK_DAY / dim) if target else None,
            "pct_of_target": s.net_amount_try.sum() / target if target else None,
            "avg_selling_price": s.net_amount_try.sum() / max(s.quantity.sum(), 1),
            "bundle_share_of_baskets": s[s.bundle_id != ""].transaction_id.nunique() / max(s.transaction_id.nunique(), 1),
            "sales_mix": mix}


def compare_store_to_segment(store, month="latest") -> dict:
    """This month's day-15 pace, % of target, price and sales mix for a store vs the average of the
    other stores in its segment."""
    d = _data()
    st, err = _find_store(store)
    if err:
        return err
    m, err = _month(month)
    if err:
        return err
    if d["segments"] is None:
        return _error("No store segments yet: run models/store_segments.py.")
    seg = d["segments"]
    name = seg.set_index("store_id").loc[st.store_id].segment_name
    peers = seg[(seg.segment_name == name) & (seg.store_id != st.store_id)].store_id.tolist()
    me = _store_month_profile(st.store_id, m)
    others = [_store_month_profile(p, m) for p in peers]
    avg = {k: float(np.mean([o[k] for o in others])) for k in ["pace_day15", "pct_of_target", "avg_selling_price",
                                                                "bundle_share_of_baskets"]}
    cats = sorted(set(me["sales_mix"]) | {c for o in others for c in o["sales_mix"]})
    avg_mix = {c: float(np.mean([o["sales_mix"].get(c, 0) for o in others])) for c in cats}
    return _clean({
        "store": st.store_name, "segment": name, "month": m,
        "peer_stores": [d["stores"].set_index("store_id").loc[p].store_name for p in peers],
        "store_values": {k: me[k] for k in avg}, "segment_average": avg,
        "difference": {k: me[k] - avg[k] for k in avg},
        "sales_mix": [{"category": c, "store_share": me["sales_mix"].get(c, 0), "segment_share": avg_mix[c],
                       "difference_pct_points": 100 * (me["sales_mix"].get(c, 0) - avg_mix[c])} for c in cats],
        "notes": f"pace_day15 = sales in days 1-{RISK_DAY} vs the pro-rated target (1.0 = on pace); "
                 "segment_average excludes the store itself.",
        "source": _src("data/sales.csv", "data/targets.csv", "data/store_segments.csv (K-Means segments)")})


def top_models_and_bundles(store=None, period=None, n=10) -> dict:
    """Best-selling models (by revenue) and most common bundle combinations, for one store or all,
    over a period ('2026-10', 'Aug 2026..Oct 2026', 'last 3 months', or all data)."""
    d = _data()
    a, b, err = _parse_period(period)
    if err:
        return err
    s = d["sales"][(d["sales"].month >= a) & (d["sales"].month <= b)]
    label = "all stores"
    if store is not None:
        st, err = _find_store(store)
        if err:
            return err
        s, label = s[s.store_id == st.store_id], st.store_name
    top = (s.groupby(["model_name", "brand", "category"])
           .agg(revenue_try=("net_amount_try", "sum"), units=("quantity", "sum")).reset_index()
           .sort_values("revenue_try", ascending=False).head(n))
    order = {"Washing Machine": 0, "Dryer": 1, "Refrigerator": 2, "Dishwasher": 3, "Oven": 4}
    bl = s[s.bundle_id != ""].copy()
    bl["o"] = bl.category.map(order)
    combos = (bl.sort_values("o").groupby("bundle_id")
              .agg(combo=("model_name", " + ".join), bundle_type=("bundle_type", "first"), revenue=("net_amount_try", "sum")))
    bund = (combos.groupby(["bundle_type", "combo"]).agg(count=("revenue", "size"), revenue_try=("revenue", "sum"))
            .reset_index().sort_values("count", ascending=False).groupby("bundle_type").head(5))
    return _clean({
        "scope": label, "period": {"from": a, "to": b}, "total_sales_try": s.net_amount_try.sum(),
        "top_models": top.to_dict(orient="records"),
        "top_bundles": bund.to_dict(orient="records"),
        "bundles_sold": int(combos.shape[0]),
        "source": _src("data/sales.csv", "data/models.csv")})


def compare_with_rival(model_name) -> dict:
    """Specs and price of one of our models vs its matched rival, with the price gap and the ±10% flag."""
    d = _data()
    m, err = _find_one(model_name, d["models"], "model_id", ["model_name"], "model")
    if err:
        return err
    r = d["rivals"].set_index("matched_model_id").loc[m.model_id]
    energy = "ABCDEFG"

    def better(ours, theirs, lower_is_better=False):
        return "tie" if ours == theirs else "ours" if (ours < theirs) == lower_is_better else "rival"
    gap = m.list_price_try / r.list_price_try - 1
    return _clean({
        "our_model": m.model_name, "model_id": m.model_id, "category": m.category,
        "rival_model": r.model_name, "rival_brand": r.brand,
        "specs": [
            {"spec": f"capacity ({m.capacity_unit})", "ours": m.capacity, "rival": r.capacity, "advantage": better(m.capacity, r.capacity)},
            {"spec": "energy class", "ours": m.energy_class, "rival": r.energy_class,
             "advantage": better(energy.index(m.energy_class), energy.index(r.energy_class), True)},
            {"spec": "noise (dB)", "ours": m.noise_db, "rival": r.noise_db, "advantage": better(m.noise_db, r.noise_db, True)},
            {"spec": "warranty (years)", "ours": m.warranty_years, "rival": r.warranty_years,
             "advantage": better(m.warranty_years, r.warranty_years)},
            {"spec": "list price (TRY)", "ours": m.list_price_try, "rival": r.list_price_try,
             "advantage": better(m.list_price_try, r.list_price_try, True)}],
        "price_gap_pct": 100 * gap, "gap_flag_over_10pct": bool(abs(gap) > 0.10),
        "interpretation": f"our model is {abs(gap):.0%} {'more expensive' if gap > 0 else 'cheaper'} than the rival",
        "source": _src("data/models.csv", "data/rivals.csv")})


def what_if_prediction(name, extra_sales_tl, month="latest") -> dict:
    """Re-run the early-warning model as if the person had sold `extra_sales_tl` more by day 15.
    Also reports how much extra would clear the flag / leave the High tier."""
    d = _data()
    person, err = _find_staff(name)
    if err:
        return err
    m, err = _month(month)
    if err:
        return err
    try:
        extra = float(extra_sales_tl)
    except (TypeError, ValueError):
        return _error(f"extra_sales_tl must be a number of Turkish lira, got '{extra_sales_tl}'.")
    if _risk_row(person.staff_id, m) is None:
        return _error(f"No day-15 risk score for {m} (the model needs 3 months of history first).")
    df = _features()
    row = df[(df.staff_id == person.staff_id) & (df.month == m)].copy()
    model, _ = _model_for(m)
    cols = _feature_cols()
    thr = float(d["results"]["threshold"])
    base = row.iloc[0]

    def predict(add: float) -> float:
        x = row.copy()
        basket = base.avg_basket if pd.notna(base.avg_basket) and base.avg_basket > 0 else 30_000
        extra_tx = int(round(add / basket)) if add > 0 else 0
        x["sales15"] = base.sales15 + add
        x["n_transactions"] = base.n_transactions + extra_tx
        x["avg_basket"] = x.sales15 / x.n_transactions if float(x.n_transactions.iloc[0]) > 0 else np.nan
        x["sales_to_target"] = x.sales15 / base.target
        x["pace_vs_expected"] = x.sales15 / (base.target * RISK_DAY / base.days_in_month)
        return float(model.predict_proba(x[cols])[0, 1])

    p0, p1 = predict(0), predict(extra)

    def needed(goal: float):        # smallest extra (₺5,000 steps, up to 1.5× target) that brings risk below goal
        for add in np.arange(0, 1.5 * base.target + 1, 5_000):
            if predict(add) < goal:
                return float(add)
        return None
    return _clean({
        "name": person.full_name, "store": person.store_name, "month": m, "extra_sales_by_day15_try": extra,
        "before": {"sales_by_day15_try": base.sales15, "pace_day15": base.pace_vs_expected, "risk_probability": p0,
                   "risk_tier": _tier(p0, thr)},
        "after": {"sales_by_day15_try": base.sales15 + extra,
                  "pace_day15": (base.sales15 + extra) / (base.target * RISK_DAY / base.days_in_month),
                  "risk_probability": p1, "risk_tier": _tier(p1, thr)},
        "change_pct_points": 100 * (p1 - p0),
        "extra_needed_to_leave_high_tier_try": needed(0.5) if p0 >= 0.5 else 0.0,
        "extra_needed_to_clear_flag_try": needed(thr) if p0 >= thr else 0.0,
        "threshold": thr,
        "assumptions": ["the extra sales arrive in days 1-15, in baskets of the person's usual average size",
                        "category mix, discount rate and bundle share stay the same",
                        f"model: {d['results']['final_model']}, retrained on the months before {m} (same as the dashboard)"],
        "source": _src(f"early-warning model ({d['results']['final_model']})", "data/sales.csv (days 1-15)",
                       "data/targets.csv", "models/output/early_warning_results.json (tuned settings, threshold)")})


@lru_cache(maxsize=1)
def _name_words() -> frozenset:
    d = _data()
    words = [w for n in d["staff"].full_name for w in _norm(n).split()]
    words += [_norm(n.replace("Arçelik ", "")) for n in d["stores"].store_name]
    return frozenset(w for w in words if len(w) >= 4)


def mentions_known_name(text: str) -> bool:
    """True if the text contains a word that is (or is spelled close to) a staff or store name.
    Used as a safety net: the agent must not answer such a question without calling a tool."""
    vocab = _name_words()
    return any(w in vocab or any(_ratio(w, v) >= 0.85 for v in vocab)
               for w in _norm(text).split() if len(w) >= 4)


def find_entity(name: str) -> dict:
    """Look a name up among staff, stores and models (case, spaces, special letters, partial names and
    small typos are all handled). Use it first for any question that mentions a person, store or model."""
    d = _data()
    staff = d["staff"].merge(d["stores"][["store_id", "store_name"]], on="store_id")
    stores = d["stores"].assign(district=lambda t: t.store_name.str.replace("Arçelik ", "", regex=False))
    models = d["models"]
    kinds = [("staff member", staff, "staff_id", ["full_name"],
              lambda r: {"type": "staff member", "name": r.full_name, "staff_id": r.staff_id, "role": r.role,
                         "store": r.store_name}),
             ("store", stores, "store_id", ["store_name", "district"],
              lambda r: {"type": "store", "name": r.store_name, "store_id": r.store_id, "city": r.city}),
             ("model", models, "model_id", ["model_name"],
              lambda r: {"type": "model", "name": r.model_name, "model_id": r.model_id, "brand": r.brand,
                         "category": r.category})]
    rank = {"id": 0, "exact": 1, "partial": 2, "typo": 3}
    found = []
    for what, table, id_col, cols, info in kinds:
        hit, how = _match(name, table, id_col, cols)
        found += [(rank[how], {**info(table.iloc[i]), "matched_by": how}) for i in hit]
    src = ["data/staff.csv", "data/stores.csv", "data/models.csv"]
    if not found:
        close = [x for what, table, _, cols, _ in kinds for x in _closest(name, table, cols, 3)]
        close = sorted(close, key=lambda x: -_ratio(_norm(name), _norm(x)))[:3]
        return _clean({"query": name, "found": False, "message": f"Not found: '{name}' is not a staff member, "
                       "store or model in the data. Closest names are in 'closest'.", "closest": close, "source": src})
    best = min(r for r, _ in found)
    matches = [m for r, m in found if r == best]
    out = {"query": name, "found": True, "matches": matches, "source": src}
    if len(matches) > 1:
        out["note"] = f"{len(matches)} matches: ask the user which one they mean."
    return _clean(out)


def list_available_data() -> dict:
    """What the agent can ask about: stores, months, categories, files and fields, model outputs."""
    d = _data()
    seg = d["segments"].set_index("store_id").segment_name if d["segments"] is not None else {}
    files = {}
    for f in ["stores", "staff", "models", "rivals", "sales", "targets", "risk_scores", "store_segments", "predictions"]:
        p = DATA / f"{f}.csv"
        if p.exists():
            head = pd.read_csv(p, nrows=1)
            files[f"data/{f}.csv"] = {"rows": sum(1 for _ in open(p, encoding="utf-8")) - 1, "fields": list(head.columns)}
    return _clean({
        "stores": [{"store_id": s.store_id, "name": s.store_name, "city": s.city, "segment": seg.get(s.store_id)}
                   for s in d["stores"].itertuples()],
        "months": d["months"], "staff_count": len(d["staff"]),
        "categories": sorted(d["models"].category.unique()), "brands": sorted(d["models"].brand.unique()),
        "models_count": len(d["models"]),
        "risk_scores_months": sorted(d["risk"].month.unique()) if d["risk"] is not None else [],
        "early_warning_model": None if d["results"] is None else {
            "model": d["results"]["final_model"], "threshold": d["results"]["threshold"],
            "test_months": d["results"]["test_months"]},
        "files": files, "tools": list(TOOLS),
        "notes": "All data is synthetic (demo).",
        "source": _src(*files.keys(), "models/output/early_warning_results.json")})


TOOLS = {f.__name__: f for f in [find_entity, get_at_risk_staff, explain_salesperson, get_store_summary, compare_store_to_segment,
                                 top_models_and_bundles, compare_with_rival, what_if_prediction, list_available_data]}
