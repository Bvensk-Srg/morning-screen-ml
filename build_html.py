"""
Build a standalone, offline HTML version of the Arçelik Morning Screen.

    .venv/bin/python build_html.py                    ->  dashboard.html (next to this script)
    .venv/bin/python build_html.py docs/index.html    ->  the GitHub Pages copy

The page has everything inside it (data, chart library, styles), so it opens with a
double-click or as an email attachment: no server, internet, GitHub or AWS needed.
It mirrors app.py: same pages (incl. Segments and Model), filters, cards, charts, flags
(80% of target, ±10% rival price gap, day-15 mid-month risk) and theme. Re-run after
changing the CSVs or re-running the models.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.offline

HERE = Path(__file__).parent
_LOCAL = Path.home() / "Desktop" / "449 Files"
DATA_DIR = Path(os.environ.get("ARCELIK_DATA_DIR")
                or (_LOCAL if (_LOCAL / "sales.csv").exists() else HERE / "data"))
OUT = HERE / (sys.argv[1] if len(sys.argv) > 1 else "dashboard.html")
MODEL_OUT = HERE / "models" / "output"


def model_outputs(staff_ix: dict) -> dict:
    """Day-15 risk scores, store segments and early-warning results (None if not generated yet)."""
    out = {"risk": None, "seg": None, "ew": None}
    risk_path = HERE / "data" / "risk_scores.csv"
    if risk_path.exists():
        r = pd.read_csv(risk_path)
        out["risk"] = {"threshold": float(r.threshold.iloc[0]), "model": r.model.iloc[0], "months": {}}
        for month, g in r.groupby("month"):
            g = g[g.staff_id.isin(staff_ix)]
            out["risk"]["months"][month] = {
                "trained": g.trained_through.iloc[0],
                "rows": [[staff_ix[x.staff_id], round(float(x.risk_probability), 4), int(x.mid_month_flag),
                          round(float(x.pace_day15), 4), int(x.baseline_flag_day15)] for x in g.itertuples()]}
    if (MODEL_OUT / "segments_summary.csv").exists() and (MODEL_OUT / "segments_k_scan.csv").exists():
        per_store = HERE / "data" / "store_segments.csv"
        out["seg"] = {
            "summary": json.loads(pd.read_csv(MODEL_OUT / "segments_summary.csv").to_json(orient="records")),
            "k_scan": json.loads(pd.read_csv(MODEL_OUT / "segments_k_scan.csv").to_json(orient="records")),
            "choice": (MODEL_OUT / "segments_choice.txt").read_text(encoding="utf-8")
            if (MODEL_OUT / "segments_choice.txt").exists() else "",
            "stores": json.loads(pd.read_csv(per_store)[[
                "segment_name", "store_name", "city", "total_sales_try", "avg_selling_price", "discount_rate",
                "bundle_washer_dryer", "bundle_kitchen_set", "unit_growth_yoy", "silhouette"]].to_json(orient="records"))
            if per_store.exists() else []}
    if (MODEL_OUT / "early_warning_results.json").exists():
        out["ew"] = json.loads((MODEL_OUT / "early_warning_results.json").read_text(encoding="utf-8"))
    return out


def build_payload() -> dict:
    """Read the CSVs and pack them into compact, index-based arrays for the page."""
    stores = pd.read_csv(DATA_DIR / "stores.csv").sort_values("store_id").reset_index(drop=True)
    staff = pd.read_csv(DATA_DIR / "staff.csv").sort_values("staff_id").reset_index(drop=True)
    models = pd.read_csv(DATA_DIR / "models.csv").reset_index(drop=True)
    rivals = pd.read_csv(DATA_DIR / "rivals.csv")
    sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["date"], keep_default_na=False,
                        dtype={"bundle_id": str, "bundle_type": str})
    targets = pd.read_csv(DATA_DIR / "targets.csv")

    store_ix = {s: i for i, s in enumerate(stores.store_id)}
    staff_ix = {s: i for i, s in enumerate(staff.staff_id)}
    model_ix = {m: i for i, m in enumerate(models.model_id)}
    start = sales.date.min()
    bundle_codes = {"": 0, "Washer+Dryer": 1, "Kitchen Set": 2}
    bundle_ids = {b: i + 1 for i, b in enumerate(sorted(set(sales.bundle_id) - {""}))}

    rv = rivals.set_index("matched_model_id")
    return {
        **model_outputs(staff_ix),
        "start": start.strftime("%Y-%m-%d"),
        "nDays": int((sales.date.max() - start).days) + 1,
        "stores": [{"id": r.store_id, "name": r.store_name, "city": r.city} for r in stores.itertuples()],
        "staff": [{"id": r.staff_id, "name": r.full_name.strip(), "role": r.role, "store": store_ix[r.store_id],
                   "hire": r.hire_date} for r in staff.itertuples()],
        "models": [{"id": r.model_id, "brand": r.brand, "cat": r.category, "name": r.model_name,
                    "cap": int(r.capacity), "unit": r.capacity_unit, "energy": r.energy_class,
                    "noise": int(r.noise_db), "warranty": int(r.warranty_years), "price": int(r.list_price_try),
                    "rival": {"brand": rv.at[r.model_id, "brand"], "name": rv.at[r.model_id, "model_name"],
                              "cap": int(rv.at[r.model_id, "capacity"]), "energy": rv.at[r.model_id, "energy_class"],
                              "noise": int(rv.at[r.model_id, "noise_db"]),
                              "warranty": int(rv.at[r.model_id, "warranty_years"]),
                              "price": int(rv.at[r.model_id, "list_price_try"])}}
                   for r in models.itertuples()],
        # Sales as parallel arrays (one entry per sales line) to keep the file small
        "sales": {
            "d": (sales.date - start).dt.days.tolist(),
            "s": sales.staff_id.map(staff_ix).tolist(),
            "m": sales.model_id.map(model_ix).tolist(),
            "q": sales.quantity.tolist(),
            "n": sales.net_amount_try.round(0).astype(int).tolist(),
            "disc": (sales.discount_pct * 100).round(0).astype(int).tolist(),
            "t": sales.transaction_id.str[1:].astype(int).tolist(),
            "b": sales.bundle_id.map(lambda b: bundle_ids.get(b, 0)).tolist(),
            "bt": sales.bundle_type.map(bundle_codes).tolist(),
        },
        # Monthly revenue target per staff index: {"2026-10": [t0, t1, ...]}
        "targets": {m: g.set_index("staff_id").target_revenue_try.reindex(staff.staff_id).fillna(0)
                    .astype(int).tolist() for m, g in targets.groupby("month")},
    }


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arçelik Morning Screen</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%230b1426'/><rect x='6' y='6' width='4' height='20' fill='%238c1d2c'/><text x='13' y='23' font-size='17' font-family='sans-serif' fill='%23e8edf7'>A</text></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@200;300;400;500&display=swap" rel="stylesheet">
<style>
  :root { --page:#0b1426; --surface:#101b31; --panel:#14213a; --ink:#e8edf7; --ink2:#b8c2d6; --muted:#8a96ad;
          --grid:#1f2c46; --axis:#33435f; --blue:#3987e5; --red:#d03b3b; --burgundy:#8c1d2c; --good:#0ca30c; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--page); color:var(--ink); font:200 14px/1.5 Inter,system-ui,-apple-system,"Segoe UI",sans-serif; }
  b, strong { font-weight:500; }
  .brand { border-left:3px solid var(--burgundy); padding-left:9px; font-size:16px; font-weight:300; margin:0 0 18px; }
  .brand b { font-weight:500; }
  .layout { display:flex; min-height:100vh; }
  aside { width:270px; flex:none; background:linear-gradient(180deg,#1f1528 0%,#14213a 22%); border-right:1px solid var(--burgundy);
          padding:18px 16px; position:sticky; top:0; height:100vh; overflow:auto; }
  main { flex:1; padding:28px 36px 60px; min-width:0; }
  nav button { display:block; width:100%; text-align:left; background:none; border:0; color:var(--ink2); padding:7px 10px;
               border-radius:6px; font:inherit; cursor:pointer; margin-bottom:2px; }
  nav button.active, nav button:hover { background:#22314f; color:var(--ink); font-weight:400; }
  hr { border:0; border-top:1px solid var(--axis); margin:14px 0; }
  h1 { font-size:36px; font-weight:300; margin:0 0 8px; padding-bottom:6px; border-bottom:1px solid var(--burgundy); }
  h2 { font-size:22px; font-weight:300; margin:26px 0 10px; }
  h3 { font-size:17px; font-weight:400; margin:22px 0 10px; border-left:3px solid var(--burgundy); padding-left:9px; }
  .how { color:var(--muted); font-size:13px; margin-bottom:14px; } .how b { color:var(--ink2); }
  .note { color:var(--muted); font-size:12px; margin-top:12px; }
  label.f { display:block; font-size:13px; color:var(--ink2); margin:12px 0 4px; }
  details.ms { background:var(--page); border:1px solid var(--axis); border-radius:6px; }
  details.ms summary { padding:6px 10px; cursor:pointer; color:var(--ink2); list-style:none; }
  details.ms summary::after { content:"▾"; float:right; }
  details.ms .opts { max-height:220px; overflow:auto; padding:4px 10px 8px; }
  details.ms .opts label { display:block; font-size:13px; padding:2px 0; cursor:pointer; }
  input[type=date], input[type=search], select { width:100%; background:var(--page); color:var(--ink); border:1px solid var(--axis);
               border-radius:6px; padding:6px 8px; font:inherit; color-scheme:dark; }
  .row { display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:14px; align-items:start; }
  .card { background:var(--surface); border:1px solid #22314f; border-top:3px solid var(--burgundy); border-radius:10px; padding:14px 16px; min-height:122px; }
  .card .l { font-size:13px; color:var(--ink2); } .card .v { font-size:32px; font-weight:200; margin:4px 0 6px; }
  .delta { display:inline-block; font-size:12px; padding:1px 7px; border-radius:10px; }
  .up { color:#5fd35f; background:rgba(12,163,12,.15); } .down { color:#ff8f8f; background:rgba(208,59,59,.18); }
  .badges { margin-top:8px; } .badge { display:inline-block; font-size:12px; color:#ff8f8f; background:rgba(208,59,59,.18);
            border-radius:5px; padding:1px 6px; margin:0 4px 4px 0; }
  .grid2 { display:grid; grid-template-columns:3fr 2fr; gap:16px; margin-top:16px; }
  .grid2e { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:16px; }
  .chart { background:var(--surface); border-radius:8px; }
  .seg button { background:var(--page); color:var(--ink2); border:1px solid var(--axis); padding:5px 12px; font:inherit; cursor:pointer; }
  .seg button:first-child { border-radius:6px 0 0 6px; } .seg button:last-child { border-radius:0 6px 6px 0; }
  .seg button.on { color:var(--blue); border-color:var(--blue); background:rgba(57,135,229,.12); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { padding:7px 9px; border-bottom:1px solid var(--grid); text-align:left; white-space:nowrap; }
  th { color:var(--ink2); font-weight:400; position:sticky; top:0; background:var(--surface); cursor:pointer; user-select:none; }
  td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
  .tbl { background:var(--surface); border:1px solid var(--axis); border-radius:8px; overflow:auto; max-height:760px; }
  tr.flag td { background:rgba(208,59,59,.22); color:#ff8f8f; } tbody tr.click { cursor:pointer; } tbody tr.click:hover td { background:#1b2a47; }
  .warn { background:rgba(238,180,40,.12); color:#f3d27a; border-radius:8px; padding:12px 16px; margin:12px 0; }
  .info { background:rgba(57,135,229,.12); color:#a9c9f3; border-radius:8px; padding:12px 16px; margin:12px 0; }
  .segcards { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:12px; }
  .segcard { background:var(--surface); border:1px solid #22314f; border-radius:10px; padding:14px 16px; }
  .segcard .t { font-weight:500; font-size:15px; margin-bottom:6px; }
  .tabs button { background:none; border:0; border-bottom:2px solid transparent; color:var(--ink2); padding:6px 10px; font:inherit; cursor:pointer; }
  .tabs button.on { color:var(--blue); border-color:var(--blue); }
  .bar { display:inline-block; height:7px; border-radius:4px; background:var(--blue); vertical-align:middle; margin-right:6px; }
  .banner { background:rgba(208,59,59,.18); color:#ff8f8f; border-radius:8px; padding:12px 16px; margin:12px 0; }
  .muted { color:var(--muted); }
  @media (max-width: 1100px) { .row { grid-template-columns:repeat(2,1fr); } .grid2, .grid2e { grid-template-columns:1fr; } aside { width:220px; } }
</style>
<script>__PLOTLY__</script>
</head><body>
<div class="layout">
  <aside>
    <div class="brand"><b>Arçelik</b> Morning Screen</div>
    <nav id="nav"></nav><hr>
    <h3 style="margin-top:0">Filters</h3>
    <div id="filters"></div>
    <p class="note" id="covers"></p>
    <p class="note">🧪 <b>Demo dashboard · synthetic data.</b> Stores, people, models and prices are invented; not real Arçelik figures.</p>
  </aside>
  <main id="main"></main>
</div>
<script>
const D = __DATA__;
// ---------------------------------------------------------------- constants & helpers
const FLAG_PCT = 0.80, RIVAL_GAP_FLAG = 0.10;
const C = { surface:"#101b31", page:"#0b1426", ink:"#e8edf7", ink2:"#b8c2d6", muted:"#8a96ad", grid:"#1f2c46", axis:"#33435f",
            blue:"#3987e5", red:"#a61e30", violet:"#9085e9" };   // chart red is the dark red used in the app
const BRAND_COLOR = { "Arçelik": C.blue, "Beko": C.red };
const FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif";
const MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const S = D.sales, N = S.d.length;
const START = new Date(D.start + "T00:00:00Z");
const dayDate = i => new Date(START.getTime() + i * 864e5);
const dayIdx = iso => Math.round((new Date(iso + "T00:00:00Z") - START) / 864e5);
const iso = i => dayDate(i).toISOString().slice(0, 10);
const mKey = i => iso(i).slice(0, 7);
const dim = i => { const d = dayDate(i); return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0)).getUTCDate(); };
const monthStart = i => i - (dayDate(i).getUTCDate() - 1);
const fmtD = (i, y = true) => { const d = dayDate(i); return `${d.getUTCDate()} ${MON[d.getUTCMonth()]}` + (y ? ` ${d.getUTCFullYear()}` : ""); };
const fmtM = k => MON[+k.slice(5) - 1] + " " + k.slice(0, 4);
function periodLabel(a, b) {
  const da = dayDate(a), db = dayDate(b);
  if (a === b) return fmtD(b);
  if (da.getUTCFullYear() === db.getUTCFullYear() && da.getUTCMonth() === db.getUTCMonth()) return `${da.getUTCDate()}–${fmtD(b)}`;
  if (da.getUTCFullYear() === db.getUTCFullYear()) return `${fmtD(a, false)} – ${fmtD(b)}`;
  return `${fmtD(a)} – ${fmtD(b)}`;
}
const tl = x => "₺" + Math.round(x).toLocaleString("en-US");
function fmtTry(x) { const a = Math.abs(x);
  if (a >= 1e9) return "₺" + (x / 1e9).toFixed(2) + "B"; if (a >= 1e6) return "₺" + (x / 1e6).toFixed(2) + "M"; if (a >= 1e3) return "₺" + Math.round(x / 1e3) + "K"; return "₺" + Math.round(x); }
const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
const sgn = (x, d = 0) => (x >= 0 ? "+" : "") + (x * 100).toFixed(d) + "%";
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const storeShort = i => D.stores[i].name.replace("Arçelik ", "");

// ---------------------------------------------------------------- state
const st = { page: "morning", cities: new Set(), stores: new Set(), staff: new Set(), cats: new Set(), brands: new Set(),
             start: 0, end: D.nDays - 1, rank: "month", sel: 0, search: "", sortKey: "pct", sortDir: 1, model: 0,
             showWatch: false, costView: "val", wrongTab: "false_positives" };

// ---------------------------------------------------------------- data access
function scopeStaff() {
  return D.staff.map((p, i) => i).filter(i => {
    const p = D.staff[i], s = D.stores[p.store];
    return (!st.cities.size || st.cities.has(s.city)) && (!st.stores.size || st.stores.has(p.store)) && (!st.staff.size || st.staff.has(i));
  });
}
const prodOk = m => (!st.cats.size || st.cats.has(D.models[m].cat)) && (!st.brands.size || st.brands.has(D.models[m].brand));
// Rows (indices) for a set of staff, a day range, optionally applying category/brand filters
function rows(staffSet, a, b, prod) {
  const out = [];
  for (let r = 0; r < N; r++) {
    const d = S.d[r]; if (d < a || d > b || !staffSet.has(S.s[r])) continue;
    if (prod && !prodOk(S.m[r])) continue; out.push(r);
  }
  return out;
}
// Pro-rated target: each month's target spread evenly over its days
function targetSum(staffIdxs, a, b) {
  let t = 0;
  for (let d = Math.max(a, 0); d <= b; ) {
    const ms = monthStart(d), me = ms + dim(d) - 1, last = Math.min(me, b), k = mKey(d);
    const arr = D.targets[k]; if (arr) for (const s of staffIdxs) t += arr[s] * (last - d + 1) / dim(d);
    d = last + 1;
  }
  return t;
}
function agg(rs) {
  let rev = 0, units = 0; const tx = new Set();
  for (const r of rs) { rev += S.n[r]; units += S.q[r]; tx.add(S.t[r]); }
  return { rev, units, baskets: tx.size, basket: tx.size ? rev / tx.size : 0 };
}
// Per-staff revenue vs target (all products, as targets cover all products)
function attainment(staffIdxs, a, b) {
  const set = new Set(staffIdxs), rev = {}, units = {}, tx = {};
  for (const s of staffIdxs) { rev[s] = 0; units[s] = 0; tx[s] = new Set(); }
  for (const r of rows(set, a, b, false)) { const s = S.s[r]; rev[s] += S.n[r]; units[s] += S.q[r]; tx[s].add(S.t[r]); }
  return staffIdxs.map(s => { const target = targetSum([s], a, b);
    return { s, name: D.staff[s].name, store: D.staff[s].store, rev: rev[s], target, pct: target ? rev[s] / target : 0,
             units: units[s], baskets: tx[s].size }; });
}

// ---------------------------------------------------------------- mid-month risk (day-15 model)
const RISK_DAY = 15;
const tierOf = (p, thr) => p < thr ? "" : p >= 0.5 ? "High" : p >= 0.2 ? "Elevated" : "Watch";
const TIER = { High: "⚠️ High", Elevated: "⚠️ Elevated", Watch: "👁 Watch", "": "" };
// Scores for the month of "today" (st.end), only from day 15 on. Returns {map, trained} or {why}.
function monthRisk() {
  if (!D.risk) return { why: "No risk scores in this build (run models/early_warning.py, then rebuild)." };
  const today = st.end, day = dayDate(today).getUTCDate(), k = mKey(today);
  if (day < RISK_DAY) return { why: `Mid-month risk is available from day ${RISK_DAY} of the month (${fmtD(today, false)} is too early).` };
  const m = D.risk.months[k];
  if (!m) return { why: `No risk scores for ${fmtM(k)} (the model needs 3 months of history first).` };
  const map = {};
  for (const [s, p, f, pace, base] of m.rows) map[s] = { p, f, pace, base, tier: f ? tierOf(p, D.risk.threshold) : "" };
  return { map, trained: m.trained };
}

// ---------------------------------------------------------------- charts
function layout(title, h, extra = {}) {
  return Object.assign({ title: { text: title, font: { size: 15, color: C.ink, weight: 400 }, x: 0, xanchor: "left" }, height: h,
    margin: { l: 8, r: 16, t: title ? 56 : 16, b: 8 }, paper_bgcolor: C.surface, plot_bgcolor: C.surface,
    font: { family: FONT, size: 12, color: C.ink2, weight: 200 },
    legend: { orientation: "h", yanchor: "bottom", y: 1, xanchor: "right", x: 1 },
    hoverlabel: { bgcolor: C.page, font: { color: C.ink }, bordercolor: C.axis }, bargap: 0.35, barcornerradius: 4,
    xaxis: { gridcolor: C.grid, linecolor: C.axis, zeroline: false, tickfont: { color: C.muted }, automargin: true },
    yaxis: { gridcolor: C.grid, linecolor: C.axis, zeroline: false, tickfont: { color: C.muted }, automargin: true } }, extra);
}
const plot = (id, data, lay) => Plotly.newPlot(id, data, lay, { displayModeBar: false, responsive: true });
const merge = (lay, ax, o) => (Object.assign(lay[ax], o), lay);

function chartTrend(id, staffIdxs, a, b, title) {
  const set = new Set(staffIdxs), act = {}, keys = [];
  for (let d = a; d <= b; d = monthStart(d) + dim(d)) keys.push(mKey(d));
  keys.forEach(k => act[k] = 0);
  for (const r of rows(set, a, b, false)) act[mKey(S.d[r])] += S.n[r];
  const tgt = keys.map(k => { const ds = dayIdx(k + "-01"); return targetSum(staffIdxs, Math.max(ds, a), Math.min(ds + dim(Math.max(ds, 0)) - 1, b)); });
  const x = keys.map(fmtM), y = keys.map(k => act[k]);
  plot(id, [
    { type: "bar", x, y, name: "Actual sales", marker: { color: C.blue }, customdata: y.map((v, i) => tgt[i] ? v / tgt[i] : 0),
      hovertemplate: "Actual: ₺%{y:,.0f}<br>%{customdata:.0%} of target<extra></extra>" },
    { type: "scatter", mode: "lines+markers", x, y: tgt, name: "Target", line: { color: C.ink2, width: 2 },
      marker: { size: 8, color: C.ink2, line: { color: C.surface, width: 2 } }, hovertemplate: "Target: ₺%{y:,.0f}<extra></extra>" }
  ], merge(layout(title, 340, { hovermode: "x unified" }), "yaxis", { tickprefix: "₺", tickformat: "~s" }));
}
function chartCategory(id, rs, title) {
  const rev = {}, units = {};
  for (const r of rs) { const c = D.models[S.m[r]].cat; rev[c] = (rev[c] || 0) + S.n[r]; units[c] = (units[c] || 0) + S.q[r]; }
  const cats = Object.keys(rev).sort((p, q) => rev[p] - rev[q]), tot = cats.reduce((t, c) => t + rev[c], 0) || 1;
  plot(id, [{ type: "bar", orientation: "h", x: cats.map(c => rev[c]), y: cats, marker: { color: C.blue },
    text: cats.map(c => pct(rev[c] / tot)), textposition: "outside", textfont: { color: C.ink2 }, cliponaxis: false,
    customdata: cats.map(c => units[c]), hovertemplate: "%{y}<br>₺%{x:,.0f} · %{customdata:,} units<extra></extra>" }],
    merge(layout(title, 300), "xaxis", { tickprefix: "₺", tickformat: "~s" }));
}
function chartTopModels(id, rs, title) {
  const rev = {}, units = {};
  for (const r of rs) { const m = S.m[r]; rev[m] = (rev[m] || 0) + S.n[r]; units[m] = (units[m] || 0) + S.q[r]; }
  const top = Object.keys(rev).map(Number).sort((p, q) => rev[q] - rev[p]).slice(0, 10).reverse();
  const order = top.map(m => D.models[m].name);
  const traces = ["Arçelik", "Beko"].map(br => { const ms = top.filter(m => D.models[m].brand === br);
    return { type: "bar", orientation: "h", name: br, marker: { color: BRAND_COLOR[br] }, x: ms.map(m => rev[m]), y: ms.map(m => D.models[m].name),
      customdata: ms.map(m => units[m]), hovertemplate: "%{y}<br>₺%{x:,.0f} · %{customdata:,} units<extra></extra>" }; }).filter(t => t.x.length);
  const lay = merge(layout(title, 360), "xaxis", { tickprefix: "₺", tickformat: "~s" });
  plot(id, traces, merge(lay, "yaxis", { categoryorder: "array", categoryarray: order }));
}
function chartBundles(id, rs, title) {
  const bids = new Set(); for (const r of rs) if (S.b[r]) bids.add(S.b[r]);
  const order = { "Washing Machine": 0, "Dryer": 1, "Refrigerator": 2, "Dishwasher": 3, "Oven": 4 }, lines = {};
  for (let r = 0; r < N; r++) if (S.b[r] && bids.has(S.b[r])) (lines[S.b[r]] = lines[S.b[r]] || []).push(r);
  const combos = {};
  for (const ls of Object.values(lines)) {
    ls.sort((p, q) => order[D.models[S.m[p]].cat] - order[D.models[S.m[q]].cat]);
    const kind = S.bt[ls[0]] === 1 ? "Washer+Dryer" : "Kitchen Set", key = kind + ": " + ls.map(r => D.models[S.m[r]].name).join(" + ");
    const c = combos[key] = combos[key] || { kind, n: 0, rev: 0 }; c.n++; c.rev += ls.reduce((t, r) => t + S.n[r], 0);
  }
  const top = [];
  for (const kind of ["Washer+Dryer", "Kitchen Set"])
    top.push(...Object.entries(combos).filter(([, c]) => c.kind === kind).sort((p, q) => q[1].n - p[1].n).slice(0, 4));
  top.sort((p, q) => p[1].n - q[1].n);
  if (!top.length) { document.getElementById(id).innerHTML = '<p class="muted" style="padding:14px">No bundles sold for this selection.</p>'; return; }
  plot(id, [{ type: "bar", orientation: "h", x: top.map(t => t[1].n), y: top.map(t => t[0]), marker: { color: C.blue },
    text: top.map(t => t[1].n), textposition: "outside", textfont: { color: C.ink2 }, cliponaxis: false,
    customdata: top.map(t => t[1].rev), hovertemplate: "%{y}<br>%{x} bundles · ₺%{customdata:,.0f}<extra></extra>" }],
    layout(title, 90 + 30 * top.length));
}
function chartRanking(id, staffIdxs, a, b) {
  const att = attainment(staffIdxs, a, b).sort((p, q) => p.pct - q.pct), nBelow = att.filter(x => x.pct < FLAG_PCT).length;
  const lab = x => `${x.name} · ${storeShort(x.store)}`;
  const traces = [["Below 80%", x => x.pct < FLAG_PCT, C.red], ["80% or more", x => x.pct >= FLAG_PCT, C.blue]].map(([name, f, color]) => {
    const d = att.filter(f);
    return { type: "bar", orientation: "h", name, marker: { color }, x: d.map(x => x.pct), y: d.map(lab), text: d.map(x => pct(x.pct)),
      textposition: "outside", textfont: { color: C.ink2 }, cliponaxis: false, customdata: d.map(x => [x.rev, x.target]),
      hovertemplate: "%{y}<br>%{x:.0%} of target<br>₺%{customdata[0]:,.0f} of ₺%{customdata[1]:,.0f}<extra></extra>" }; });
  const lay = layout(`Staff ranking · % of target · ${periodLabel(a, b)} · ${nBelow} below 80%`, 90 + 22 * att.length, {
    shapes: [FLAG_PCT, 1].map(x => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { width: 1, color: x === 1 ? C.axis : C.red } })) });
  merge(lay, "yaxis", { categoryorder: "array", categoryarray: att.map(lab) });
  plot(id, traces, merge(lay, "xaxis", { tickformat: ".0%", range: [0, Math.max(1.25, Math.max(...att.map(x => x.pct)) * 1.12)] }));
}

// ---------------------------------------------------------------- UI pieces
const how = t => `<p class="how">ℹ️ <b>How to read this:</b> ${t}</p>`;
// colour = good/bad; arrow = direction (pass falling=true when a drop is shown, e.g. lower cost)
const delta = (txt, good, falling) => txt ? `<span class="delta ${good ? "up" : "down"}">${(falling ?? !good) ? "↓" : "↑"} ${txt}</span>` : "";
const card = (label, value, d = "", extra = "", tip = "") =>
  `<div><div class="card" title="${esc(tip)}"><div class="l">${label}</div><div class="v">${value}</div>${d}</div>${extra}</div>`;
const badges = list => list.length ? `<div class="badges">${list.map(x => `<span class="badge">🔴 ${esc(x.name)} · ${pct(x.pct)}</span>`).join("")}</div>` : "";
const productNote = () => (st.cats.size || st.brands.size) ? `<p class="how">⚠️ Category/brand filter active: it narrows the breakdowns (category, models, bundles, units, basket). Anything compared with target still uses all products, because targets are set for all products.</p>` : "";

function kpiRow(staffIdxs, a, b, pa, pb, cmp, first) {
  const set = new Set(staffIdxs), all = agg(rows(set, a, b, false)), cur = agg(rows(set, a, b, true));
  const target = targetSum(staffIdxs, a, b), p = target ? all.rev / target : 0, hasPrev = pa >= 0;
  const prev = hasPrev ? agg(rows(set, pa, pb, true)) : null;
  const att = attainment(staffIdxs, a, b), below = att.filter(x => x.pct < FLAG_PCT).sort((x, y) => x.pct - y.pct);
  const tip = hasPrev ? `Delta compares with ${periodLabel(pa, pb)}.` : "No comparison: the data doesn't cover the previous period.";
  return `<div class="row">` +
    (first || card("Sales", fmtTry(all.rev), "", "", "Net sales, all products.")) +
    card("% of target", pct(p), delta(sgn(p - 1) + " vs target", p >= 1), "", `${tl(all.rev)} sold vs ${tl(target)} pro-rated target.`) +
    card("Units sold", cur.units.toLocaleString("en-US"), hasPrev ? delta(`${cur.units - prev.units >= 0 ? "+" : ""}${(cur.units - prev.units).toLocaleString("en-US")} vs ${cmp}`, cur.units >= prev.units) : "", "", tip) +
    card("Avg basket value", fmtTry(cur.basket), hasPrev && prev.basket ? delta(sgn(cur.basket / prev.basket - 1, 1) + " vs " + cmp, cur.basket >= prev.basket) : "", "",
         "Net revenue ÷ number of transactions (a bundle counts as one basket). " + tip) +
    card("Staff below 80%", `${below.length} of ${att.length}`, "", badges(below), "Staff whose sales in this period are under 80% of their pro-rated target.") +
    `</div>`;
}

// ---------------------------------------------------------------- pages
function pageMorning(M) {
  const ids = scopeStaff(), set = new Set(ids), today = st.end, ms = monthStart(today);
  const pms = monthStart(ms - 1), pme = Math.min(pms + (today - ms), ms - 1);
  const pre = st.start - 1, prs = pre - (st.end - st.start);
  const tTarget = targetSum(ids, today, today), tRev = agg(rows(set, today, today, false)).rev;
  const first = card("Today's sales", fmtTry(tRev), tTarget ? delta(sgn(tRev / tTarget - 1) + " vs daily target", tRev >= tTarget) : "", "",
                     `${fmtD(today)}. Daily target ${fmtTry(tTarget)} (monthly target ÷ days in month).`);
  const range = periodLabel(st.start, st.end);
  M.innerHTML = `<h1>Morning Screen</h1>` +
    how(`Top cards: <b>${fmtD(today)}</b> (“today”) and its month so far; second row: the whole selected date range; targets are pro-rated by day; chart titles state their period; red = below 80% of target; ⚠️ = the day-15 model expects them to finish below 80%.`) +
    productNote() +
    `<h3>📅 Today & this month · ${periodLabel(ms, today)}</h3>` + kpiRow(ids, ms, today, pms, pme, MON[dayDate(pms).getUTCMonth()], first) +
    `<h3>🗓️ Selected range · ${range}</h3>` + kpiRow(ids, st.start, st.end, prs >= 0 ? prs : -1, pre, "prev. period") +
    earlyWarning(ids) +
    `<div class="grid2"><div id="c_trend" class="chart"></div><div id="c_cat" class="chart"></div></div>
     <div class="grid2e"><div><div class="f muted" style="margin-bottom:6px">Ranking period</div>
       <div class="seg" style="margin-bottom:10px"><button data-r="month" class="${st.rank === "month" ? "on" : ""}">This month</button><button data-r="range" class="${st.rank === "range" ? "on" : ""}">Selected range</button></div>
       <div id="c_rank" class="chart"></div></div>
       <div><div id="c_models" class="chart"></div><div style="height:16px"></div><div id="c_bundles" class="chart"></div></div></div>`;
  const prodRows = rows(set, st.start, st.end, true);
  chartTrend("c_trend", ids, st.start, st.end, `Monthly sales vs target · ${range}`);
  chartCategory("c_cat", prodRows, `Sales by category · ${range}`);
  chartRanking("c_rank", ids, st.rank === "month" ? ms : st.start, st.end);
  chartTopModels("c_models", prodRows, `Top 10 models by revenue · ${range}`);
  chartBundles("c_bundles", prodRows, `Top bundles per type · number sold · ${range}`);
  M.querySelectorAll(".seg button").forEach(b => b.onclick = () => { st.rank = b.dataset.r; render(); });
  const ew = M.querySelector("#ew_watch"); if (ew) ew.onchange = () => { st.showWatch = ew.checked; render(); };
  M.querySelectorAll("tbody tr.click").forEach(tr => tr.onclick = () => { st.sel = +tr.dataset.s; goPage("detail"); });
}

function earlyWarning(ids) {
  const today = st.end, title = `<h3>⚠️ Early warning · ${fmtM(mKey(today)).replace(/^(\w+)/, m => ({Jan:"January",Feb:"February",Mar:"March",Apr:"April",May:"May",Jun:"June",Jul:"July",Aug:"August",Sep:"September",Oct:"October",Nov:"November",Dec:"December"})[m])} · flagged at day ${RISK_DAY}</h3>`;
  const r = monthRisk();
  if (!r.map) return title + `<div class="info">${r.why}</div>`;
  const scope = ids.filter(s => r.map[s]), flagged = scope.filter(s => r.map[s].f);
  const cnt = t => flagged.filter(s => r.map[s].tier === t).length;
  const mtd = Object.fromEntries(attainment(ids, monthStart(today), today).map(x => [x.s, x.pct]));
  const list = flagged.filter(s => st.showWatch || r.map[s].tier !== "Watch").sort((a, b) => r.map[b].p - r.map[a].p);
  const tm = D.risk.months[mKey(today)].trained;
  return title + `<p class="how">${flagged.length} of ${scope.length} staff flagged (risk ≥ ${pct(D.risk.threshold)}, the cost-based threshold):
      <b>${cnt("High")} High</b> (≥ 50%), <b>${cnt("Elevated")} Elevated</b> (20–50%), ${cnt("Watch")} Watch. Model: ${esc(D.risk.model)},
      retrained through ${fmtM(tm)}. Call High first.</p>
    <label style="font-size:13px;color:var(--ink2)"><input type="checkbox" id="ew_watch" ${st.showWatch ? "checked" : ""}> Show Watch tier too</label>` +
    (list.length ? `<div class="tbl" style="margin-top:8px;max-height:420px"><table><thead><tr><th>Risk tier</th><th>Name</th><th>Store</th>
      <th>Mid-month risk</th><th class="n">Pace at day ${RISK_DAY}</th><th>Phase-1 flag at day 15</th><th class="n">MTD % (${fmtD(today, false)})</th></tr></thead><tbody>` +
      list.map(s => { const x = r.map[s]; return `<tr class="click" data-s="${s}"><td>${TIER[x.tier]}</td><td>${esc(D.staff[s].name)}</td>
        <td>${esc(D.stores[D.staff[s].store].name)}</td><td><span class="bar" style="width:${Math.round(x.p * 90)}px"></span>${pct(x.p)}</td>
        <td class="n">${pct(x.pace)}</td><td>${x.base ? "🔴 &lt;80% pace" : ""}</td><td class="n">${pct(mtd[s] ?? 0)}</td></tr>`; }).join("") +
      `</tbody></table></div>` : `<div class="info">Nobody in the High or Elevated tier this month.</div>`);
}

function pageStaff(M) {
  const ids = scopeStaff(), set = new Set(ids), ms = monthStart(st.end);
  const att = attainment(ids, st.start, st.end), mtd = Object.fromEntries(attainment(ids, ms, st.end).map(x => [x.s, x.pct]));
  const prod = {}; for (const s of ids) prod[s] = { u: 0, rev: 0, tx: new Set() };
  for (const r of rows(set, st.start, st.end, true)) { const p = prod[S.s[r]]; p.u += S.q[r]; p.rev += S.n[r]; p.tx.add(S.t[r]); }
  const risk = monthRisk();
  let list = att.map(x => Object.assign(x, { risk: risk.map?.[x.s]?.p ?? -1, rflag: risk.map?.[x.s]?.tier ?? "", mtd: mtd[x.s], role: D.staff[x.s].role, id: D.staff[x.s].id, city: D.stores[x.store].city,
    storeName: D.stores[x.store].name, units: prod[x.s].u, baskets: prod[x.s].tx.size, basket: prod[x.s].tx.size ? prod[x.s].rev / prod[x.s].tx.size : 0 }));
  const q = st.search.trim().toLowerCase();
  if (q) list = list.filter(x => [x.name, x.storeName, x.city, x.role].join(" ").toLowerCase().includes(q));
  list.sort((p, r) => { const a = p[st.sortKey], b = r[st.sortKey]; return (a > b ? 1 : a < b ? -1 : 0) * st.sortDir; });
  const cols = [["flag", "Below 80%"], ["rflag", "Risk flag"], ["risk", `Mid-month risk (${MON[dayDate(st.end).getUTCMonth()]})`, 1], ["id", "ID"], ["name", "Name"], ["storeName", "Store"], ["city", "City"], ["role", "Role"], ["rev", "Sales (₺)", 1],
    ["target", "Target (₺)", 1], ["pct", "% of target", 1], ["mtd", `MTD % (${MON[dayDate(st.end).getUTCMonth()]})`, 1], ["units", "Units", 1],
    ["baskets", "Baskets", 1], ["basket", "Avg basket (₺)", 1]];
  const cell = (x, k) => ({ flag: x.pct < FLAG_PCT ? "🔴 &lt;80%" : "", rev: tl(x.rev).slice(1), target: tl(x.target).slice(1), pct: pct(x.pct),
    mtd: pct(x.mtd), basket: tl(x.basket).slice(1), units: x.units, baskets: x.baskets,
    rflag: TIER[x.rflag], risk: x.risk < 0 ? "–" : pct(x.risk) })[k] ?? esc(x[k]);
  M.innerHTML = `<h1>👥 Staff</h1>` + how(`One row per staff member for the selected date range; click a column header to sort, type to search, click a row to open their detail page; red rows are below 80% of target; “Mid-month risk” is the day-15 model's chance they finish the month below 80%.`) +
    productNote() + (risk.map ? "" : `<p class="how">Mid-month risk: ${risk.why}</p>`) + `<input type="search" id="q" placeholder="Search name, store, city or role…" value="${esc(st.search)}" style="margin-bottom:12px">` +
    `<div class="tbl"><table><thead><tr>${cols.map(([k, l, n]) => `<th data-k="${k}" class="${n ? "n" : ""}">${l}${st.sortKey === k ? (st.sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead><tbody>` +
    list.map(x => `<tr class="click ${x.pct < FLAG_PCT ? "flag" : ""}" data-s="${x.s}">${cols.map(([k, , n]) => `<td class="${n ? "n" : ""}">${cell(x, k)}</td>`).join("")}</tr>`).join("") +
    `</tbody></table></div>`;
  const qi = M.querySelector("#q"); qi.oninput = () => { st.search = qi.value; render(); const n = document.getElementById("q"); n.focus(); n.setSelectionRange(n.value.length, n.value.length); };
  M.querySelectorAll("th").forEach(th => th.onclick = () => { const k = th.dataset.k; if (k === "flag" || k === "rflag") return;
    st.sortDir = st.sortKey === k ? -st.sortDir : 1; st.sortKey = k; render(); });
  M.querySelectorAll("tbody tr").forEach(tr => tr.onclick = () => { st.sel = +tr.dataset.s; goPage("detail"); });
}

function pageDetail(M) {
  const s = st.sel, p = D.staff[s], set = new Set([s]), ms = monthStart(st.end);
  const period = attainment([s], st.start, st.end)[0], mtd = attainment([s], ms, st.end)[0];
  const prodRows = rows(set, st.start, st.end, true), basket = agg(prodRows).basket;
  const storeStaff = D.staff.map((x, i) => i).filter(i => D.staff[i].store === p.store);
  const rank = attainment(storeStaff, st.start, st.end).sort((a, b) => b.pct - a.pct).findIndex(x => x.s === s) + 1;
  const opts = D.staff.map((x, i) => i).sort((a, b) => D.staff[a].name.localeCompare(D.staff[b].name, "tr"))
    .map(i => `<option value="${i}" ${i === s ? "selected" : ""}>${esc(D.staff[i].name)} — ${esc(D.stores[D.staff[i].store].name)}</option>`).join("");
  const recent = prodRows.slice().sort((a, b) => S.d[b] - S.d[a] || b - a).slice(0, 25);
  const hire = new Date(p.hire + "T00:00:00Z");
  const rk = monthRisk(), me = rk.map?.[s];
  const riskLine = !rk.map ? `<p class="how">Mid-month risk: ${rk.why}</p>` : me && me.tier
    ? `<div class="warn">${TIER[me.tier]} · Mid-month risk for ${fmtM(mKey(st.end))}: <b>${pct(me.p)}</b> chance of finishing below 80% (pace at day 15: ${pct(me.pace)}).</div>`
    : me ? `<p class="how">✅ Mid-month risk for ${fmtM(mKey(st.end))}: ${pct(me.p)} · not flagged.</p>` : "";
  M.innerHTML = `<h1>🧑‍💼 Staff detail</h1>` +
    how("Everything here is for one staff member over the selected date range (category/brand filters narrow the breakdowns only); the red banner appears when they are below 80% of target.") +
    `<label class="f">Staff member</label><select id="who">${opts}</select>` +
    `<p><b>${esc(p.name)}</b> · ${esc(p.role)} · ${esc(D.stores[p.store].name)}, ${esc(D.stores[p.store].city)} · hired ${MON[hire.getUTCMonth()]} ${hire.getUTCFullYear()}</p>` +
    (period.pct < FLAG_PCT ? `<div class="banner">🔴 Below 80% of target for the selected period (${pct(period.pct)}).</div>` : "") + riskLine + productNote() +
    `<div class="row">` + card("Sales (period)", fmtTry(period.rev)) + card("% of target (period)", pct(period.pct), delta(sgn(period.pct - 1) + " vs target", period.pct >= 1)) +
    card(`MTD % of target (${MON[dayDate(st.end).getUTCMonth()]})`, pct(mtd.pct), delta(sgn(mtd.pct - 1) + " vs target", mtd.pct >= 1)) +
    card("Avg basket (period)", fmtTry(basket)) + card("Rank in store", `${rank} of ${storeStaff.length}`, "", "", "By % of target over the selected period.") + `</div>` +
    `<div class="grid2"><div id="d_trend" class="chart"></div><div id="d_cat" class="chart"></div></div>
     <div class="grid2" style="grid-template-columns:2fr 3fr"><div id="d_models" class="chart"></div><div><b>Latest transactions</b>
     <div class="tbl" style="margin-top:8px;max-height:360px"><table><thead><tr><th>Date</th><th>Txn</th><th>Model</th><th>Category</th><th class="n">Qty</th><th class="n">Discount</th><th class="n">Net (₺)</th><th>Bundle</th></tr></thead><tbody>` +
    recent.map(r => { const m = D.models[S.m[r]], d = dayDate(S.d[r]);
      return `<tr><td>${String(d.getUTCDate()).padStart(2, "0")}.${String(d.getUTCMonth() + 1).padStart(2, "0")}.${d.getUTCFullYear()}</td><td>T${String(S.t[r]).padStart(6, "0")}</td><td>${esc(m.name)}</td><td>${esc(m.cat)}</td><td class="n">${S.q[r]}</td><td class="n">${S.disc[r]}%</td><td class="n">${tl(S.n[r]).slice(1)}</td><td>${["", "Washer+Dryer", "Kitchen Set"][S.bt[r]]}</td></tr>`; }).join("") +
    `</tbody></table></div></div></div>`;
  chartTrend("d_trend", [s], st.start, st.end, "Monthly sales vs target");
  chartCategory("d_cat", prodRows, "Sales by category");
  chartTopModels("d_models", prodRows, "Top 10 models by revenue");
  M.querySelector("#who").onchange = e => { st.sel = +e.target.value; render(); };
}

function pageRival(M) {
  const ENERGY = "ABCDEFG", gap = m => m.price / m.rival.price - 1;
  let pick = D.models.map((m, i) => i).filter(prodOk); if (!pick.length) pick = D.models.map((m, i) => i);
  pick.sort((a, b) => { const x = D.models[a], y = D.models[b]; return x.brand.localeCompare(y.brand) || x.cat.localeCompare(y.cat) || x.price - y.price; });
  if (!pick.includes(st.model)) st.model = pick[0];
  const m = D.models[st.model], r = m.rival, g = gap(m), flag = Math.abs(g) > RIVAL_GAP_FLAG;
  let units = 0; for (let i = 0; i < N; i++) if (S.m[i] === st.model && S.d[i] >= st.start && S.d[i] <= st.end) units += S.q[i];
  const better = (o, t, low) => o === t ? "Tie" : ((o < t) === !!low ? "✅ Ours" : `❌ ${esc(r.brand)}`);
  const specs = [["Model", m.name, r.name, ""], ["Brand", m.brand, r.brand, ""], [`Capacity (${m.unit})`, m.cap, r.cap, better(m.cap, r.cap)],
    ["Energy class", m.energy, r.energy, better(ENERGY.indexOf(m.energy), ENERGY.indexOf(r.energy), true)],
    ["Noise (dB)", m.noise, r.noise, better(m.noise, r.noise, true)], ["Warranty (years)", m.warranty, r.warranty, better(m.warranty, r.warranty)],
    ["List price (₺)", tl(m.price).slice(1), tl(r.price).slice(1), better(m.price, r.price, true)]];
  const all = D.models.map((x, i) => i).sort((a, b) => gap(D.models[a]) - gap(D.models[b]));
  const byAbs = all.slice().sort((a, b) => Math.abs(gap(D.models[b])) - Math.abs(gap(D.models[a])));
  M.innerHTML = `<h1>⚖️ Compare vs rival</h1>` + how("Our model on the left, its matched competitor on the right; price gap = our price ÷ rival price − 1 (positive = we are dearer); 🔴 marks gaps beyond ±10%.") +
    `<label class="f">Our model</label><select id="mdl">${pick.map(i => `<option value="${i}" ${i === st.model ? "selected" : ""}>${esc(D.models[i].name)}  (${D.models[i].id})</option>`).join("")}</select>` +
    `<div class="row" style="grid-template-columns:repeat(3,1fr);margin-top:14px">` + card("Our price", tl(m.price)) + card(`${esc(r.brand)} price`, tl(r.price)) +
    card("Price gap", sgn(g, 1), "", "", "Our list price ÷ rival list price − 1. Positive = we are more expensive.") + `</div>` +
    (flag ? `<div class="banner">🔴 Price gap over 10%: our model is <b>${pct(Math.abs(g))} ${g > 0 ? "more expensive" : "cheaper"}</b> than the ${esc(r.brand)} equivalent.</div>` : "") +
    `<p class="muted">We sold ${units.toLocaleString("en-US")} units of this model in the selected date range.</p>` +
    `<div class="tbl"><table><thead><tr><th>Spec</th><th>Ours</th><th>Rival</th><th>Advantage</th></tr></thead><tbody>${specs.map(x => `<tr>${x.map(v => `<td>${typeof v === "string" && v.startsWith("✅") || String(v).startsWith("❌") ? v : esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` +
    `<h2>Price gap across all models</h2><div id="r_gap" class="chart"></div>` +
    `<div class="tbl" style="margin-top:16px"><table><thead><tr><th>Our model</th><th>Category</th><th>Rival model</th><th class="n">Our price (₺)</th><th class="n">Rival price (₺)</th><th class="n">Gap</th><th>Flag</th></tr></thead><tbody>` +
    byAbs.map(i => { const x = D.models[i], gg = gap(x); return `<tr><td>${esc(x.name)}</td><td>${esc(x.cat)}</td><td>${esc(x.rival.name)}</td><td class="n">${tl(x.price).slice(1)}</td><td class="n">${tl(x.rival.price).slice(1)}</td><td class="n">${sgn(gg, 1)}</td><td>${Math.abs(gg) > RIVAL_GAP_FLAG ? "🔴 &gt; 10%" : ""}</td></tr>`; }).join("") +
    `</tbody></table></div>`;
  const lab = i => `${D.models[i].name} vs ${D.models[i].rival.brand}`;
  const traces = [["Gap beyond ±10%", i => Math.abs(gap(D.models[i])) > RIVAL_GAP_FLAG, C.red], ["Within ±10%", i => Math.abs(gap(D.models[i])) <= RIVAL_GAP_FLAG, C.blue]]
    .map(([name, f, color]) => { const d = all.filter(f); return { type: "bar", orientation: "h", name, marker: { color }, x: d.map(i => gap(D.models[i])), y: d.map(lab),
      hovertemplate: "%{y}<br>Gap %{x:+.1%}<extra></extra>" }; });
  const lay = layout("Our price vs rival (positive = we are more expensive)", 90 + 20 * all.length, {
    shapes: [-RIVAL_GAP_FLAG, RIVAL_GAP_FLAG, 0].map(x => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { width: 1, color: x ? C.red : C.axis } })) });
  merge(lay, "yaxis", { categoryorder: "array", categoryarray: all.map(lab) });
  plot("r_gap", traces, merge(lay, "xaxis", { tickformat: "+.0%" }));
  M.querySelector("#mdl").onchange = e => { st.model = +e.target.value; render(); };
}

function pageSegments(M) {
  const g = D.seg;
  if (!g) { M.innerHTML = `<h1>🧩 Segments</h1><div class="info">No segments in this build (run models/store_segments.py, then rebuild).</div>`; return; }
  const chosen = g.k_scan.find(r => r.chosen), k = chosen.k;
  const cards = g.summary.slice().sort((a, b) => b.total_sales_try - a.total_sales_try).map(r => `<div class="segcard">
      <div class="t">${esc(r.segment_name)}</div>
      <div>${r.stores} stores · <b>${fmtTry(r.total_sales_try)}</b> sales (${pct(r.sales_share)} of total) · avg price ${fmtTry(r.avg_selling_price)} · discount ${pct(r.discount_rate, 1)}</div>
      <p>🎯 <b>Recommended:</b> ${esc(r.recommended_action)}</p><div class="muted" style="font-size:13px">Stores: ${esc(r.store_list)}</div></div>`).join("");
  const rowsHtml = g.stores.slice().sort((a, b) => a.segment_name.localeCompare(b.segment_name) || b.total_sales_try - a.total_sales_try).map(x =>
    `<tr><td>${esc(x.segment_name)}</td><td>${esc(x.store_name)}</td><td>${esc(x.city)}</td><td class="n">${tl(x.total_sales_try).slice(1)}</td>
     <td class="n">${tl(x.avg_selling_price).slice(1)}</td><td class="n">${pct(x.discount_rate, 1)}</td><td class="n">${(x.bundle_washer_dryer * 100).toFixed(1)}</td>
     <td class="n">${(x.bundle_kitchen_set * 100).toFixed(1)}</td><td class="n">${sgn(x.unit_growth_yoy)}</td><td class="n">${x.silhouette.toFixed(2)}</td></tr>`).join("");
  M.innerHTML = `<h1>🧩 Segments</h1>` + how("Stores grouped by how they sell (category mix, bundles, price, discount, growth, volume) over the whole period; each card is one segment with its stores and one recommended action; sidebar filters don't apply here.") +
    `<div class="row" style="grid-template-columns:repeat(3,1fr)">` + card("Segments", k) + card("Stores", g.summary.reduce((t, r) => t + r.stores, 0)) +
    card("Silhouette (separation)", chosen.silhouette.toFixed(2), "", "", "−1 to 1; above ~0.25 means the segments are reasonably distinct.") + `</div>` +
    (g.choice ? `<p class="how"><b>Why ${k} segments:</b> ${esc(g.choice)}</p>` : "") +
    `<div class="segcards">${cards}</div><div class="grid2e"><div id="s_elbow" class="chart"></div><div id="s_sil" class="chart"></div></div>` +
    `<h3>All stores</h3><div class="tbl"><table><thead><tr><th>Segment</th><th>Store</th><th>City</th><th class="n">Sales (₺)</th><th class="n">Avg price (₺)</th>
     <th class="n">Discount</th><th class="n">W+D per 100 baskets</th><th class="n">Kitchen sets per 100</th><th class="n">Unit growth (YoY)</th><th class="n">Fit</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
  for (const [id, key, title] of [["s_elbow", "inertia", "Elbow · within-segment spread (lower = tighter)"], ["s_sil", "silhouette", "Silhouette · separation (higher = better)"]]) {
    const ks = g.k_scan.map(r => r.k), ys = g.k_scan.map(r => r[key]);
    plot(id, [{ type: "scatter", mode: "lines+markers", x: ks, y: ys, name: key, line: { color: C.blue, width: 2 }, marker: { size: 9, color: C.blue, line: { color: C.surface, width: 2 } },
               customdata: g.k_scan.map(r => r.sizes), hovertemplate: "k = %{x}<br>%{y:.3f}<br>segment sizes %{customdata}<extra></extra>" },
              { type: "scatter", mode: "markers", x: [k], y: [chosen[key]], name: `chosen k = ${k}`, hoverinfo: "skip",
                marker: { size: 18, color: "rgba(0,0,0,0)", line: { color: C.red, width: 2 } } }],
         merge(layout(title, 320), "xaxis", { title: { text: "k (number of segments)" }, dtick: 1 }));
  }
}

function pageModel(M) {
  const e = D.ew;
  if (!e) { M.innerHTML = `<h1>🎯 Model</h1><div class="info">No model results in this build (run models/early_warning.py, then rebuild).</div>`; return; }
  const res = e.test_results, bk = Object.keys(res).find(k => k.startsWith("Baseline")), fk = Object.keys(res).find(k => k.startsWith(e.final_model));
  const b = res[bk], m = res[fk], tm = e.test_months;
  const table = Object.entries(res).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="n">${v.precision.toFixed(2)}</td><td class="n">${v.recall.toFixed(2)}</td>
      <td class="n">${v.f1.toFixed(2)}</td><td class="n">${v.flagged}</td><td class="n">${tl(v.total_cost).slice(1)}</td></tr>`).join("");
  const cms = Object.entries(e.confusion).map(([name, cm]) => {
    const cost = (cm[0][1] + cm[1][1]) * e.cost_coaching + cm[1][0] * e.cost_missed;
    return `<p><b>${esc(name)}</b> · cost ${fmtTry(cost)}</p><div class="tbl"><table><thead><tr><th></th><th class="n">Not flagged</th><th class="n">Flagged</th></tr></thead><tbody>
      <tr><td>Made ≥ 80%</td><td class="n">${cm[0][0]}</td><td class="n">${cm[0][1]}</td></tr><tr><td>Missed 80%</td><td class="n">${cm[1][0]}</td><td class="n">${cm[1][1]}</td></tr></tbody></table></div>`; }).join("");
  const tabs = [["false_positives", "False alarms (flagged, but made 80%)"], ["false_negatives", "Missed at-risk (not flagged, finished < 80%)"], ["baseline_misses", "Phase-1 rule misses (did the model catch them?)"]];
  const wrong = e[st.wrongTab] || [], byId = Object.fromEntries(D.staff.map(p => [p.id, p.name]));
  M.innerHTML = `<h1>🎯 Model</h1>` + how(`On day ${e.cutoff_day} the model predicts who will finish below 80% of target; it is compared with the phase-1 rule on ${tm.length} held-out months (${tm[0]} … ${tm[tm.length - 1]}) it never saw; cost = ₺${e.cost_missed.toLocaleString("en-US")} per missed at-risk person + ₺${e.cost_coaching.toLocaleString("en-US")} per coaching.`) +
    `<div class="row">` + card("Model cost (test)", fmtTry(m.total_cost), delta(sgn(m.total_cost / b.total_cost - 1) + " vs rule", m.total_cost <= b.total_cost, m.total_cost < b.total_cost)) +
    card("Phase-1 rule cost (test)", fmtTry(b.total_cost)) + card("Recall (caught at-risk)", pct(m.recall), delta(sgn(m.recall - b.recall) + " vs rule", m.recall >= b.recall)) +
    card("Precision (flags right)", pct(m.precision), delta(sgn(m.precision - b.precision) + " vs rule", m.precision >= b.precision)) +
    card("Threshold (cost-based)", e.threshold.toFixed(2), "", "", `Chosen on validation months. Break-even = ${e.cost_coaching} ÷ ${e.cost_missed} = ${(e.cost_coaching / e.cost_missed).toFixed(2)}.`) + `</div>` +
    `<p class="how">Chosen model: <b>${esc(e.final_model)}</b> (picked on validation cost, before looking at test). Test set: ${e.n_test} staff-months, ${e.n_test_missed} actually finished below 80%.</p>` +
    `<div class="tbl"><table><thead><tr><th>Approach</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1</th><th class="n">Flagged</th><th class="n">Total cost (₺)</th></tr></thead><tbody>${table}</tbody></table></div>` +
    `<div class="seg" style="margin:16px 0 8px"><button data-c="val" class="${st.costView === "val" ? "on" : ""}">Validation months (threshold chosen here)</button><button data-c="test" class="${st.costView === "test" ? "on" : ""}">Test months</button></div>
     <div id="m_cost" class="chart"></div>
     <div class="grid2" style="grid-template-columns:2fr 3fr"><div><h3>Confusion matrices (test)</h3>${cms}</div><div id="m_imp" class="chart"></div></div>
     <h3>Where the model was wrong (test)</h3><div class="tabs">${tabs.map(([k, l]) => `<button data-w="${k}" class="${st.wrongTab === k ? "on" : ""}">${l}</button>`).join("")}</div>` +
    (wrong.length ? `<div class="tbl" style="margin-top:8px"><table><thead><tr><th>Name</th><th>Store</th><th>Month</th><th class="n">Model risk</th><th class="n">Pace at day 15</th><th class="n">Last month</th><th class="n">Tenure (months)</th><th class="n">Actual finish</th></tr></thead><tbody>` +
      wrong.map(w => `<tr><td>${esc(byId[w.staff_id] || w.staff_id)}</td><td>${esc(w.store_id)}</td><td>${esc(w.month)}</td><td class="n">${pct(w.risk_probability)}</td><td class="n">${pct(w.pace_vs_expected)}</td>
        <td class="n">${w.prev_attainment == null ? "–" : pct(w.prev_attainment)}</td><td class="n">${Math.round(w.tenure_months)}</td><td class="n">${pct(w.attainment)}</td></tr>`).join("") + `</tbody></table></div>`
      : `<div class="info">None in the test months.</div>`);
  const isVal = st.costView === "val", curves = isVal ? e.validation_curves : e.test_curves, base = isVal ? e.validation_baseline_cost : b.total_cost;
  const traces = Object.entries(curves).map(([name, ys], i) => ({ type: "scatter", mode: "lines", x: e.thresholds, y: ys, name, line: { color: [C.blue, C.violet][i], width: 2 },
    hovertemplate: "threshold %{x:.2f}<br>cost ₺%{y:,.0f}<extra>" + name + "</extra>" }));
  traces.push({ type: "scatter", mode: "lines", x: [e.thresholds[0], e.thresholds[e.thresholds.length - 1]], y: [base, base], name: "Phase-1 rule", line: { color: C.red, width: 1.5 }, hoverinfo: "skip" });
  const lay = layout(`Cost curve · ${isVal ? "validation months" : "test months"}`, 360, {
    shapes: [{ type: "line", x0: e.threshold, x1: e.threshold, yref: "paper", y0: 0, y1: 1, line: { width: 1, color: C.ink2 } }],
    annotations: [{ x: e.threshold, y: 1, yref: "paper", text: `chosen ${e.threshold.toFixed(2)}`, showarrow: false, xanchor: "left", yanchor: "top", font: { color: C.ink2, size: 11 } }] });
  merge(lay, "xaxis", { title: { text: "Risk threshold (flag if probability ≥ threshold)" } });
  plot("m_cost", traces, merge(lay, "yaxis", { title: { text: "Total cost" }, tickprefix: "₺", tickformat: "~s" }));
  const imp = Object.entries(e.importance).filter(([, v]) => Math.abs(v) > 1e-4).sort((a, b) => a[1] - b[1]).slice(-10);
  plot("m_imp", [{ type: "bar", orientation: "h", x: imp.map(x => x[1]), y: imp.map(x => x[0]), marker: { color: C.blue },
    hovertemplate: "%{y}<br>drop in average precision %{x:.3f}<extra></extra>" }],
    merge(layout(`Top drivers · ${e.final_model} (permutation importance, test)`, 380), "xaxis", { title: { text: "Drop in average precision when shuffled" } }));
  M.querySelectorAll(".seg button").forEach(x => x.onclick = () => { st.costView = x.dataset.c; render(); });
  M.querySelectorAll(".tabs button").forEach(x => x.onclick = () => { st.wrongTab = x.dataset.w; render(); });
}

// ---------------------------------------------------------------- sidebar
const PAGES = [["morning", "Morning Screen"], ["staff", "👥 Staff"], ["detail", "🧑‍💼 Staff detail"], ["rival", "⚖️ Compare vs rival"],
               ["segments", "🧩 Segments"], ["model", "🎯 Model"]];
function multi(label, key, items) {   // items: [[value, text]]
  const sel = st[key], open = document.querySelector(`details[data-k="${key}"]`)?.open ? "open" : "";
  const sum = sel.size ? `${sel.size} selected` : `All`;
  return `<label class="f">${label}</label><details class="ms" data-k="${key}" ${open}><summary>${sum}</summary><div class="opts">` +
    items.map(([v, t]) => `<label><input type="checkbox" data-k="${key}" value="${esc(v)}" ${sel.has(v) ? "checked" : ""}> ${esc(t)}</label>`).join("") + `</div></details>`;
}
function renderSidebar() {
  document.getElementById("nav").innerHTML = PAGES.map(([k, t]) => `<button data-p="${k}" class="${st.page === k ? "active" : ""}">${t}</button>`).join("");
  document.querySelectorAll("#nav button").forEach(b => b.onclick = () => goPage(b.dataset.p));
  const cities = [...new Set(D.stores.map(s => s.city))].sort();
  const storeOpts = D.stores.map((s, i) => i).filter(i => !st.cities.size || st.cities.has(D.stores[i].city));
  const staffOpts = D.staff.map((p, i) => i).filter(i => storeOpts.includes(D.staff[i].store) && (!st.stores.size || st.stores.has(D.staff[i].store)))
    .sort((a, b) => D.staff[a].name.localeCompare(D.staff[b].name, "tr"));
  const cats = [...new Set(D.models.map(m => m.cat))].sort(), brands = [...new Set(D.models.map(m => m.brand))].sort();
  document.getElementById("filters").innerHTML =
    multi("City", "cities", cities.map(c => [c, c])) + multi("Store", "stores", storeOpts.map(i => [i, D.stores[i].name])) +
    multi("Staff", "staff", staffOpts.map(i => [i, D.staff[i].name])) + multi("Category", "cats", cats.map(c => [c, c])) +
    multi("Brand", "brands", brands.map(b => [b, b])) +
    `<label class="f">Date range</label><input type="date" id="d0" min="${iso(0)}" max="${iso(D.nDays - 1)}" value="${iso(st.start)}">
     <div style="text-align:center;color:var(--muted);font-size:12px">to</div>
     <input type="date" id="d1" min="${iso(0)}" max="${iso(D.nDays - 1)}" value="${iso(st.end)}">`;
  document.getElementById("covers").textContent = `Data covers ${fmtD(0)} – ${fmtD(D.nDays - 1)}. “Today” = the last day of the selected range.`;
  document.querySelectorAll("#filters input[type=checkbox]").forEach(cb => cb.onchange = () => {
    const k = cb.dataset.k, v = ["stores", "staff"].includes(k) ? +cb.value : cb.value;
    cb.checked ? st[k].add(v) : st[k].delete(v);
    // keep the cascade consistent: drop stores/staff that no longer match
    if (k === "cities") for (const s of [...st.stores]) if (st.cities.size && !st.cities.has(D.stores[s].city)) st.stores.delete(s);
    if (k === "cities" || k === "stores") for (const p of [...st.staff]) { const s = D.staff[p].store;
      if ((st.cities.size && !st.cities.has(D.stores[s].city)) || (st.stores.size && !st.stores.has(s))) st.staff.delete(p); }
    render();
  });
  const d0 = document.getElementById("d0"), d1 = document.getElementById("d1");
  const onDate = () => { if (!d0.value || !d1.value) return; let a = dayIdx(d0.value), b = dayIdx(d1.value);
    a = Math.max(0, Math.min(a, D.nDays - 1)); b = Math.max(0, Math.min(b, D.nDays - 1)); if (a > b) [a, b] = [b, a];
    st.start = a; st.end = b; render(); };
  d0.onchange = onDate; d1.onchange = onDate;
}
function render() {
  renderSidebar();
  const M = document.getElementById("main");
  ({ morning: pageMorning, staff: pageStaff, detail: pageDetail, rival: pageRival, segments: pageSegments, model: pageModel })[st.page](M);
}
const goPage = p => { st.page = p; render(); window.scrollTo({ top: 0 }); };
render();
</script>
</body></html>
"""


def main() -> None:
    payload = json.dumps(build_payload(), ensure_ascii=False, separators=(",", ":"))
    html = PAGE.replace("__PLOTLY__", plotly.offline.get_plotlyjs()).replace("__DATA__", payload)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) from {DATA_DIR}")


if __name__ == "__main__":
    main()
