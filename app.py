"""
Arçelik dealer "morning screen" — Streamlit app.

Run:  .venv/bin/streamlit run app.py

Pages
  1. Morning screen     KPI cards + overview charts
  2. Staff              sortable / searchable table; select a row to open the detail page
  3. Staff detail       one person's performance
  4. Compare vs rival   Arçelik/Beko model vs its matched rival, with price-gap flags
  5. Segments           K-Means store segments with recommended actions (models/store_segments.py)
  6. Model              early-warning model vs the phase-1 rule on held-out months (models/early_warning.py)
  7. Ask SarpSergin AI  Gemini chat agent over agent/tools.py (key: GEMINI_API_KEY in st.secrets)

The sidebar filters apply to every sales page. "Today" means the end date of the
selected date range (the dataset ends 2026-10-31, so that is the default "today").
"""

import base64
import hmac
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Arçelik Morning Screen", page_icon="📊", layout="wide")


PLACEHOLDER = "paste-here"


def get_secret(name: str) -> str | None:
    """Read a secret from .streamlit/secrets.toml (or Streamlit Cloud's Secrets), then the environment.

    Returns None when it is missing, empty or still the "paste-here" placeholder, so a template
    secrets file never switches anything on by accident. Never print or log the returned value.
    """
    def real(v):
        return str(v).strip() if v is not None and str(v).strip() not in ("", PLACEHOLDER) else None
    try:
        from_secrets = real(st.secrets.get(name))
    except Exception:          # no secrets.toml at all
        from_secrets = None
    # a placeholder in secrets.toml must not hide a real value set in the environment
    return from_secrets or real(os.environ.get(name))


def require_password() -> None:
    """Show a password screen when APP_PASSWORD is set (secrets.toml, Streamlit Cloud Secrets or env).

    With no real APP_PASSWORD (missing, empty or "paste-here"), the app opens directly.
    """
    expected = get_secret("APP_PASSWORD") or ""
    if not expected or st.session_state.get("authenticated"):
        return
    page_header("Morning Screen")
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Open dashboard"):
            if hmac.compare_digest(entered.encode(), expected.encode()):
                st.session_state.authenticated = True
                st.rerun()
            st.error("Wrong password.")
    st.stop()

REQUIRED_CSVS = ["stores.csv", "staff.csv", "models.csv", "rivals.csv", "sales.csv", "targets.csv"]


def find_data_dir() -> Path:
    """Locate the folder holding the six CSVs, so the repo layout doesn't matter.

    First match wins:
      1. $ARCELIK_DATA_DIR, if set
      2. ~/Desktop/449 Files (the working copy on the author's Mac)
      3. data/ or the folder itself, next to app.py, one level up, or in the working directory
      4. any folder below the working directory / app folder that contains all six CSVs
    """
    if os.environ.get("ARCELIK_DATA_DIR"):
        return Path(os.environ["ARCELIK_DATA_DIR"])
    here, cwd = Path(__file__).resolve().parent, Path.cwd()
    has_all = lambda d: all((d / f).exists() for f in REQUIRED_CSVS)
    candidates = [Path.home() / "Desktop" / "449 Files"]
    for base in (here, here.parent, cwd):
        candidates += [base / "data", base / "Data", base]
    for d in candidates:
        if has_all(d):
            return d
    for base in (cwd, here):
        for hit in sorted(base.rglob("stores.csv")):
            if ".venv" not in hit.parts and has_all(hit.parent):
                return hit.parent
    found = sorted({p.name for base in (here, cwd) for p in base.rglob("*.csv") if ".venv" not in p.parts})
    st.error("**Data files not found.** The app needs these six files together in one folder "
             f"(ideally `data/` next to `app.py`): {', '.join(REQUIRED_CSVS)}.  \n"
             f"CSV files found in the repository: {', '.join(found) or 'none'}.")
    st.stop()


DATA_DIR = find_data_dir()
FLAG_PCT = 0.80        # staff below this share of target are flagged
RIVAL_GAP_FLAG = 0.10  # |price gap| above this is flagged

# ---------------------------------------------------------------------------
# Visual tokens: space-blue dark theme (dark steps of the reference data-viz palette)
# ---------------------------------------------------------------------------
PAGE_BG = "#0b1426"                       # deep space blue page (matches .streamlit/config.toml)
SURFACE = "#101b31"                       # chart surface, one step lighter than the page
INK, INK_2, INK_MUTED = "#e8edf7", "#b8c2d6", "#8a96ad"   # cool near-white text tiers
GRID, AXIS = "#1f2c46", "#33435f"
BURGUNDY = "#8c1d2c"                      # decorative dark-red accents (lines only, never data)
FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
CHART_RED = "#a61e30"                     # dark red for chart marks: Beko and below-threshold flags
SERIES = ["#3987e5", CHART_RED]           # categorical slots 1, 2 (fixed order)
BRAND_COLOR = {"Arçelik": SERIES[0], "Beko": SERIES[1]}  # color follows the entity


def style_fig(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    """Shared chart chrome: quiet hairline grid, system font, legend on top."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK, weight=400), x=0, xanchor="left") if title else None,
        height=height,
        margin=dict(l=8, r=16, t=56 if title else 16, b=8),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK_2, weight=200),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        hoverlabel=dict(bgcolor=PAGE_BG, font_color=INK, bordercolor=AXIS),
        bargap=0.35,
        barcornerradius=4,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont_color=INK_MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont_color=INK_MUTED, automargin=True)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def fmt_try(x: float) -> str:
    """Compact Turkish lira: ₺1.25M / ₺48K / ₺950."""
    if abs(x) >= 1e9:
        return f"₺{x / 1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"₺{x / 1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"₺{x / 1e3:,.0f}K"
    return f"₺{x:,.0f}"


def period_label(start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Short date span for chart titles: '5 Oct 2026', '1–5 Oct 2026', '21 Sep – 5 Oct 2026'."""
    if start == end:
        return f"{end:%-d %b %Y}"
    if (start.year, start.month) == (end.year, end.month):
        return f"{start:%-d}–{end:%-d %b %Y}"
    if start.year == end.year:
        return f"{start:%-d %b} – {end:%-d %b %Y}"
    return f"{start:%-d %b %Y} – {end:%-d %b %Y}"


def how_to_read(text: str) -> None:
    st.caption(f"ℹ️ **How to read this:** {text}")


def inject_styles() -> None:
    """Theme details config.toml can't express: dark-red accents and the header wordmark.

    Burgundy is decorative only (lines and edges); flags always carry a 🔴 icon and label.
    """
    st.markdown(f"""
    <style>
      /* Sidebar: thin burgundy edge and a faint dark-red glow at the top */
      section[data-testid="stSidebar"] {{
        border-right: 1px solid {BURGUNDY};
        background: linear-gradient(180deg, #1f1528 0%, #14213a 22%);
      }}
      /* KPI cards: burgundy top edge */
      div[data-testid="stMetric"] {{ border-top: 3px solid {BURGUNDY} !important; }}
      /* Section headings (##### …): burgundy marker on the left */
      div[data-testid="stMarkdownContainer"] h5 {{
        border-left: 3px solid {BURGUNDY}; padding-left: .6rem; font-weight: 400;
      }}
      /* Page header: title with a burgundy rule underneath */
      .page-header {{ border-bottom: 1px solid {BURGUNDY}; padding-bottom: .4rem; margin-bottom: .6rem; }}
      .page-header h1 {{ margin: 0; padding: 0; font-weight: 300; letter-spacing: -.01em;
                         display: flex; align-items: center; gap: .55rem; }}
      .page-header h1 img {{ width: 2.6rem; height: 2.6rem; border-radius: 50%; margin-right: .7rem; flex: none; }}
      /* App name, fixed in the top-left corner above the sidebar menu */
      .app-brand {{
        position: fixed; top: .95rem; left: 1.25rem; z-index: 999991;
        font-size: 1.05rem; font-weight: 300; color: {INK}; letter-spacing: .01em;
        border-left: 3px solid {BURGUNDY}; padding-left: .55rem;
      }}
      .app-brand b {{ font-weight: 500; }}
    </style>""", unsafe_allow_html=True)


def page_header(title: str, image: Path | None = None) -> None:
    """Page title (optionally with a small round image before it), app name fixed top-left."""
    img = ""
    if image is not None and image.exists():
        img = f'<img src="data:image/png;base64,{base64.b64encode(image.read_bytes()).decode()}" alt="">'
    st.markdown(f'<div class="app-brand"><b>Arçelik</b> Morning Screen</div>'
                f'<div class="page-header"><h1>{img}{title}</h1></div>', unsafe_allow_html=True)


inject_styles()
require_password()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    staff = pd.read_csv(DATA_DIR / "staff.csv").merge(stores[["store_id", "store_name", "city"]], on="store_id")
    models = pd.read_csv(DATA_DIR / "models.csv")
    rivals = pd.read_csv(DATA_DIR / "rivals.csv")

    # Sales lines enriched with store, staff and model attributes
    sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["date"], keep_default_na=False,
                        dtype={"bundle_id": str, "bundle_type": str})
    sales = (sales
             .merge(staff[["staff_id", "full_name", "store_name", "city"]], on="staff_id")
             .merge(models[["model_id", "brand", "category", "model_name"]], on="model_id"))

    # Monthly targets spread evenly over the days of the month, so any date range
    # (partial months, month-to-date, a single day) gets a fair pro-rated target.
    targets = pd.read_csv(DATA_DIR / "targets.csv")
    days = pd.DataFrame({"date": pd.date_range(sales.date.min(), sales.date.max(), freq="D")})
    days["month"] = days.date.dt.strftime("%Y-%m")
    days["days_in_month"] = days.date.dt.days_in_month
    daily_targets = targets.merge(days, on="month")
    daily_targets["target_rev"] = daily_targets.target_revenue_try / daily_targets.days_in_month
    daily_targets["target_units"] = daily_targets.target_units / daily_targets.days_in_month
    daily_targets = daily_targets[["date", "staff_id", "target_rev", "target_units"]]

    return stores, staff, models, rivals, sales, daily_targets


stores, staff, models, rivals, sales, daily_targets = load_data()
DATA_START, DATA_END = sales.date.min().date(), sales.date.max().date()

# ---------------------------------------------------------------------------
# Model outputs (written by models/early_warning.py and models/store_segments.py).
# Looked up in ./data and ./models/output next to app.py, then in the data folder.
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_OUT = APP_DIR / "models" / "output"


def _find(name: str, *folders: Path) -> Path | None:
    for folder in folders:
        if (folder / name).exists():
            return folder / name
    return None


@st.cache_data
def load_model_outputs():
    """Return a dict of model artefacts; any missing file is simply None (pages then explain how to create it)."""
    out = {}
    p = _find("risk_scores.csv", APP_DIR / "data", DATA_DIR)
    out["risk"] = pd.read_csv(p) if p else None
    p = _find("store_segments.csv", APP_DIR / "data", DATA_DIR)
    out["segments"] = pd.read_csv(p) if p else None
    for key, name in [("seg_summary", "segments_summary.csv"), ("k_scan", "segments_k_scan.csv")]:
        p = _find(name, MODEL_OUT, APP_DIR / "data", DATA_DIR)
        out[key] = pd.read_csv(p) if p else None
    p = _find("segments_choice.txt", MODEL_OUT, APP_DIR / "data", DATA_DIR)
    out["seg_choice"] = p.read_text(encoding="utf-8") if p else ""
    p = _find("early_warning_results.json", MODEL_OUT, APP_DIR / "data", DATA_DIR)
    out["ew"] = json.loads(p.read_text(encoding="utf-8")) if p else None
    return out


MODEL = load_model_outputs()
RISK_CUTOFF_DAY = 15


def risk_tier(p: float, threshold: float) -> str:
    """The flag itself is cost-based (p ≥ threshold); tiers rank who to call first."""
    if pd.isna(p) or p < threshold:
        return ""
    return "High" if p >= 0.5 else "Elevated" if p >= 0.2 else "Watch"


TIER_ICON = {"High": "⚠️ High", "Elevated": "⚠️ Elevated", "Watch": "👁 Watch", "": ""}


def month_risk(month: pd.Timestamp, as_of: pd.Timestamp) -> tuple[pd.DataFrame | None, str]:
    """Day-15 risk scores for `month`, as known on `as_of`. Returns (scores or None, reason if None)."""
    if MODEL["risk"] is None:
        return None, "No risk scores yet: run `models/early_warning.py`."
    if as_of.day < RISK_CUTOFF_DAY and as_of.to_period("M") == month.to_period("M"):
        return None, f"Mid-month risk is available from day {RISK_CUTOFF_DAY} of the month ({as_of:%-d %b} is too early)."
    r = MODEL["risk"][MODEL["risk"].month == f"{month:%Y-%m}"].copy()
    if r.empty:
        return None, f"No risk scores for {month:%b %Y} (the model needs 3 months of history first)."
    r["tier"] = [risk_tier(p, t) for p, t in zip(r.risk_probability, r.threshold)]
    return r, ""

# ---------------------------------------------------------------------------
# Sidebar filters (shared by all pages). Location filters cascade:
# city -> store -> staff.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    cities = st.multiselect("City", sorted(stores.city.unique()), placeholder="All cities")
    store_opts = stores[stores.city.isin(cities)] if cities else stores
    store_names = st.multiselect("Store", sorted(store_opts.store_name), placeholder="All stores")
    staff_opts = staff[staff.store_id.isin(store_opts.store_id)]
    if store_names:
        staff_opts = staff_opts[staff_opts.store_name.isin(store_names)]
    people = st.multiselect("Staff", sorted(staff_opts.full_name), placeholder="All staff")
    categories = st.multiselect("Category", sorted(models.category.unique()), placeholder="All categories")
    brands = st.multiselect("Brand", sorted(models.brand.unique()), placeholder="All brands")
    date_range = st.date_input("Date range", value=(DATA_START, DATA_END),
                               min_value=DATA_START, max_value=DATA_END, format="DD.MM.YYYY")
    st.caption(f"Data covers {DATA_START:%d %b %Y} – {DATA_END:%d %b %Y}. "
               "“Today” = the last day of the selected range.")
    st.caption("🧪 **Demo dashboard · synthetic data.** Stores, people, models and prices are invented; "
               "not real Arçelik figures.")
    if get_secret("APP_PASSWORD") and st.session_state.get("authenticated"):
        if st.button("Log out", key="logout"):
            st.session_state.authenticated = False
            st.rerun()

if not isinstance(date_range, tuple) or len(date_range) != 2:
    st.info("Pick an end date for the date range in the sidebar.")
    st.stop()

START, END = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
TODAY = END
MONTH_START = TODAY.replace(day=1)

# Staff in scope after location filters
scope_staff = staff_opts[staff_opts.full_name.isin(people)] if people else staff_opts
STAFF_IDS = set(scope_staff.staff_id)

PRODUCT_FILTERED = bool(categories or brands)


def product_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the sidebar category/brand filters."""
    if categories:
        df = df[df.category.isin(categories)]
    if brands:
        df = df[df.brand.isin(brands)]
    return df


# Two views of the in-scope sales, both ignoring the date range (needed for
# "today", month-to-date and trends):
#   sales_all  - all products: used for anything compared to TARGET, because
#                targets are set per person for all products combined.
#   sales_prod - category/brand filters applied: used for breakdowns (category
#                mix, models, bundles, units, basket value).
sales_all = sales[sales.staff_id.isin(STAFF_IDS)]
sales_prod = product_slice(sales_all)


def in_range(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df.date >= start) & (df.date <= end)]


def targets_for(staff_ids, start, end) -> pd.DataFrame:
    return in_range(daily_targets[daily_targets.staff_id.isin(staff_ids)], start, end)


def attainment_by_staff(sales_df: pd.DataFrame, staff_ids, start, end) -> pd.DataFrame:
    """Revenue, units, baskets and % of pro-rated target per staff member for [start, end]."""
    s = in_range(sales_df, start, end)
    actual = s.groupby("staff_id").agg(revenue=("net_amount_try", "sum"), units=("quantity", "sum"),
                                       baskets=("transaction_id", "nunique"))
    target = targets_for(staff_ids, start, end).groupby("staff_id").agg(target=("target_rev", "sum"))
    out = (staff[staff.staff_id.isin(staff_ids)].set_index("staff_id")
           .join(target).join(actual).fillna({"revenue": 0, "units": 0, "baskets": 0}))
    out["pct"] = out.revenue / out.target
    out["avg_basket"] = out.revenue / out.baskets.where(out.baskets > 0)
    return out.reset_index()


def product_filter_note() -> None:
    if PRODUCT_FILTERED:
        st.caption("⚠️ Category/brand filter active: it narrows the breakdowns (category, models, bundles, "
                   "units, basket). Anything compared with target still uses all products, because "
                   "targets are set for all products.")


# ---------------------------------------------------------------------------
# Reusable charts
# ---------------------------------------------------------------------------
def chart_monthly_trend(sales_df, staff_ids, start, end, title="Monthly sales vs target"):
    """Actual revenue (bars) vs pro-rated target (line), one TRY axis."""
    s = in_range(sales_df, start, end)
    actual = s.groupby(s.date.dt.to_period("M")).net_amount_try.sum()
    t = targets_for(staff_ids, start, end)
    target = t.groupby(t.date.dt.to_period("M")).target_rev.sum()
    df = pd.DataFrame({"actual": actual, "target": target}).fillna(0)
    df["pct"] = df.actual / df.target
    x = df.index.strftime("%b %Y")

    fig = go.Figure()
    fig.add_bar(x=x, y=df.actual, name="Actual sales", marker_color=SERIES[0],
                customdata=df.pct, hovertemplate="Actual: ₺%{y:,.0f}<br>%{customdata:.0%} of target<extra></extra>")
    fig.add_scatter(x=x, y=df.target, name="Target", mode="lines+markers",
                    line=dict(color=INK_2, width=2), marker=dict(size=8, color=INK_2, line=dict(color=SURFACE, width=2)),
                    hovertemplate="Target: ₺%{y:,.0f}<extra></extra>")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickprefix="₺", tickformat="~s")
    show(style_fig(fig, 340, title))


def chart_category(sales_df, title="Sales by category"):
    by_cat = sales_df.groupby("category").agg(revenue=("net_amount_try", "sum"), units=("quantity", "sum"))
    by_cat = by_cat.sort_values("revenue")
    share = by_cat.revenue / by_cat.revenue.sum()
    fig = go.Figure(go.Bar(
        x=by_cat.revenue, y=by_cat.index, orientation="h", marker_color=SERIES[0],
        text=[f"{p:.0%}" for p in share], textposition="outside", textfont_color=INK_2, cliponaxis=False,
        customdata=by_cat.units, hovertemplate="%{y}<br>₺%{x:,.0f} · %{customdata:,} units<extra></extra>"))
    fig.update_xaxes(tickprefix="₺", tickformat="~s")
    show(style_fig(fig, 300, title))


def chart_top_models(sales_df, n=10, title="Top 10 models by revenue"):
    top = (sales_df.groupby(["model_name", "brand"])
           .agg(revenue=("net_amount_try", "sum"), units=("quantity", "sum"))
           .reset_index().nlargest(n, "revenue").sort_values("revenue"))
    fig = go.Figure()
    for brand in ["Arçelik", "Beko"]:  # fixed order so colors never move
        d = top[top.brand == brand]
        if d.empty:
            continue
        fig.add_bar(x=d.revenue, y=d.model_name, orientation="h", name=brand, marker_color=BRAND_COLOR[brand],
                    customdata=d.units, hovertemplate="%{y}<br>₺%{x:,.0f} · %{customdata:,} units<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=top.model_name)
    fig.update_xaxes(tickprefix="₺", tickformat="~s")
    show(style_fig(fig, 360, title))


# ---------------------------------------------------------------------------
# Page 1 — Morning screen
# ---------------------------------------------------------------------------
def kpi_row(start, end, prev_start, prev_end, compare_label, first_card=None):
    """Five KPI cards for [start, end].

    Sales vs target and the below-80% count use all products (targets cover all
    products); units and basket value follow the category/brand filters. Deltas
    on units and basket compare with [prev_start, prev_end], if the data covers it.
    """
    rev = in_range(sales_all, start, end).net_amount_try.sum()
    target = targets_for(STAFF_IDS, start, end).target_rev.sum()
    pct = rev / target if target else 0
    cur = in_range(sales_prod, start, end)
    has_prev = prev_start >= pd.Timestamp(DATA_START)
    prev = in_range(sales_prod, prev_start, prev_end) if has_prev else cur.iloc[0:0]
    units, prev_units = int(cur.quantity.sum()), int(prev.quantity.sum())
    basket = cur.net_amount_try.sum() / max(cur.transaction_id.nunique(), 1)
    prev_basket = prev.net_amount_try.sum() / max(prev.transaction_id.nunique(), 1)
    att = attainment_by_staff(sales_all, STAFF_IDS, start, end)
    below = att[att.pct < FLAG_PCT].sort_values("pct")
    compare_help = (f"Delta compares with {period_label(prev_start, prev_end)}." if has_prev
                    else "No comparison: the data doesn't cover the previous period.")

    c1, c2, c3, c4, c5 = st.columns(5)
    card = dict(border=True, height=128)  # fixed height so cards line up with or without a delta
    if first_card:   # e.g. "Today's sales" on the this-month row
        label, value, delta, help_text = first_card
        c1.metric(label, value, delta, **card, help=help_text)
    else:
        c1.metric("Sales", fmt_try(rev), **card, help="Net sales, all products.")
    c2.metric("% of target", f"{pct:.0%}", f"{pct - 1:+.0%} vs target", **card,
              help=f"{fmt_try(rev)} sold vs {fmt_try(target)} pro-rated target.")
    c3.metric("Units sold", f"{units:,}", **card, help=compare_help,
              delta=f"{units - prev_units:+,} vs {compare_label}" if has_prev else None)
    c4.metric("Avg basket value", fmt_try(basket), **card,
              help="Net revenue ÷ number of transactions (a bundle counts as one basket). " + compare_help,
              delta=f"{basket / prev_basket - 1:+.1%} vs {compare_label}" if has_prev and prev_basket else None)
    c5.metric("Staff below 80%", f"{len(below)} of {len(att)}", **card,
              help="Staff whose sales in this period are under 80% of their pro-rated target.")
    if len(below):
        c5.markdown(" ".join(f":red-badge[🔴 {n} · {p:.0%}]" for n, p in zip(below.full_name, below.pct)))


def page_overview():
    page_header("Morning Screen")
    how_to_read(f"Top cards: **{TODAY:%d %b %Y}** (“today”) and its month so far; second row: the whole "
                "selected date range; targets are pro-rated by day; chart titles state their period; "
                "red = below 80% of target; ⚠️ = the day-15 model expects them to finish below 80%.")
    product_filter_note()

    s_range = in_range(sales_prod, START, END)      # breakdowns over the selected range

    # --- KPI cards: one row for today / this month, one for the selected range ---
    # "This month" compares with the same days of last month; the selected range
    # compares with the equally long period right before it.
    prev_m_start = MONTH_START - pd.DateOffset(months=1)
    prev_m_end = min(prev_m_start + (TODAY - MONTH_START), MONTH_START - pd.Timedelta(days=1))
    prev_r_end = START - pd.Timedelta(days=1)
    prev_r_start = prev_r_end - (END - START)

    today_target = targets_for(STAFF_IDS, TODAY, TODAY).target_rev.sum()
    today_rev = sales_all.loc[sales_all.date == TODAY, "net_amount_try"].sum()

    st.markdown(f"##### 📅 Today & this month · {period_label(MONTH_START, TODAY)}")
    kpi_row(MONTH_START, TODAY, prev_m_start, prev_m_end, compare_label=f"{prev_m_start:%b}",
            first_card=("Today's sales", fmt_try(today_rev),
                        f"{today_rev / today_target - 1:+.0%} vs daily target" if today_target else None,
                        f"{TODAY:%d %b %Y}. Daily target {fmt_try(today_target)} "
                        "(monthly target ÷ days in month)."))

    st.markdown(f"##### 🗓️ Selected range · {period_label(START, END)}")
    kpi_row(START, END, prev_r_start, prev_r_end, compare_label="prev. period")

    early_warning_list()

    # --- Charts (each title names the period it covers) ---
    rng = period_label(START, END)
    left, right = st.columns([3, 2])
    with left:
        chart_monthly_trend(sales_all, STAFF_IDS, START, END, title=f"Monthly sales vs target · {rng}")
    with right:
        chart_category(s_range, title=f"Sales by category · {rng}")

    left, right = st.columns(2)
    with left:
        # Defaults to "This month" so the ranking matches the "Staff below 80%" card
        period = st.segmented_control("Ranking period", ["This month", "Selected range"],
                                      default="This month", key="ranking_period") or "This month"
        r_start = MONTH_START if period == "This month" else START
        chart_ranking(sales_all, STAFF_IDS, r_start, END)
    with right:
        chart_top_models(s_range, title=f"Top 10 models by revenue · {rng}")
        chart_top_bundles(s_range, title=f"Top bundles per type · number sold · {rng}")


def early_warning_list():
    """Staff the day-15 model flags for the current month (the month of “today”)."""
    st.markdown(f"##### ⚠️ Early warning · {TODAY:%B %Y} · flagged at day {RISK_CUTOFF_DAY}")
    risk, why = month_risk(MONTH_START, TODAY)
    if risk is None:
        st.info(why)
        return
    risk = risk[risk.staff_id.isin(STAFF_IDS)]
    flagged = risk[risk.mid_month_flag == 1]
    counts = flagged.tier.value_counts()
    thr = float(risk.threshold.iloc[0])
    mtd = attainment_by_staff(sales_all, STAFF_IDS, MONTH_START, TODAY).set_index("staff_id").pct
    st.caption(f"{len(flagged)} of {len(risk)} staff flagged (risk ≥ {thr:.0%}, the cost-based threshold): "
               f"**{counts.get('High', 0)} High** (≥ 50%), **{counts.get('Elevated', 0)} Elevated** (20–50%), "
               f"{counts.get('Watch', 0)} Watch. Model: {risk.model.iloc[0]}, retrained through "
               f"{pd.Period(risk.trained_through.iloc[0]):%b %Y}. Call High first.")
    show_all = st.toggle("Show Watch tier too", value=False, key="ew_show_all")
    lst = flagged if show_all else flagged[flagged.tier.isin(["High", "Elevated"])]
    if lst.empty:
        st.success("Nobody in the High or Elevated tier this month.")
        return
    lst = (lst.merge(staff[["staff_id", "full_name", "store_name"]], on="staff_id")
           .assign(mtd_now=lambda d: d.staff_id.map(mtd) * 100, risk=lambda d: d.risk_probability * 100,
                   pace=lambda d: d.pace_day15 * 100, tier=lambda d: d.tier.map(TIER_ICON),
                   phase1=lambda d: d.baseline_flag_day15.map({1: "🔴 <80% pace", 0: ""}))
           .sort_values("risk", ascending=False))
    st.dataframe(
        lst[["tier", "full_name", "store_name", "risk", "pace", "phase1", "mtd_now"]],
        hide_index=True, width="stretch", height=min(38 + 35 * len(lst), 420),
        column_config={
            "tier": st.column_config.TextColumn("Risk tier", width="small"), "full_name": "Name",
            "store_name": "Store",
            "risk": st.column_config.ProgressColumn("Mid-month risk", format="%.0f%%", min_value=0, max_value=100),
            "pace": st.column_config.NumberColumn(f"Pace at day {RISK_CUTOFF_DAY}", format="%.0f%%",
                                                  help="Sales in days 1-15 vs the pro-rated target."),
            "phase1": st.column_config.TextColumn("Phase-1 flag at day 15", width="small"),
            "mtd_now": st.column_config.NumberColumn(f"MTD % ({TODAY:%-d %b})", format="%.0f%%"),
        })


def chart_ranking(sales_df, staff_ids, start, end):
    """Staff ranked by % of target; below-80% bars are dark red."""
    att = attainment_by_staff(sales_df, staff_ids, start, end).sort_values("pct")
    n_below = int((att.pct < FLAG_PCT).sum())
    att["label"] = att.full_name + " · " + att.store_name.str.replace("Arçelik ", "")
    fig = go.Figure()
    for name, mask, color in [("Below 80%", att.pct < FLAG_PCT, CHART_RED),
                              ("80% or more", att.pct >= FLAG_PCT, SERIES[0])]:
        d = att[mask]
        fig.add_bar(x=d.pct, y=d.label, orientation="h", name=name, marker_color=color,
                    text=[f"{p:.0%}" for p in d.pct], textposition="outside", textfont_color=INK_2,
                    cliponaxis=False, customdata=d[["revenue", "target"]],
                    hovertemplate="%{y}<br>%{x:.0%} of target<br>₺%{customdata[0]:,.0f} of "
                                  "₺%{customdata[1]:,.0f}<extra></extra>")
    for x in (FLAG_PCT, 1.0):  # reference lines at the flag threshold and at 100%
        fig.add_vline(x=x, line_width=1, line_color=CHART_RED if x == FLAG_PCT else AXIS)
    fig.update_yaxes(categoryorder="array", categoryarray=att.label)
    fig.update_xaxes(tickformat=".0%", range=[0, max(1.25, att.pct.max() * 1.12)])
    show(style_fig(fig, 90 + 22 * len(att),
                   f"Staff ranking · % of target · {period_label(start, end)} · {n_below} below 80%"))


def chart_top_bundles(s_range, n_per_type=4, title="Top bundles per type · number sold"):
    """Most frequent bundle combinations (models sold together under one bundle_id)."""
    b = s_range[s_range.bundle_id != ""]
    if b.empty:
        st.info("No bundles sold for this selection.")
        return
    # Rebuild full bundles (all lines) so a category/brand filter doesn't cut a bundle in half
    full = sales[sales.bundle_id.isin(b.bundle_id.unique())]
    order = {"Washing Machine": 0, "Dryer": 1, "Refrigerator": 2, "Dishwasher": 3, "Oven": 4}
    combos = (full.sort_values("category", key=lambda c: c.map(order)).groupby("bundle_id")
              .agg(combo=("model_name", " + ".join), kind=("bundle_type", "first"),
                   revenue=("net_amount_try", "sum")))
    top = (combos.groupby(["kind", "combo"]).agg(count=("revenue", "size"), revenue=("revenue", "sum"))
           .reset_index().sort_values("count", ascending=False)
           .groupby("kind").head(n_per_type)  # top combos of EACH type, so kitchen sets show too
           .sort_values("count"))
    top["label"] = top.kind + ": " + top.combo
    fig = go.Figure(go.Bar(
        x=top["count"], y=top.label, orientation="h", marker_color=SERIES[0],
        text=top["count"], textposition="outside", textfont_color=INK_2, cliponaxis=False,
        customdata=top.revenue, hovertemplate="%{y}<br>%{x} bundles · ₺%{customdata:,.0f}<extra></extra>"))
    show(style_fig(fig, 90 + 30 * len(top), title))


# ---------------------------------------------------------------------------
# Page 2 — Staff table
# ---------------------------------------------------------------------------
def page_staff():
    page_header("👥 Staff")
    how_to_read("One row per staff member for the selected date range; click a column header to sort, "
                "type to search, tick a row to open their detail page; red rows are below 80% of target; "
                f"“Mid-month risk” is the day-15 model's chance they finish {TODAY:%B} below 80%.")
    product_filter_note()

    # Sales/target columns use all products; units/baskets/basket value follow the product filters
    att = attainment_by_staff(sales_all, STAFF_IDS, START, END)
    mix = attainment_by_staff(sales_prod, STAFF_IDS, START, END).set_index("staff_id")
    att[["units", "baskets", "avg_basket"]] = mix.loc[att.staff_id, ["units", "baskets", "avg_basket"]].to_numpy()
    mtd = attainment_by_staff(sales_all, STAFF_IDS, MONTH_START, TODAY).set_index("staff_id").pct
    att["mtd_pct"] = att.staff_id.map(mtd)
    att["flag"] = att.pct.map(lambda p: "🔴 <80%" if p < FLAG_PCT else "")
    risk, why = month_risk(MONTH_START, TODAY)       # day-15 model, month of "today"
    if risk is None:
        att["risk"], att["risk_flag"] = np.nan, ""
        st.caption(f"Mid-month risk: {why}")
    else:
        r = risk.set_index("staff_id")
        att["risk"] = att.staff_id.map(r.risk_probability) * 100
        att["risk_flag"] = att.staff_id.map(r.tier).fillna("").map(TIER_ICON)

    query = st.text_input("Search", placeholder="Search name, store, city or role…", label_visibility="collapsed")
    if query:
        hay = att[["full_name", "store_name", "city", "role"]].astype(str).agg(" ".join, axis=1)
        att = att[hay.str.contains(query, case=False, regex=False)]

    att[["revenue", "avg_basket"]] = att[["revenue", "avg_basket"]].round(0)
    table = (att[["flag", "risk_flag", "risk", "staff_id", "full_name", "store_name", "city", "role", "revenue",
                  "target", "pct", "mtd_pct", "units", "baskets", "avg_basket"]]
             .sort_values("pct").reset_index(drop=True))
    table[["pct", "mtd_pct"]] *= 100  # show as percentages

    def red_rows(row):
        bad = row.pct < FLAG_PCT * 100
        return [f"background-color: rgba(208, 59, 59, 0.22); color: #ff8f8f" if bad else ""] * len(row)

    event = st.dataframe(
        table.style.apply(red_rows, axis=1),
        hide_index=True, width="stretch", height=min(38 + 35 * len(table), 1200),
        on_select="rerun", selection_mode="single-row", key="staff_table",
        column_config={
            "staff_id": st.column_config.TextColumn("ID", width="small"),
            "full_name": "Name", "store_name": "Store", "city": "City", "role": "Role",
            "revenue": st.column_config.NumberColumn("Sales (₺)", format="localized"),
            "target": st.column_config.NumberColumn("Target (₺)", format="localized"),
            "pct": st.column_config.NumberColumn("% of target", format="%.0f%%"),
            "mtd_pct": st.column_config.NumberColumn(f"MTD % ({TODAY:%b})", format="%.0f%%"),
            "units": st.column_config.NumberColumn("Units", format="%d"),
            "baskets": st.column_config.NumberColumn("Baskets", format="%d"),
            "avg_basket": st.column_config.NumberColumn("Avg basket (₺)", format="localized"),
            "flag": st.column_config.TextColumn("Below 80%", width="medium",
                                                help="Phase-1 flag: below 80% of target for the selected range."),
            "risk_flag": st.column_config.TextColumn("Risk flag", width="medium",
                                                     help="Day-15 model flag (cost-based threshold), by tier."),
            "risk": st.column_config.NumberColumn(f"Mid-month risk ({TODAY:%b})", format="%.0f%%",
                                                  help="Probability of finishing the month below 80% of target, "
                                                       f"estimated on day {RISK_CUTOFF_DAY}."),
        },
    )
    if event.selection.rows:
        st.session_state.selected_staff = table.staff_id.iloc[event.selection.rows[0]]
        st.switch_page(PAGE_DETAIL)


# ---------------------------------------------------------------------------
# Page 3 — Staff detail
# ---------------------------------------------------------------------------
def page_detail():
    page_header("🧑‍💼 Staff detail")
    how_to_read("Everything here is for one staff member over the selected date range (category/brand filters "
                "narrow the breakdowns only); the red banner appears when they are below 80% of target.")

    options = staff.sort_values("full_name")
    labels = options.full_name + " — " + options.store_name
    ids = list(options.staff_id)
    default = ids.index(st.session_state.get("selected_staff", ids[0]))
    sid = st.selectbox("Staff member", ids, index=default, format_func=dict(zip(ids, labels)).get)
    st.session_state.selected_staff = sid
    person = staff.set_index("staff_id").loc[sid]

    # Location filters don't apply here (a person is picked directly); target
    # comparisons use all products, breakdowns follow the category/brand filters.
    s_person_all = sales[sales.staff_id == sid]
    s_person = product_slice(s_person_all)
    product_filter_note()

    period = attainment_by_staff(s_person_all, [sid], START, END).iloc[0]
    mtd = attainment_by_staff(s_person_all, [sid], MONTH_START, TODAY).iloc[0]
    basket = attainment_by_staff(s_person, [sid], START, END).iloc[0].avg_basket
    store_att = attainment_by_staff(sales, set(staff[staff.store_id == person.store_id].staff_id), START, END)
    rank = int(store_att.pct.rank(ascending=False).loc[store_att.staff_id == sid].iloc[0])

    st.markdown(f"**{person.full_name}** · {person.role} · {person.store_name}, {person.city} · "
                f"hired {pd.Timestamp(person.hire_date):%b %Y}")
    if period.pct < FLAG_PCT:
        st.error(f"🔴 Below 80% of target for the selected period ({period.pct:.0%}).")
    risk, why = month_risk(MONTH_START, TODAY)
    if risk is not None and sid in set(risk.staff_id):
        row = risk.set_index("staff_id").loc[sid]
        msg = (f"Mid-month risk for {TODAY:%B}: **{row.risk_probability:.0%}** chance of finishing below 80% "
               f"(pace at day {RISK_CUTOFF_DAY}: {row.pace_day15:.0%}).")
        if row.tier:
            st.warning(f"{TIER_ICON[row.tier]} · {msg}")
        else:
            st.caption(f"✅ {msg} Not flagged.")
    else:
        st.caption(f"Mid-month risk: {why}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sales (period)", fmt_try(period.revenue), border=True)
    c2.metric("% of target (period)", f"{period.pct:.0%}", f"{period.pct - 1:+.0%} vs target", border=True)
    c3.metric(f"MTD % of target ({TODAY:%b})", f"{mtd.pct:.0%}", f"{mtd.pct - 1:+.0%} vs target", border=True)
    c4.metric("Avg basket (period)", fmt_try(basket if pd.notna(basket) else 0), border=True)
    c5.metric("Rank in store", f"{rank} of {len(store_att)}", border=True,
              help="By % of target over the selected period.")

    s_range = in_range(s_person, START, END)
    left, right = st.columns([3, 2])
    with left:
        chart_monthly_trend(s_person_all, [sid], START, END)
    with right:
        chart_category(s_range)
    left, right = st.columns([2, 3])
    with left:
        chart_top_models(s_range)
    with right:
        st.markdown("**Latest transactions**")
        recent = (s_range.sort_values(["date", "line_id"], ascending=False).head(25)
                  [["date", "transaction_id", "model_name", "category", "quantity", "discount_pct",
                    "net_amount_try", "bundle_type"]]
                  .round({"net_amount_try": 0}))
        st.dataframe(recent, hide_index=True, width="stretch", height=360, column_config={
            "date": st.column_config.DateColumn("Date", format="DD.MM.YYYY"),
            "transaction_id": "Txn", "model_name": "Model", "category": "Category", "quantity": "Qty",
            "discount_pct": st.column_config.NumberColumn("Discount", format="percent"),
            "net_amount_try": st.column_config.NumberColumn("Net (₺)", format="localized"),
            "bundle_type": "Bundle",
        })


# ---------------------------------------------------------------------------
# Page 4 — Compare vs rival
# ---------------------------------------------------------------------------
ENERGY_RANK = {c: i for i, c in enumerate("ABCDEFG")}  # lower index = more efficient


def page_rival():
    page_header("⚖️ Compare vs rival")
    how_to_read("Our model on the left, its matched competitor on the right; price gap = our price ÷ rival "
                "price − 1 (positive = we are dearer); 🔴 marks gaps beyond ±10%.")

    comp = models.merge(rivals, left_on="model_id", right_on="matched_model_id", suffixes=("", "_rival"))
    comp["gap"] = comp.list_price_try / comp.list_price_try_rival - 1
    comp["flag"] = comp.gap.abs() > RIVAL_GAP_FLAG

    # Sidebar category / brand filters narrow the model list (if they leave anything)
    pick = comp
    if categories:
        pick = pick[pick.category.isin(categories)]
    if brands:
        pick = pick[pick.brand.isin(brands)]
    if pick.empty:
        pick = comp
    pick = pick.sort_values(["brand", "category", "list_price_try"])
    mid = st.selectbox("Our model", pick.model_id,
                       format_func=lambda m: f"{pick.set_index('model_id').at[m, 'model_name']}  ({m})")
    r = comp.set_index("model_id").loc[mid]

    # --- Price gap headline + flag ---
    s_range = in_range(sales, START, END)
    units = s_range.loc[s_range.model_id == mid, "quantity"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Our price", f"₺{r.list_price_try:,.0f}", border=True)
    c2.metric(f"{r.brand_rival} price", f"₺{r.list_price_try_rival:,.0f}", border=True)
    c3.metric("Price gap", f"{r.gap:+.1%}", border=True,
              help="Our list price ÷ rival list price − 1. Positive = we are more expensive.")
    if r.flag:
        direction = "more expensive" if r.gap > 0 else "cheaper"
        st.error(f"🔴 Price gap over 10%: our model is **{abs(r.gap):.0%} {direction}** than the "
                 f"{r.brand_rival} equivalent.")
    st.caption(f"We sold {int(units.sum()):,} units of this model in the selected date range.")

    # --- Side-by-side spec table, with which side wins each row ---
    def better(ours, theirs, lower_is_better=False):
        if ours == theirs:
            return "Tie"
        return "✅ Ours" if (ours < theirs) == lower_is_better else f"❌ {r.brand_rival}"

    unit = r.capacity_unit
    specs = pd.DataFrame([
        ("Model", r.model_name, r.model_name_rival, ""),
        ("Brand", r.brand, r.brand_rival, ""),
        (f"Capacity ({unit})", f"{r.capacity}", f"{r.capacity_rival}", better(r.capacity, r.capacity_rival)),
        ("Energy class", r.energy_class, r.energy_class_rival,
         better(ENERGY_RANK[r.energy_class], ENERGY_RANK[r.energy_class_rival], lower_is_better=True)),
        ("Noise (dB)", f"{r.noise_db}", f"{r.noise_db_rival}", better(r.noise_db, r.noise_db_rival, True)),
        ("Warranty (years)", f"{r.warranty_years}", f"{r.warranty_years_rival}",
         better(r.warranty_years, r.warranty_years_rival)),
        ("List price (₺)", f"{r.list_price_try:,.0f}", f"{r.list_price_try_rival:,.0f}",
         better(r.list_price_try, r.list_price_try_rival, True)),
    ], columns=["Spec", "Ours", "Rival", "Advantage"])
    st.dataframe(specs, hide_index=True, width="stretch")

    # --- All models: price gap overview ---
    st.subheader("Price gap across all models")
    allm = comp.sort_values("gap")
    allm["label"] = allm.model_name + " vs " + allm.brand_rival
    fig = go.Figure()
    for name, mask, color in [("Gap beyond ±10%", allm.flag, CHART_RED), ("Within ±10%", ~allm.flag, SERIES[0])]:
        d = allm[mask]
        fig.add_bar(x=d.gap, y=d.label, orientation="h", name=name, marker_color=color,
                    hovertemplate="%{y}<br>Gap %{x:+.1%}<extra></extra>")
    for x in (-RIVAL_GAP_FLAG, RIVAL_GAP_FLAG):
        fig.add_vline(x=x, line_width=1, line_color=CHART_RED)
    fig.add_vline(x=0, line_width=1, line_color=AXIS)
    fig.update_yaxes(categoryorder="array", categoryarray=allm.label)
    fig.update_xaxes(tickformat="+.0%")
    show(style_fig(fig, 90 + 20 * len(allm), "Our price vs rival (positive = we are more expensive)"))

    st.dataframe(
        allm.sort_values("gap", key=abs, ascending=False)  # biggest gaps first
        [["model_name", "category", "model_name_rival", "list_price_try", "list_price_try_rival", "gap", "flag"]]
        .assign(gap=lambda d: d.gap * 100, flag=lambda d: d.flag.map({True: "🔴 > 10%", False: ""})),
        hide_index=True, width="stretch",
        column_config={
            "model_name": "Our model", "category": "Category", "model_name_rival": "Rival model",
            "list_price_try": st.column_config.NumberColumn("Our price (₺)", format="localized"),
            "list_price_try_rival": st.column_config.NumberColumn("Rival price (₺)", format="localized"),
            "gap": st.column_config.NumberColumn("Gap", format="%+.1f%%"),
            "flag": "Flag",
        },
    )


# ---------------------------------------------------------------------------
# Page 5 — Segments (K-Means store segments from models/store_segments.py)
# ---------------------------------------------------------------------------
SECOND_MODEL = "#9085e9"   # violet: second model line on the Model page (no orange / light red in charts)


def page_segments():
    page_header("🧩 Segments")
    how_to_read("Stores grouped by how they sell (category mix, bundles, price, discount, growth, volume) "
                "over the whole period; each card is one segment with its stores and one recommended action; "
                "sidebar filters don't apply here.")
    summary, k_scan, per_store = MODEL["seg_summary"], MODEL["k_scan"], MODEL["segments"]
    if summary is None or k_scan is None:
        st.info("No segments yet: run `models/store_segments.py`.")
        return
    k = int(k_scan.loc[k_scan.chosen, "k"].iloc[0])
    c1, c2, c3 = st.columns(3)
    c1.metric("Segments", k, border=True)
    c2.metric("Stores", int(summary.stores.sum()), border=True)
    c3.metric("Silhouette (separation)", f"{k_scan.loc[k_scan.chosen, 'silhouette'].iloc[0]:.2f}", border=True,
              help="−1 to 1; above ~0.25 means the segments are reasonably distinct.")
    if MODEL["seg_choice"]:
        st.caption(f"**Why {k} segments:** {MODEL['seg_choice']}")

    # One card per segment, largest sales first
    cols = st.columns(2)
    for i, r in enumerate(summary.sort_values("total_sales_try", ascending=False).itertuples()):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{r.segment_name}**")
            st.markdown(f"{int(r.stores)} stores · **{fmt_try(r.total_sales_try)}** sales ({r.sales_share:.0%} of total) · "
                        f"avg price {fmt_try(r.avg_selling_price)} · discount {r.discount_rate:.1%}")
            st.markdown(f"🎯 **Recommended:** {r.recommended_action}")
            st.caption(f"Stores: {r.store_list}")

    # Elbow + silhouette (how k was chosen)
    left, right = st.columns(2)
    for col, metric, title in [(left, "inertia", "Elbow · within-segment spread (lower = tighter)"),
                               (right, "silhouette", "Silhouette · separation (higher = better)")]:
        fig = go.Figure(go.Scatter(
            x=k_scan.k, y=k_scan[metric], mode="lines+markers", line=dict(color=SERIES[0], width=2),
            marker=dict(size=9, color=SERIES[0], line=dict(color=SURFACE, width=2)),
            customdata=k_scan.sizes, name=metric,
            hovertemplate="k = %{x}<br>%{y:.3f}<br>segment sizes %{customdata}<extra></extra>"))
        chosen = k_scan[k_scan.chosen]
        fig.add_scatter(x=chosen.k, y=chosen[metric], mode="markers", name=f"chosen k = {k}",
                        marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=CHART_RED, width=2)),
                        hoverinfo="skip")
        fig.update_xaxes(title="k (number of segments)", dtick=1)
        with col:
            show(style_fig(fig, 320, title))

    if per_store is not None:
        st.markdown("##### All stores")
        tbl = per_store.sort_values(["segment_name", "total_sales_try"], ascending=[True, False]).assign(
            total_sales_try=lambda d: d.total_sales_try.round(0), avg_selling_price=lambda d: d.avg_selling_price.round(0),
            discount_rate=lambda d: d.discount_rate * 100, unit_growth_yoy=lambda d: d.unit_growth_yoy * 100,
            bundle_washer_dryer=lambda d: d.bundle_washer_dryer * 100, bundle_kitchen_set=lambda d: d.bundle_kitchen_set * 100)
        st.dataframe(
            tbl[["segment_name", "store_name", "city", "total_sales_try", "avg_selling_price", "discount_rate",
                 "bundle_washer_dryer", "bundle_kitchen_set", "unit_growth_yoy", "silhouette"]],
            hide_index=True, width="stretch", height=38 + 35 * len(tbl),
            column_config={
                "segment_name": "Segment", "store_name": "Store", "city": "City",
                "total_sales_try": st.column_config.NumberColumn("Sales (₺)", format="localized"),
                "avg_selling_price": st.column_config.NumberColumn("Avg price (₺)", format="localized"),
                "discount_rate": st.column_config.NumberColumn("Discount", format="%.1f%%"),
                "bundle_washer_dryer": st.column_config.NumberColumn("W+D per 100 baskets", format="%.1f"),
                "bundle_kitchen_set": st.column_config.NumberColumn("Kitchen sets per 100 baskets", format="%.1f"),
                "unit_growth_yoy": st.column_config.NumberColumn("Unit growth (YoY)", format="%+.0f%%"),
                "silhouette": st.column_config.NumberColumn("Fit", format="%.2f",
                                                            help="How well the store fits its segment (−1 to 1)."),
            })


# ---------------------------------------------------------------------------
# Page 6 — Model (early-warning model vs the phase-1 rule, on the held-out test months)
# ---------------------------------------------------------------------------
def page_model():
    page_header("🎯 Model")
    ew = MODEL["ew"]
    if ew is None:
        how_to_read("This page shows the early-warning model's test results.")
        st.info("No model results yet: run `models/early_warning.py`.")
        return
    tm = ew["test_months"]
    how_to_read(f"On day {ew['cutoff_day']} the model predicts who will finish below 80% of target; it is compared "
                f"with the phase-1 rule on {len(tm)} held-out months ({tm[0]} … {tm[-1]}) it never saw; "
                f"cost = ₺{ew['cost_missed']:,} per missed at-risk person + ₺{ew['cost_coaching']:,} per coaching.")
    final, thr = ew["final_model"], ew["threshold"]
    res = ew["test_results"]
    base_key = next(k for k in res if k.startswith("Baseline"))
    final_key = next(k for k in res if k.startswith(final))
    b, m = res[base_key], res[final_key]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Model cost (test)", fmt_try(m["total_cost"]), f"{m['total_cost'] / b['total_cost'] - 1:+.0%} vs rule",
              delta_color="inverse", border=True)
    c2.metric("Phase-1 rule cost (test)", fmt_try(b["total_cost"]), border=True)
    c3.metric("Recall (caught at-risk)", f"{m['recall']:.0%}", f"{m['recall'] - b['recall']:+.0%} vs rule", border=True)
    c4.metric("Precision (flags that were right)", f"{m['precision']:.0%}", f"{m['precision'] - b['precision']:+.0%} vs rule",
              border=True)
    c5.metric("Threshold (cost-based)", f"{thr:.2f}", border=True,
              help=f"Chosen on validation months to minimise cost. Break-even probability = "
                   f"{ew['cost_coaching']:,} ÷ {ew['cost_missed']:,} = {ew['cost_coaching'] / ew['cost_missed']:.2f}.")
    st.caption(f"Chosen model: **{final}** (picked on validation cost, before looking at test). "
               f"Test set: {ew['n_test']} staff-months, {ew['n_test_missed']} actually finished below 80%.")

    # Results table
    rows = pd.DataFrame(res).T.reset_index(names="Approach")
    rows["Total cost (₺)"] = rows.total_cost
    st.dataframe(rows[["Approach", "precision", "recall", "f1", "flagged", "Total cost (₺)"]], hide_index=True,
                 width="stretch", column_config={
                     "precision": st.column_config.NumberColumn("Precision", format="%.2f"),
                     "recall": st.column_config.NumberColumn("Recall", format="%.2f"),
                     "f1": st.column_config.NumberColumn("F1", format="%.2f"),
                     "flagged": st.column_config.NumberColumn("Flagged", format="%d"),
                     "Total cost (₺)": st.column_config.NumberColumn(format="localized")})

    # Cost curve: validation (where the threshold was chosen) and test (reference)
    curve_view = st.segmented_control("Cost curve", ["Validation months (threshold chosen here)", "Test months"],
                                      default="Validation months (threshold chosen here)", key="cost_view") \
        or "Validation months (threshold chosen here)"
    is_val = curve_view.startswith("Validation")
    curves = ew["validation_curves"] if is_val else ew["test_curves"]
    base_cost = ew["validation_baseline_cost"] if is_val else b["total_cost"]
    fig = go.Figure()
    for (name, ys), color in zip(curves.items(), [SERIES[0], SECOND_MODEL]):
        fig.add_scatter(x=ew["thresholds"], y=ys, mode="lines", name=name, line=dict(color=color, width=2),
                        hovertemplate="threshold %{x:.2f}<br>cost ₺%{y:,.0f}<extra>" + name + "</extra>")
    fig.add_hline(y=base_cost, line_width=1.5, line_color=CHART_RED)
    fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(color=CHART_RED, width=1.5), name="Phase-1 rule")
    fig.add_vline(x=thr, line_width=1, line_color=INK_2)
    fig.add_annotation(x=thr, y=1, yref="paper", text=f"chosen {thr:.2f}", showarrow=False, xanchor="left",
                       yanchor="top", font=dict(color=INK_2, size=11))
    fig.update_xaxes(title="Risk threshold (flag if probability ≥ threshold)")
    fig.update_yaxes(title="Total cost", tickprefix="₺", tickformat="~s")
    show(style_fig(fig, 360, f"Cost curve · {curve_view.split(' (')[0].lower()}"))

    left, right = st.columns([2, 3])
    with left:  # Confusion matrices as compact tables
        st.markdown("##### Confusion matrices (test)")
        for name, cm in ew["confusion"].items():
            cm_df = pd.DataFrame(cm, index=["Made ≥ 80%", "Missed 80%"], columns=["Not flagged", "Flagged"])
            cost = cm[0][1] * ew["cost_coaching"] + cm[1][1] * ew["cost_coaching"] + cm[1][0] * ew["cost_missed"]
            st.markdown(f"**{name}** · cost {fmt_try(cost)}")
            st.dataframe(cm_df, width="stretch")
    with right:  # Top drivers
        imp = pd.Series(ew["importance"]).sort_values()
        imp = imp[imp.abs() > 1e-4].tail(10)
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=SERIES[0],
                               hovertemplate="%{y}<br>drop in average precision %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="Drop in average precision when the feature is shuffled")
        show(style_fig(fig, 380, f"Top drivers · {final} (permutation importance, test)"))

    st.markdown("##### Where the model was wrong (test)")
    names = staff.set_index("staff_id").full_name
    tabs = st.tabs(["False alarms (flagged, but made 80%)", "Missed at-risk (not flagged, finished < 80%)",
                    "Phase-1 rule misses (did the model catch them?)"])
    for tab, key in zip(tabs, ["false_positives", "false_negatives", "baseline_misses"]):
        with tab:
            d = pd.DataFrame(ew[key])
            if d.empty:
                st.success("None in the test months.")
                continue
            d.insert(0, "name", d.staff_id.map(names))
            for c in ["risk_probability", "pace_vs_expected", "prev_attainment", "attainment"]:
                d[c] = d[c] * 100
            st.dataframe(d.drop(columns="staff_id"), hide_index=True, width="stretch", column_config={
                "name": "Name", "store_id": "Store", "month": "Month",
                "risk_probability": st.column_config.NumberColumn("Model risk", format="%.0f%%"),
                "pace_vs_expected": st.column_config.NumberColumn("Pace at day 15", format="%.0f%%"),
                "prev_attainment": st.column_config.NumberColumn("Last month", format="%.0f%%"),
                "tenure_months": st.column_config.NumberColumn("Tenure (months)", format="%.0f"),
                "attainment": st.column_config.NumberColumn("Actual finish", format="%.0f%%")})


# ---------------------------------------------------------------------------
# Page 7 — Ask SarpSergin AI (Gemini agent over agent/tools.py)
# ---------------------------------------------------------------------------
AI_NAME = "SarpSergin AI"
# Assistant's chat avatar: DiceBear "Bottts" robot by Pablo Stanley (free for personal and commercial use)
AVATAR = Path(__file__).resolve().parent / "assets" / "sarpsergin_avatar.png"
CHAT_LOG = Path(__file__).resolve().parent / "agent" / "chat_log.csv"
TYPING_DOTS = """<style>
.ss-typing {display:inline-flex; gap:5px; padding:10px 2px;}
.ss-typing span {width:7px; height:7px; border-radius:50%; background:#8ea3c7; opacity:.35;
                 animation: ss-blink 1.2s infinite ease-in-out;}
.ss-typing span:nth-child(2) {animation-delay:.2s;} .ss-typing span:nth-child(3) {animation-delay:.4s;}
@keyframes ss-blink {0%,80%,100% {opacity:.25; transform:translateY(0);} 40% {opacity:1; transform:translateY(-3px);}}
</style><div class="ss-typing"><span></span><span></span><span></span></div>"""


AGENT_FILES = [Path(__file__).resolve().parent / "agent" / f for f in ("tools.py", "agent.py")]


def _agent_version() -> tuple:
    return tuple(f.stat().st_mtime_ns for f in AGENT_FILES if f.exists())


@st.cache_resource(show_spinner=False)
def _load_copilot(api_key: str, version: tuple):
    """Build the agent. `version` = the agent files' timestamps: when Streamlit Cloud pulls new code it reruns
    app.py but keeps already-imported modules in memory, so reload them, or the page and agent drift apart."""
    import importlib
    import agent.tools
    import agent.agent
    importlib.reload(agent.tools)            # runs only when the files changed (new cache key): pick up new code
    importlib.reload(agent.agent)            # agent.agent imports agent.tools, so reload tools first
    return agent.agent.Copilot(api_key)


def get_copilot(api_key: str):
    return _load_copilot(api_key, _agent_version())


def log_chat(question: str, reply: dict, seconds: float) -> None:
    """Background log for the agent note: tools called, model, errors. Never shown on screen."""
    import csv
    from datetime import datetime
    calls = reply.get("tool_calls") or []
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "question": question,
           "answer": reply.get("answer") or "", "error": reply.get("error") or "",
           "tools_called": "; ".join(f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})"
                                     + ("" if c["ok"] else " [failed]") for c in calls),
           "n_tool_calls": len(calls), "model": reply.get("model") or "",
           "unverified_numbers": ", ".join(reply.get("unverified_numbers") or []),
           "checks": " | ".join(reply.get("checks") or []), "seconds": round(seconds, 1)}
    try:
        new = not CHAT_LOG.exists()
        with CHAT_LOG.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
    except OSError:
        pass                                   # logging must never break the chat
    # one line in the server log too (Streamlit Cloud: Manage app → logs); never contains the key
    print(f"[chat] {row['timestamp']} q={question[:80]!r} tools=[{row['tools_called'][:200]}] "
          f"model={row['model']} {row['seconds']}s error={row['error'][:300]!r} answer_chars={len(row['answer'])}",
          flush=True)


def _error_text(error: str) -> str:
    """A short, useful message for the user (no model names, never the key)."""
    e = error.lower()
    if "api key not valid" in e or "api_key_invalid" in e or "permission_denied" in e or " 403" in e:
        return ("Gemini API anahtarı geçersiz. · The Gemini API key on this server isn't valid: check "
                "`GEMINI_API_KEY` in `.streamlit/secrets.toml` (Streamlit Cloud: Settings → Secrets).")
    if ("429" in e or "quota" in e) and not any(c in e for c in ("503", "500", "504", "timeout", "deadline")):
        return ("Bugünlük ücretsiz Gemini kotası doldu, lütfen daha sonra tekrar dene. · "
                "Today's free Gemini quota is used up; please try again later.")
    if "empty_reply" in e:
        return "Bir yanıt oluşturamadım, lütfen soruyu tekrar sor. · I couldn't put an answer together; please ask again."
    return ("Şu an yanıt veremiyorum, lütfen bir dakika sonra tekrar dene. · "
            "I can't answer right now, please try again in a minute.")


def _show_copilot_reply(msg: dict) -> None:
    if msg.get("error"):
        st.markdown(_error_text(msg["error"]))
        return
    st.markdown(msg["content"])
    if msg.get("unverified"):
        st.caption("⚠️ Some numbers above couldn't be checked against the dashboard's data.")
    if msg.get("source"):
        st.caption(msg["source"])


def page_copilot():
    page_header(f"Ask {AI_NAME}", image=AVATAR)
    key = get_secret("GEMINI_API_KEY")
    if not key:
        st.info(f"{AI_NAME} needs a Gemini API key: put it in `.streamlit/secrets.toml` as `GEMINI_API_KEY` "
                "(on Streamlit Cloud: app Settings → Secrets), then reload this page.")
        return
    msgs = st.session_state.setdefault("copilot_msgs", [])
    avatar = str(AVATAR) if AVATAR.exists() else None
    for m in msgs:
        with st.chat_message(m["role"], avatar=avatar if m["role"] == "assistant" else None):
            if m["role"] == "assistant":
                _show_copilot_reply(m)
            else:
                st.markdown(m["content"])

    question = st.chat_input("Mesajını yaz… / Ask anything about your stores")
    if question:
        import time
        with st.chat_message("user"):
            st.markdown(question)
        history = [{"role": m["role"], "content": m["content"]} for m in msgs if m.get("content")]
        msgs.append({"role": "user", "content": question})
        with st.chat_message("assistant", avatar=avatar):
            slot = st.empty()
            slot.markdown(TYPING_DOTS, unsafe_allow_html=True)
            t0 = time.time()
            try:
                reply = get_copilot(key).ask(question, history)
            except Exception as exc:                       # never leave an empty bubble
                reply = {"answer": None, "error": f"{type(exc).__name__}: {exc}"}
            log_chat(question, reply, time.time() - t0)
            body = reply.get("body") if "body" in reply else (reply.get("answer") or "")   # tolerate older agent code
            msg = {"role": "assistant", "content": body, "source": reply.get("source"),
                   "error": reply.get("error"), "unverified": reply.get("unverified_numbers")}
            # Save the answer BEFORE drawing it: if Streamlit starts a new run meanwhile (e.g. a brief
            # reconnect on Streamlit Cloud during the wait), drawing stops here, but the next run
            # redraws the chat from the saved history, answer included.
            msgs.append(msg)
            with slot.container():
                _show_copilot_reply(msg)


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
PAGE_OVERVIEW = st.Page(page_overview, title="Morning Screen", url_path="morning", default=True)
PAGE_STAFF = st.Page(page_staff, title="Staff", icon="👥", url_path="staff")
PAGE_DETAIL = st.Page(page_detail, title="Staff detail", icon="🧑‍💼", url_path="staff-detail")
PAGE_RIVAL = st.Page(page_rival, title="Compare vs rival", icon="⚖️", url_path="rival")
PAGE_SEGMENTS = st.Page(page_segments, title="Segments", icon="🧩", url_path="segments")
PAGE_MODEL = st.Page(page_model, title="Model", icon="🎯", url_path="model")
PAGE_COPILOT = st.Page(page_copilot, title="Ask SarpSergin AI", icon="💬", url_path="copilot")

st.navigation([PAGE_OVERVIEW, PAGE_COPILOT, PAGE_STAFF, PAGE_DETAIL, PAGE_RIVAL, PAGE_SEGMENTS, PAGE_MODEL]).run()
