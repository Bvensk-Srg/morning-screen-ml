"""
Store segmentation with K-Means: which stores behave alike, and what should each group sell?

    cd ~/Desktop/arcelik-case05 && .venv/bin/python models/store_segments.py

Steps:
  1. Build one row per store with behaviour features (what they sell and how), not size alone.
  2. Standardise the features (z-scores) so no single unit (₺, %, units/day) dominates.
  3. Run K-Means for k = 2..6; plot the elbow (inertia) and silhouette charts.
  4. Pick k from those charts PLUS business sense (segments must be actionable: ≥ 3 stores each).
  5. Name each segment from its centroid, give size, total sales and one recommended bundle/action.
  6. Save data/store_segments.csv, charts and a report to models/output/.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
PROJECT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT / "models" / "output"
CSV_OUT = PROJECT / "data" / "store_segments.csv"
_LOCAL = Path.home() / "Desktop" / "449 Files"
DATA_DIR = Path(os.environ.get("ARCELIK_DATA_DIR")
                or (_LOCAL if (_LOCAL / "sales.csv").exists() else PROJECT / "data"))
K_RANGE = range(2, 7)
MIN_SEGMENT_SIZE = 3          # business rule: a segment needs ≥ 3 stores to justify its own playbook
BLUE, RED, INK, GREY = "#2a78d6", "#a61e30", "#0b0b0b", "#898781"
SEG_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]  # fixed categorical order


# =============================================================================
# 1. One row per store
# =============================================================================
def store_features():
    sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["date"], keep_default_na=False)
    models = pd.read_csv(DATA_DIR / "models.csv")
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    targets = pd.read_csv(DATA_DIR / "targets.csv")
    sales = sales.merge(models[["model_id", "category"]], on="model_id")
    sales["gross"] = sales.unit_price_try * sales.quantity
    n_days = (sales.date.max() - sales.date.min()).days + 1
    g = sales.groupby("store_id")

    f = pd.DataFrame(index=stores.store_id)
    # Share of sales (revenue) by category
    cat = sales.pivot_table(index="store_id", columns="category", values="net_amount_try", aggfunc="sum", fill_value=0)
    for c in cat.columns:
        f["share_" + c.lower().replace(" ", "_")] = cat[c] / cat.sum(axis=1)
    # Bundle share: bundles of each type per 100 transactions (baskets)
    tx = g.transaction_id.nunique()
    bundles = sales[sales.bundle_id != ""].groupby(["store_id", "bundle_type"]).bundle_id.nunique().unstack(fill_value=0)
    f["bundle_washer_dryer"] = bundles.get("Washer+Dryer", 0) / tx
    f["bundle_kitchen_set"] = bundles.get("Kitchen Set", 0) / tx
    # Average selling price per unit (after discount) and discount rate
    f["avg_selling_price"] = g.net_amount_try.sum() / g.quantity.sum()
    f["discount_rate"] = 1 - g.net_amount_try.sum() / g.gross.sum()
    # Growth: units in Sep-Oct 2026 vs Sep-Oct 2025 (same months -> no seasonality; units -> no price inflation)
    sales["ym"] = sales.date.dt.strftime("%Y-%m")
    late = sales[sales.ym.isin(["2026-09", "2026-10"])].groupby("store_id").quantity.sum()
    early = sales[sales.ym.isin(["2025-09", "2025-10"])].groupby("store_id").quantity.sum()
    f["unit_growth_yoy"] = late / early - 1
    # Pace: sales vs target over the whole period
    f["sales_vs_target"] = g.net_amount_try.sum() / targets.groupby("store_id").target_revenue_try.sum()
    f["units_per_day"] = g.quantity.sum() / n_days

    info = stores.set_index("store_id")[["store_name", "city", "store_format", "store_profile"]]
    info["total_sales_try"] = g.net_amount_try.sum()
    return f.fillna(0), info


# =============================================================================
# 5. Naming: read each centroid (in z-scores) and pick the strongest "story"
# =============================================================================
STORIES = {
    "Laundry volume": lambda z: z.share_washing_machine + z.share_dryer + z.bundle_washer_dryer,
    "Kitchen renovators": lambda z: z.share_dishwasher + z.share_oven + z.bundle_kitchen_set,
    "Premium": lambda z: 1.5 * z.avg_selling_price - z.discount_rate,
    "Value & promo-driven": lambda z: -1.5 * z.avg_selling_price + z.discount_rate,
    "Summer cooling": lambda z: 1.5 * z.share_air_conditioner,
}
ACTIONS = {
    "Laundry volume": "Washer + dryer bundle (9 kg washer + heat-pump dryer) with free installation; offer the dryer at every washer sale.",
    "Kitchen renovators": "Kitchen-set bundle (fridge + dishwasher + built-in oven) with a free kitchen-planning visit; push hardest in wedding season (May-Sep).",
    "Premium": "Lead with top-tier models plus an extended-warranty pack; sell premium kitchen/laundry pairs instead of discounting.",
    "Value & promo-driven": "Entry-model 2-piece bundles at sharp price points, timed to pre-holiday weeks; use volume, not deeper discounts.",
    "Summer cooling": "AC + installation package launched in April-May, with a fridge add-on for summer buyers.",
    "Balanced all-rounders": "Rotate the seasonal bundle each quarter and A/B-test which bundle lifts basket value most.",
}


def name_segments(centroids_z: pd.DataFrame, sizes: pd.Series) -> dict:
    scores = pd.DataFrame({name: fn(centroids_z) for name, fn in STORIES.items()})
    names, used = {}, set()
    # Assign the clearest segments first so each story is used once
    for seg in scores.max(axis=1).sort_values(ascending=False).index:
        options = [n for n in scores.loc[seg].sort_values(ascending=False).index if n not in used]
        best = options[0] if options and scores.loc[seg, options[0]] > 1.0 else "Balanced all-rounders"
        if best in used:                       # second balanced group: qualify by volume
            best += " (smaller stores)" if centroids_z.loc[seg, "units_per_day"] < 0 else " (larger stores)"
        names[seg] = best
        used.add(best)
    return names


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_raw, info = store_features()
    print(f"{len(X_raw)} stores × {X_raw.shape[1]} features: {', '.join(X_raw.columns)}")

    # =========================================================================
    # 2. Standardise: every feature gets mean 0, standard deviation 1
    # =========================================================================
    X = StandardScaler().fit_transform(X_raw)

    # =========================================================================
    # 3. K-Means for k = 2..6 (many restarts: with 24 stores the result can depend on the start)
    # =========================================================================
    rows, fits = [], {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=100, random_state=SEED).fit(X)
        fits[k] = km
        sizes = np.bincount(km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_),
                     "smallest_segment": int(sizes.min()), "sizes": "/".join(map(str, sorted(sizes, reverse=True)))})
    scan = pd.DataFrame(rows).set_index("k")
    print("\n" + scan.round(3).to_string())

    # =========================================================================
    # 4. Pick k: best silhouette among the k values where every segment has ≥ 3 stores
    #    (a 1-2 store "segment" is an outlier, not a group you can build a playbook for)
    # =========================================================================
    eligible = scan[scan.smallest_segment >= MIN_SEGMENT_SIZE]
    k = int(eligible.silhouette.idxmax()) if len(eligible) else int(scan.silhouette.idxmax())
    drop = scan.inertia.pct_change().mul(-100).round(0)
    reason = (f"k = {k}: highest silhouette ({scan.loc[k, 'silhouette']:.2f}) among options where every segment "
              f"has at least {MIN_SEGMENT_SIZE} stores (sizes {scan.loc[k, 'sizes']}). "
              f"Adding a cluster beyond k = {k} cuts inertia by only {drop.get(k + 1, float('nan')):.0f}%"
              f" (vs {drop.loc[k]:.0f}% for reaching k = {k}), i.e. the elbow flattens.")
    print("\nChosen " + reason)
    km = fits[k]
    labels = km.labels_

    # =========================================================================
    # 5. Describe and name each segment
    # =========================================================================
    centroids_z = pd.DataFrame(km.cluster_centers_, columns=X_raw.columns)
    sizes = pd.Series(np.bincount(labels))
    names = name_segments(centroids_z, sizes)
    out = info.join(X_raw).assign(segment_id=labels, segment_name=[names[l] for l in labels])
    out["silhouette"] = silhouette_samples(X, labels)
    out["recommended_action"] = out.segment_name.map(lambda n: ACTIONS[n.split(" (")[0]])
    summary = out.groupby(["segment_id", "segment_name"]).agg(
        stores=("store_name", "size"), total_sales_try=("total_sales_try", "sum"),
        avg_selling_price=("avg_selling_price", "mean"), discount_rate=("discount_rate", "mean"),
        laundry_share=("share_washing_machine", "mean"), kitchen_set_per_100=("bundle_kitchen_set", "mean"),
        washer_dryer_per_100=("bundle_washer_dryer", "mean"), units_per_day=("units_per_day", "mean"),
        unit_growth_yoy=("unit_growth_yoy", "mean")).reset_index()
    summary["sales_share"] = summary.total_sales_try / summary.total_sales_try.sum()
    summary["store_list"] = summary.segment_id.map(out.groupby("segment_id").store_name.apply(
        lambda s: ", ".join(x.replace("Arçelik ", "") for x in s)))
    summary["recommended_action"] = summary.segment_name.map(lambda n: ACTIONS[n.split(" (")[0]])
    summary = summary.sort_values("total_sales_try", ascending=False)
    # Sanity check possible only because the data is synthetic: agreement with the built-in profiles
    ari = adjusted_rand_score(out.store_profile, labels)

    print("\nSEGMENTS")
    for r in summary.itertuples():
        print(f"\n■ {r.segment_name}: {r.stores} stores, ₺{r.total_sales_try / 1e6:,.0f}M sales ({r.sales_share:.0%})"
              f"\n  avg price ₺{r.avg_selling_price:,.0f} | discount {r.discount_rate:.1%} | "
              f"W+D {100 * r.washer_dryer_per_100:.1f} & kitchen sets {100 * r.kitchen_set_per_100:.1f} per 100 baskets | "
              f"{r.units_per_day:.1f} units/day | unit growth {r.unit_growth_yoy:+.0%}"
              f"\n  stores: {r.store_list}\n  action: {r.recommended_action}")
    print(f"\nAgreement with the generator's built-in store_profile (adjusted Rand index): {ari:.2f}")

    # =========================================================================
    # 6. Save CSV, charts and report
    # =========================================================================
    CSV_OUT.parent.mkdir(exist_ok=True)
    out.reset_index().round(4).to_csv(CSV_OUT, index=False)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.grid": True,
                         "grid.color": "#e1e0d9", "grid.linewidth": 0.6})
    # Elbow + silhouette
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [(axes[0], "inertia", "Elbow: within-cluster sum of squares (lower = tighter)"),
                           (axes[1], "silhouette", "Silhouette score (higher = better separated)")]:
        ax.plot(scan.index, scan[col], color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
        ax.scatter([k], [scan.loc[k, col]], s=160, facecolors="none", edgecolors=RED, lw=2, zorder=3,
                   label=f"chosen k = {k}")
        for kk in scan.index:
            ax.annotate(f"sizes {scan.loc[kk, 'sizes']}", (kk, scan.loc[kk, col]), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=7, color=GREY)
        ax.set(xlabel="k (number of segments)", xticks=list(scan.index), title=title)
        ax.title.set_size(10)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_DIR / "segments_elbow_silhouette.png", dpi=150); plt.close(fig)

    # Map of stores (PCA to 2D), coloured by segment
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    xy = pca.transform(X)
    fig, ax = plt.subplots(figsize=(10, 7))
    for seg in sorted(set(labels)):
        m = labels == seg
        ax.scatter(xy[m, 0], xy[m, 1], s=110, color=SEG_COLORS[seg % len(SEG_COLORS)], edgecolor="white", lw=2,
                   label=f"{names[seg]} ({m.sum()})", zorder=3)
    for (x, y), nm in zip(xy, out.store_name):
        ax.annotate(nm.replace("Arçelik ", ""), (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8, color=INK)
    ev = pca.explained_variance_ratio_
    ax.set(xlabel=f"PC1 ({ev[0]:.0%} of variance)", ylabel=f"PC2 ({ev[1]:.0%} of variance)",
           title=f"Store segments (k = {k}), stores projected onto two principal components")
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout(); fig.savefig(OUT_DIR / "segments_map.png", dpi=150); plt.close(fig)

    # Segment profiles: centroid z-scores (diverging: blue below average, red above)
    prof = centroids_z.rename(index=names).T
    fig, ax = plt.subplots(figsize=(1.9 * k + 4, 6.5))
    lim = np.abs(prof.values).max()
    im = ax.imshow(prof.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set(xticks=range(k), xticklabels=prof.columns, yticks=range(len(prof)), yticklabels=prof.index,
           title="Segment profiles: average z-score per feature (red = above the store average)")
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    for (i, j), v in np.ndenumerate(prof.values):
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > lim * 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(); fig.savefig(OUT_DIR / "segments_profiles.png", dpi=150); plt.close(fig)

    # Report
    tbl = summary[["segment_name", "stores", "total_sales_try", "sales_share", "avg_selling_price",
                   "discount_rate", "store_list", "recommended_action"]].copy()
    tbl["total_sales_try"] = tbl.total_sales_try.map(lambda v: f"₺{v / 1e6:,.0f}M")
    tbl["sales_share"] = tbl.sales_share.map("{:.0%}".format)
    tbl["avg_selling_price"] = tbl.avg_selling_price.map(lambda v: f"₺{v:,.0f}")
    tbl["discount_rate"] = tbl.discount_rate.map("{:.1%}".format)
    report = ["# Store segments — K-Means", "",
              f"- {len(X_raw)} stores, {X_raw.shape[1]} standardised features: {', '.join(X_raw.columns)}.",
              f"- Chosen {reason}", "",
              "## k scan", "", scan.round(3).to_markdown(), "",
              "## Segments", "", tbl.to_markdown(index=False), "",
              f"Agreement with the generator's built-in `store_profile` (adjusted Rand index, 1 = identical): {ari:.2f}.",
              "", "Charts: `segments_elbow_silhouette.png`, `segments_map.png`, `segments_profiles.png`. "
              f"Per-store table: `{CSV_OUT.relative_to(PROJECT)}`."]
    (OUT_DIR / "segments_report.md").write_text("\n".join(report), encoding="utf-8")
    # Machine-readable copies for the dashboard's "Segments" page
    scan.assign(chosen=scan.index == k).to_csv(OUT_DIR / "segments_k_scan.csv")
    summary.to_csv(OUT_DIR / "segments_summary.csv", index=False)
    (OUT_DIR / "segments_choice.txt").write_text(reason, encoding="utf-8")
    print(f"\nSaved: {CSV_OUT}\n       {OUT_DIR}/segments_elbow_silhouette.png, segments_map.png, segments_profiles.png, segments_report.md")


if __name__ == "__main__":
    main()
