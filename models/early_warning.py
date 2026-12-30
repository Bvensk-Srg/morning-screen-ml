"""
Early-warning model: at day 15, which staff will finish the month below 80% of target?

    cd ~/Desktop/arcelik-case05 && .venv/bin/python models/early_warning.py

Pipeline (each step is explained where it happens):
  1. Load the CSVs.
  2. Build one row per staff member per month, with features from days 1-15 ONLY.
  3. Set the label: 1 if the FULL month finished below 80% of target.
  4. Split by time: the last 3 months are the test set, set aside now and used once at the end.
  5. Baseline: the phase-1 dashboard rule applied at day 15 (pace < 80% -> predict miss).
  6. Tune logistic regression and gradient boosting on training months only,
     with expanding-window time validation (always train on the past, validate on the future).
  7. Choose the decision threshold from costs (₺50,000 per missed at-risk person,
     ₺2,000 per coaching intervention) on out-of-fold validation predictions, not 0.5.
  8. Evaluate model vs baseline once on the test months: precision, recall, F1, total cost,
     confusion matrices, feature importances and examples of wrong predictions.
  9. Save predictions to data/predictions.csv and charts + a report to models/output/.
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
PROJECT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT / "models" / "output"
PRED_PATH = PROJECT / "data" / "predictions.csv"
_LOCAL = Path.home() / "Desktop" / "449 Files"
DATA_DIR = Path(os.environ.get("ARCELIK_DATA_DIR")
                or (_LOCAL if (_LOCAL / "sales.csv").exists() else PROJECT / "data"))

CUTOFF_DAY = 15            # the model "looks" at the month on this day
MISS_THRESHOLD = 0.80      # label: finished below 80% of target
TEST_MONTHS = 3            # last 3 months = test set
COST_MISSED = 50_000       # ₺ lost when an at-risk person is NOT flagged (false negative)
COST_COACHING = 2_000      # ₺ per coaching intervention (every flagged person, right or wrong)

# Chart colours (consistent with the dashboard: blue = model, dark red = at-risk / baseline)
BLUE, RED, GREY, INK = "#2a78d6", "#a61e30", "#898781", "#0b0b0b"


# =============================================================================
# 1. Load data
# =============================================================================
def load():
    sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["date"], keep_default_na=False)
    targets = pd.read_csv(DATA_DIR / "targets.csv")
    staff = pd.read_csv(DATA_DIR / "staff.csv", parse_dates=["hire_date"])
    models = pd.read_csv(DATA_DIR / "models.csv")
    sales = sales.merge(models[["model_id", "category"]], on="model_id", how="left")
    sales["month"] = sales.date.dt.strftime("%Y-%m")
    return sales, targets, staff, sorted(models.category.unique())


# =============================================================================
# 2-3. Features (days 1-15 only) and label (full month)
# =============================================================================
def build_dataset(sales, targets, staff, categories):
    """One row per staff member per month.

    Every feature uses only information available on day 15 of that month:
      - sales lines dated day 1-15 of the month,
      - the monthly target (set in advance),
      - static facts (store, hire date -> tenure, calendar month),
      - the PREVIOUS month's full result (already finished by day 15).
    The label is the only thing computed from the full month.
    """
    df = targets.rename(columns={"target_revenue_try": "target"})[["staff_id", "store_id", "month", "target"]].copy()
    month_start = pd.to_datetime(df.month + "-01")
    df["days_in_month"] = month_start.dt.days_in_month

    # ---- Sales in days 1-15 only (this is the leakage guard: nothing after the cut-off day) ----
    early = sales[sales.date.dt.day <= CUTOFF_DAY]
    gross = early.unit_price_try * early.quantity
    early = early.assign(gross=gross, is_bundle=(early.bundle_id != "").astype(int))
    g = early.groupby(["staff_id", "month"])
    agg = g.agg(sales15=("net_amount_try", "sum"), gross15=("gross", "sum"), units15=("quantity", "sum"),
                tx15=("transaction_id", "nunique"))
    agg["bundle_tx15"] = early[early.is_bundle == 1].groupby(["staff_id", "month"]).transaction_id.nunique()
    # Category mix = share of day 1-15 revenue per category
    mix = early.pivot_table(index=["staff_id", "month"], columns="category", values="net_amount_try",
                            aggfunc="sum", fill_value=0)
    mix = mix.reindex(columns=categories, fill_value=0)
    mix = mix.div(mix.sum(axis=1).replace(0, np.nan), axis=0)
    mix.columns = ["mix_" + c.lower().replace(" ", "_") for c in mix.columns]
    df = df.merge(agg.join(mix).reset_index(), on=["staff_id", "month"], how="left")
    df[["sales15", "gross15", "units15", "tx15", "bundle_tx15"]] = \
        df[["sales15", "gross15", "units15", "tx15", "bundle_tx15"]].fillna(0)

    # ---- Requested features ----
    df["sales_to_target"] = df.sales15 / df.target                          # share of the month's target already sold
    df["pace_vs_expected"] = df.sales15 / (df.target * CUTOFF_DAY / df.days_in_month)  # 1.0 = exactly on pace
    df["n_transactions"] = df.tx15
    df["avg_basket"] = (df.sales15 / df.tx15).where(df.tx15 > 0)            # NaN if no sales yet (imputed later)
    df["discount_rate"] = (1 - df.sales15 / df.gross15).where(df.gross15 > 0)
    df["bundle_share"] = (df.bundle_tx15 / df.tx15).where(df.tx15 > 0)
    staff_hire = staff.set_index("staff_id").hire_date
    df["tenure_months"] = ((month_start - df.staff_id.map(staff_hire)).dt.days / 30.44).round(1)
    # Seasonality as a cycle (sin/cos) so months never seen in training (e.g. August) still make sense
    m = month_start.dt.month
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)

    # ---- Full-month attainment: used ONLY for the label and (shifted) for last month's result ----
    full = sales.groupby(["staff_id", "month"]).net_amount_try.sum().rename("full_sales")
    df = df.merge(full.reset_index(), on=["staff_id", "month"], how="left").fillna({"full_sales": 0})
    df["attainment"] = df.full_sales / df.target
    df = df.sort_values(["staff_id", "month"])
    df["prev_attainment"] = df.groupby("staff_id").attainment.shift(1)     # last month, fully known by day 15
    df["missed_80"] = (df.attainment < MISS_THRESHOLD).astype(int)          # LABEL
    return df.sort_values(["month", "staff_id"]).reset_index(drop=True)


NUMERIC = ["sales_to_target", "pace_vs_expected", "n_transactions", "avg_basket", "discount_rate",
           "bundle_share", "tenure_months", "prev_attainment", "month_sin", "month_cos"]
CATEGORICAL = ["store_id"]
def build_pipelines(num_cols):
    """The two model pipelines and their hyper-parameter grids.

    Missing values (e.g. no sales yet -> no avg basket, first month -> no previous attainment)
    are imputed with the training median plus a "was missing" indicator for logistic regression;
    gradient boosting handles them natively. Stores are one-hot encoded for both.
    Hyper-parameters are tuned on log loss (quality of the probabilities), because the threshold
    is chosen from costs afterwards and needs trustworthy probabilities.
    """
    prep_lr = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num_cols),
        ("store", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    logreg = Pipeline([("prep", prep_lr), ("clf", LogisticRegression(max_iter=2000))])
    prep_gb = ColumnTransformer([("num", "passthrough", num_cols),
                                 ("store", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    gboost = Pipeline([("prep", prep_gb), ("clf", HistGradientBoostingClassifier(random_state=SEED))])
    return {
        "Logistic regression": (logreg, {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3],
                                         "clf__class_weight": [None, "balanced"]}),
        "Gradient boosting": (gboost, {"clf__learning_rate": [0.03, 0.1],
                                       "clf__max_depth": [2, 3],
                                       "clf__max_iter": [100, 300],
                                       "clf__min_samples_leaf": [10, 30],
                                       "clf__l2_regularization": [0.0, 1.0]}),
    }


# The full-month columns must never be used as features; checked below.
FORBIDDEN = {"attainment", "full_sales", "missed_80"}


# =============================================================================
# Cost helpers (used for the threshold, the cost curve and the final report)
# =============================================================================
def total_cost(y_true, flag):
    """Each flagged person is coached (₺2,000). Each at-risk person who is NOT flagged costs ₺50,000.
    Assumption: coaching a flagged at-risk person prevents the ₺50,000 loss."""
    y_true, flag = np.asarray(y_true), np.asarray(flag).astype(bool)
    return int(flag.sum() * COST_COACHING + ((y_true == 1) & ~flag).sum() * COST_MISSED)


def cost_curve(y_true, proba, thresholds):
    return np.array([total_cost(y_true, proba >= t) for t in thresholds])


def metrics(y_true, flag):
    return {"precision": precision_score(y_true, flag, zero_division=0),
            "recall": recall_score(y_true, flag, zero_division=0),
            "f1": f1_score(y_true, flag, zero_division=0),
            "flagged": int(np.sum(flag)), "total_cost": total_cost(y_true, flag)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sales, targets, staff, categories = load()
    df = build_dataset(sales, targets, staff, categories)
    mix_cols = [c for c in df.columns if c.startswith("mix_")]
    features = NUMERIC + mix_cols + CATEGORICAL
    assert not FORBIDDEN & set(features), "a full-month value slipped into the features"

    # =========================================================================
    # 4. Time split: test months are set aside FIRST and not touched until step 8
    # =========================================================================
    months = sorted(df.month.unique())
    test_months, train_months = months[-TEST_MONTHS:], months[:-TEST_MONTHS]
    train = df[df.month.isin(train_months)].reset_index(drop=True)   # rows are in month order (no shuffling)
    test = df[df.month.isin(test_months)].reset_index(drop=True)
    print(f"Rows: {len(df)} | train {len(train)} ({train_months[0]}..{train_months[-1]}) "
          f"| test {len(test)} ({test_months[0]}..{test_months[-1]})")
    print(f"Share missing 80%: train {train.missed_80.mean():.0%}, test {test.missed_80.mean():.0%}")

    # =========================================================================
    # 6a. Time-based validation folds inside the TRAINING months only.
    #     Expanding window: train on all earlier months, validate on the next 2 months.
    # =========================================================================
    folds, fold_months = [], []
    for start in range(len(train_months) - 6, len(train_months), 2):     # 3 folds of 2 validation months
        val_m = train_months[start:start + 2]
        tr_idx = np.where(train.month < val_m[0])[0]
        va_idx = np.where(train.month.isin(val_m))[0]
        folds.append((tr_idx, va_idx))
        fold_months.append(f"train ..{train_months[start - 1]} -> validate {val_m[0]}..{val_m[-1]}")
    print("Validation folds:\n  " + "\n  ".join(fold_months))

    # =========================================================================
    # 6b. Models. Missing values (e.g. no sales yet -> no avg basket, first month -> no previous
    #     attainment) are imputed with the training median plus a "was missing" indicator.
    # =========================================================================
    num_cols = NUMERIC + mix_cols
    grids = build_pipelines(num_cols)
    X_tr, y_tr = train[features], train.missed_80
    tuned, oof, best_params = {}, {}, {}
    for name, (pipe, grid) in grids.items():
        search = GridSearchCV(pipe, grid, cv=folds, scoring="neg_log_loss", n_jobs=-1)
        search.fit(X_tr, y_tr)
        tuned[name] = search.best_estimator_
        best_params[name] = search.best_params_
        # Out-of-fold predictions on the validation months (each predicted by a model that only saw
        # earlier months). These drive the threshold choice and the model choice.
        p = np.full(len(train), np.nan)
        for tr_idx, va_idx in folds:
            m = clone(search.best_estimator_).fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
            p[va_idx] = m.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof[name] = p
        print(f"{name}: best {search.best_params_} | CV log loss {-search.best_score_:.3f}")

    # =========================================================================
    # 7. Threshold from costs, chosen on out-of-fold VALIDATION predictions (never on test)
    # =========================================================================
    val_mask = ~np.isnan(oof["Logistic regression"])
    y_val = y_tr[val_mask].to_numpy()
    thresholds = np.round(np.arange(0.01, 0.991, 0.01), 2)
    chosen = {}
    for name in tuned:
        curve = cost_curve(y_val, oof[name][val_mask], thresholds)
        best = thresholds[np.flatnonzero(curve == curve.min())[-1]]   # cheapest; ties -> fewer interventions
        chosen[name] = {"threshold": float(best), "val_cost": int(curve.min()), "curve": curve,
                        "val_log_loss": log_loss(y_val, oof[name][val_mask]),
                        "val_ap": average_precision_score(y_val, oof[name][val_mask])}
    baseline_val_cost = total_cost(y_val, train.pace_vs_expected[val_mask] < MISS_THRESHOLD)
    # Pick the final model by validation cost (the business objective), log loss as tie-breaker
    final = min(chosen, key=lambda n: (chosen[n]["val_cost"], chosen[n]["val_log_loss"]))
    print(f"Validation cost: baseline ₺{baseline_val_cost:,} | " +
          " | ".join(f"{n} ₺{c['val_cost']:,} @ {c['threshold']:.2f}" for n, c in chosen.items()))
    print(f"Chosen model: {final}  (break-even probability = {COST_COACHING / COST_MISSED:.2f})")

    # =========================================================================
    # 8. Test set, used once: refit each tuned model on ALL training months, predict test months
    # =========================================================================
    X_te, y_te = test[features], test.missed_80.to_numpy()
    fitted, test_proba = {}, {}
    for name, est in tuned.items():
        fitted[name] = clone(est).fit(X_tr, y_tr)
        test_proba[name] = fitted[name].predict_proba(X_te)[:, 1]
    baseline_flag = (test.pace_vs_expected < MISS_THRESHOLD).to_numpy()
    results = {"Baseline rule (pace < 80% at day 15)": metrics(y_te, baseline_flag)}
    for name in tuned:
        flag = test_proba[name] >= chosen[name]["threshold"]
        results[f"{name} (threshold {chosen[name]['threshold']:.2f})"] = {
            **metrics(y_te, flag), "roc_auc": roc_auc_score(y_te, test_proba[name]),
            "avg_precision": average_precision_score(y_te, test_proba[name])}
    results["Flag nobody"] = metrics(y_te, np.zeros_like(y_te))
    results["Flag everybody"] = metrics(y_te, np.ones_like(y_te))
    table = pd.DataFrame(results).T
    print("\nTEST SET (" + ", ".join(test_months) + f"), {len(test)} staff-months, {y_te.sum()} actually missed 80%:")
    print(table[["precision", "recall", "f1", "flagged", "total_cost"]].to_string(
        formatters={"precision": "{:.2f}".format, "recall": "{:.2f}".format, "f1": "{:.2f}".format,
                    "total_cost": "₺{:,.0f}".format}))

    final_flag = test_proba[final] >= chosen[final]["threshold"]
    cms = {"Baseline rule": confusion_matrix(y_te, baseline_flag, labels=[0, 1]),
           final: confusion_matrix(y_te, final_flag, labels=[0, 1])}

    # ---- Feature importances: permutation importance on the test set for the chosen model
    #      (how much average precision drops when a feature is shuffled), plus LR coefficients ----
    perm = permutation_importance(fitted[final], X_te, y_te, scoring="average_precision",
                                  n_repeats=30, random_state=SEED)
    importance = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)
    lr = fitted["Logistic regression"]
    lr_names = lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=[n.split("__", 1)[1] for n in lr_names])
    coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)

    # ---- Examples of wrong predictions (chosen model) ----
    show = ["staff_id", "store_id", "month", "risk_probability", "pace_vs_expected", "prev_attainment",
            "tenure_months", "attainment"]
    t = test.assign(risk_probability=test_proba[final].round(3), flag=final_flag)
    fn = t[(t.missed_80 == 1) & ~t.flag].sort_values("risk_probability")[show].head(5)
    fp = t[(t.missed_80 == 0) & t.flag].sort_values("risk_probability", ascending=False)[show].head(5)
    # The baseline's misses are the expensive mistakes (₺50,000 each): show what the model did with them
    base_fn = t[(t.missed_80 == 1) & (t.pace_vs_expected >= MISS_THRESHOLD)][show]
    as_text = lambda d: d.round(2).to_string(index=False) if len(d) else "  none"
    print(f"\nMissed at-risk staff (false negatives, {final}):\n{as_text(fn)}")
    print(f"\nFalse alarms (false positives, highest risk first):\n{as_text(fp)}")
    print(f"\nAt-risk staff the BASELINE rule missed (and the model's risk for them):\n{as_text(base_fn)}")

    # =========================================================================
    # 9. Save predictions, charts and a report
    # =========================================================================
    # Predictions: test months (honest, model never saw them) + validation months (out-of-fold).
    def pred_frame(rows, proba, split):
        return pd.DataFrame({"staff_id": rows.staff_id.values, "store_id": rows.store_id.values,
                             "month": rows.month.values, "split": split,
                             "risk_probability": np.round(proba, 4),
                             "at_risk_flag": (proba >= chosen[final]["threshold"]).astype(int),
                             "threshold": chosen[final]["threshold"], "model": final,
                             "pace_vs_expected_day15": rows.pace_vs_expected.round(4).values,
                             "baseline_flag": (rows.pace_vs_expected < MISS_THRESHOLD).astype(int).values,
                             "actual_attainment": rows.attainment.round(4).values,
                             "actual_missed_80": rows.missed_80.values})
    preds = pd.concat([pred_frame(train[val_mask], oof[final][val_mask], "validation (out-of-fold)"),
                       pred_frame(test, test_proba[final], "test")], ignore_index=True)
    PRED_PATH.parent.mkdir(exist_ok=True)
    preds.to_csv(PRED_PATH, index=False)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.grid": True,
                         "grid.color": "#e1e0d9", "grid.linewidth": 0.6})

    # Cost curve: validation (used to choose) and test (shown for reference only)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    for ax, (label, y, proba_by_model, base) in zip(axes, [
            ("Validation months (out-of-fold) — threshold chosen here", y_val,
             {n: oof[n][val_mask] for n in tuned}, baseline_val_cost),
            (f"Test months ({test_months[0]}..{test_months[-1]}) — for reference", y_te, test_proba,
             results["Baseline rule (pace < 80% at day 15)"]["total_cost"])]):
        for name, color in zip(tuned, [BLUE, "#6250d6"]):
            ax.plot(thresholds, cost_curve(y, proba_by_model[name], thresholds) / 1000, color=color, lw=2, label=name)
        ax.axhline(base / 1000, color=RED, lw=1.5, label="Baseline rule (pace < 80%)")
        ax.axvline(chosen[final]["threshold"], color=INK, lw=1, label=f"Chosen threshold {chosen[final]['threshold']:.2f} ({final})")
        ax.axvline(COST_COACHING / COST_MISSED, color=GREY, lw=1, ls=":", label="Break-even probability 0.04")
        ax.set(title=label, xlabel="Risk threshold (flag if probability ≥ threshold)", ylabel="Total cost (₺ thousand)")
        ax.title.set_size(10)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Cost curve: ₺50,000 per missed at-risk person + ₺2,000 per coaching intervention", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT_DIR / "cost_curve.png", dpi=150); plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues"); ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14,
                    color="white" if v > cm.max() / 2 else INK)
        cost = cm[:, 1].sum() * COST_COACHING + cm[1, 0] * COST_MISSED   # flagged × ₺2k + missed × ₺50k
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not flagged", "Flagged"],
               yticklabels=["Made ≥ 80%", "Missed 80%"])
        ax.set_title(f"{name}\ntotal cost ₺{cost:,}", fontsize=10)
    fig.suptitle(f"Test set confusion matrices ({len(test)} staff-months)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT_DIR / "confusion_matrices.png", dpi=150); plt.close(fig)

    # Feature importances
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    imp = importance.head(15)[::-1]
    axes[0].barh(imp.index, imp.values, color=BLUE)
    axes[0].set(title=f"{final}: permutation importance on test\n(drop in average precision when shuffled)")
    cf = coefs.head(15)[::-1]
    axes[1].barh(cf.index, cf.values, color=[RED if v > 0 else BLUE for v in cf.values])
    axes[1].set(title="Logistic regression coefficients (standardised)\nred = raises risk, blue = lowers risk")
    for ax in axes:
        ax.title.set_size(10)
    fig.tight_layout(); fig.savefig(OUT_DIR / "feature_importance.png", dpi=150); plt.close(fig)

    # Report (markdown) + metrics (json)
    fmt = table[["precision", "recall", "f1", "flagged", "total_cost"]].copy()
    fmt[["precision", "recall", "f1"]] = fmt[["precision", "recall", "f1"]].map(lambda v: f"{v:.2f}")
    fmt["total_cost"] = fmt.total_cost.map(lambda v: f"₺{v:,.0f}")
    report = [
        "# Early-warning model — test report", "",
        f"- Question: at day {CUTOFF_DAY}, will a staff member finish the month below {MISS_THRESHOLD:.0%} of target?",
        f"- Training months: {train_months[0]} .. {train_months[-1]} ({len(train)} staff-months); "
        f"test months: {', '.join(test_months)} ({len(test)} staff-months, {int(y_te.sum())} actually missed 80%).",
        f"- Costs: ₺{COST_MISSED:,} per missed at-risk person, ₺{COST_COACHING:,} per coaching intervention "
        f"(break-even probability {COST_COACHING / COST_MISSED:.2f}).",
        f"- Chosen model (by validation cost): **{final}**, threshold **{chosen[final]['threshold']:.2f}** "
        "(chosen on out-of-fold validation months, not on test).", "",
        "## Test results", "", fmt.to_markdown(), "",
        "## Confusion matrices (rows = actual, columns = predicted)", "",
        *[f"**{n}**: made 80% & not flagged {cm[0, 0]}, made 80% but flagged {cm[0, 1]}, "
          f"missed & not flagged {cm[1, 0]}, missed & flagged {cm[1, 1]}  " for n, cm in cms.items()], "",
        "## Top feature importances (permutation, test)", "",
        importance.head(10).round(4).to_frame("drop in avg precision").to_markdown(), "",
        "## Missed at-risk staff (false negatives)", "", fn.round(2).to_markdown(index=False) if len(fn) else "None.", "",
        "## False alarms (false positives)", "", fp.round(2).to_markdown(index=False) if len(fp) else "None.", "",
        "## At-risk staff the baseline rule missed (with the model's risk)", "",
        base_fn.round(2).to_markdown(index=False) if len(base_fn) else "None.", "",
        "Charts: `cost_curve.png`, `confusion_matrices.png`, `feature_importance.png`. "
        f"Predictions: `{PRED_PATH.relative_to(PROJECT)}`.",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(report), encoding="utf-8")
    json.dump({"final_model": final, "threshold": chosen[final]["threshold"],
               "test": {k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating, np.integer)) else vv)
                            for kk, vv in v.items()} for k, v in results.items()}},
              open(OUT_DIR / "metrics.json", "w"), indent=2)

    # ---- Everything the dashboard's "Model" page needs, in one machine-readable file ----
    def rows(d):
        return json.loads(d.round(4).to_json(orient="records"))
    test_curves = {n: cost_curve(y_te, test_proba[n], thresholds).tolist() for n in tuned}
    dashboard = {
        "final_model": final, "threshold": chosen[final]["threshold"],
        "train_months": [train_months[0], train_months[-1]], "test_months": test_months,
        "n_test": int(len(test)), "n_test_missed": int(y_te.sum()),
        "cost_missed": COST_MISSED, "cost_coaching": COST_COACHING, "cutoff_day": CUTOFF_DAY,
        "thresholds": thresholds.tolist(),
        "validation_curves": {n: chosen[n]["curve"].tolist() for n in tuned},
        "validation_baseline_cost": baseline_val_cost, "test_curves": test_curves,
        "chosen_thresholds": {n: chosen[n]["threshold"] for n in tuned},
        "best_params": best_params,          # lets agent/tools.py rebuild exactly the tuned models
        "test_results": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
        "confusion": {n: cm.tolist() for n, cm in cms.items()},
        "importance": importance.head(12).round(5).to_dict(),
        "lr_coefficients": coefs.head(12).round(4).to_dict(),
        "false_positives": rows(fp), "false_negatives": rows(fn), "baseline_misses": rows(base_fn),
    }
    json.dump(dashboard, open(OUT_DIR / "early_warning_results.json", "w"), indent=2)

    # =========================================================================
    # 10. Walk-forward risk scores for EVERY month (what the dashboard shows as "Mid-month risk").
    #     Each month is scored at day 15 by the chosen model, retrained on all EARLIER months only,
    #     exactly as it would run in production. The first 3 months have too little history.
    # =========================================================================
    scores = []
    for i in range(3, len(months)):
        hist = df[df.month.isin(months[:i])]
        cur = df[df.month == months[i]]
        model = clone(tuned[final]).fit(hist[features], hist.missed_80)
        p = model.predict_proba(cur[features])[:, 1]
        scores.append(pd.DataFrame({
            "staff_id": cur.staff_id.values, "store_id": cur.store_id.values, "month": months[i],
            "risk_probability": np.round(p, 4), "mid_month_flag": (p >= chosen[final]["threshold"]).astype(int),
            "threshold": chosen[final]["threshold"], "model": final, "trained_through": months[i - 1],
            "pace_day15": cur.pace_vs_expected.round(4).values,
            "baseline_flag_day15": (cur.pace_vs_expected < MISS_THRESHOLD).astype(int).values}))
    pd.concat(scores, ignore_index=True).to_csv(PRED_PATH.parent / "risk_scores.csv", index=False)
    print(f"\nSaved: {PRED_PATH}\n       {PRED_PATH.parent / 'risk_scores.csv'} (walk-forward, {months[3]}..{months[-1]})"
          f"\n       {OUT_DIR}/cost_curve.png, confusion_matrices.png, feature_importance.png, report.md, "
          "metrics.json, early_warning_results.json")


if __name__ == "__main__":
    main()
