"""
Calls every agent tool once and prints the results (lists shortened).

    cd ~/Desktop/arcelik-case05 && .venv/bin/python agent/test_tools.py

Also checks that each result has a "source", has no "error", and that the tools agree with the
dashboard's numbers (risk scores and the early-warning model).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.tools import TOOLS, _data  # noqa: E402


def short(obj, n=3):
    """Shorten long lists so the printout stays readable."""
    if isinstance(obj, dict):
        return {k: short(v, n) for k, v in obj.items()}
    if isinstance(obj, list):
        return [short(v, n) for v in obj[:n]] + ([f"... {len(obj) - n} more"] if len(obj) > n else [])
    return obj


CALLS = [
    ("get_at_risk_staff", dict(month="2026-10")),
    ("explain_salesperson", dict(name="Seda Şahin")),
    ("get_store_summary", dict(store="Kadıköy")),
    ("compare_store_to_segment", dict(store="bornova", month="Oct 2026")),
    ("top_models_and_bundles", dict(store="ST04", period="last 3 months")),
    ("compare_with_rival", dict(model_name="Arçelik WM 8kg")),
    ("what_if_prediction", dict(name="Seda Şahin", extra_sales_tl=200_000)),
    ("list_available_data", dict()),
]

results, failures = {}, []
for name, kwargs in CALLS:
    out = TOOLS[name](**kwargs)
    results[name] = out
    print(f"\n{'=' * 100}\n{name}({', '.join(f'{k}={v!r}' for k, v in kwargs.items())})\n{'-' * 100}")
    print(json.dumps(short(out), ensure_ascii=False, indent=2)[:2500])
    if "error" in out:
        failures.append(f"{name}: returned an error: {out['error']}")
    if not out.get("source"):
        failures.append(f"{name}: no source field")
    json.dumps(out)                                     # must be JSON-serialisable for the agent

# --- Consistency with the dashboard ---------------------------------------------------------------
risk = _data()["risk"]
oct_ = risk[risk.month == "2026-10"]
c = results["get_at_risk_staff"]["counts"]
if c["mid_month_flag"] != int(oct_.mid_month_flag.sum()) or c["high_risk"] != int((oct_.risk_probability >= 0.5).sum()):
    failures.append("get_at_risk_staff counts differ from data/risk_scores.csv")
e = results["explain_salesperson"]
saved = oct_.set_index("staff_id").loc[e["staff_id"], "risk_probability"]
if abs(e["risk_probability"] - saved) > 1e-3:
    failures.append(f"explain_salesperson risk {e['risk_probability']} differs from risk_scores.csv {saved}")
w = results["what_if_prediction"]
if abs(w["before"]["risk_probability"] - saved) > 1e-3:
    failures.append("what_if_prediction 'before' differs from risk_scores.csv")
if not w["after"]["risk_probability"] < w["before"]["risk_probability"]:
    failures.append("what_if_prediction: more sales did not lower the risk")

# --- Bad input is handled gracefully (no exceptions) ----------------------------------------------
for name, kwargs in [("explain_salesperson", dict(name="Nobody Atall")), ("get_store_summary", dict(store="Paris")),
                     ("get_at_risk_staff", dict(month="2030-01")), ("what_if_prediction", dict(name="Seda Şahin", extra_sales_tl="lots"))]:
    out = TOOLS[name](**kwargs)
    if "error" not in out:
        failures.append(f"{name}({kwargs}) should have returned an error")

print(f"\n{'=' * 100}")
print(f"{len(CALLS)} tools called | consistency + bad-input checks done | "
      + ("ALL PASSED" if not failures else f"{len(failures)} FAILURE(S):\n  " + "\n  ".join(failures)))
sys.exit(1 if failures else 0)
