# SarpSergin AI — agent note

A chat assistant inside the Morning Screen dashboard: **Gemini (Flash) with function calling** over eight tools. Every answer uses only numbers returned by the tools, ends with a source line, and says when a question is outside the dashboard's data. Code: `agent/agent.py`, `agent/tools.py`.

## Tools (`agent/tools.py`)
Each tool reads `data/*.csv` or runs the phase-2 models and returns numbers plus a **`source`** field.

| Tool | Answers |
|---|---|
| `get_at_risk_staff(month, store)` | Who is flagged: day-15 risk probability and tier, plus the phase-1 below-80% flag |
| `explain_salesperson(name)` | Pace at day 15, target, risk and the top 3 drivers of that risk |
| `get_store_summary(store)` | Sales vs target, flag counts, segment and recommended bundle |
| `compare_store_to_segment(store, month)` | Pace, % of target, price and sales mix vs the segment's average |
| `top_models_and_bundles(store, period)` | Best-selling models and bundle combinations |
| `compare_with_rival(model_name)` | Specs and price vs the rival, with the price gap % |
| `what_if_prediction(name, extra_sales_tl)` | Re-runs the early-warning model with extra sales by day 15 |
| `list_available_data()` | Stores, months, fields and models available |

## Test: 10 questions, expected answers computed independently with pandas
| # | Question | Expected (pandas) | Agent's answer | ✓ |
|---|---|---|---|---|
| 1 | At-risk staff in Kadıköy | 3: Esma Denizli 76.1%, Sarp Deniz Türkkan 48.2%, Aysel Tartar 2.6% | Same 3 people and probabilities | ✅ |
| 2 | Why is Buca flagged? | 73.6% of target; 1 staff below 80% | 73.59% of target, 2 risk flags, 1 below 80% | ✅ |
| 3 | Bundle for Karşıyaka | Washer + dryer bundle (Laundry volume) | Washer + dryer bundle with free installation | ✅ |
| 4 | Bornova pace vs segment | 0.944 vs 1.092 | 0.9442 vs 1.092 (−0.148) | ✅ |
| 5 | Beko RF 540L Pro vs rival | Samsung RF-540E, 6.46% cheaper | ₺49,199 vs ₺52,599, 6.46% cheaper | ✅ |
| 6 | Top 3 models, last 3 months | RF 590L Plus, RF 640L Premium, RF 480L Pro | Same three, with revenue and units | ✅ |
| 7 | What-if: Seda Şahin +₺150K | Risk 95.5% → 85.8% | 95.54% → 85.80%, still High | ✅ |
| 8 | "Seda **Sahinn**" (misspelled) | Recognise Seda Şahin, 95.5% | Seda Şahin, 95.5%, High | ✅ |
| 9 | Samsung's price next year? | Not in the data | "Outside the dashboard's data" | ✅ |
| 10 | Weather in Izmir? | Not in the data | "Outside the dashboard's data" | ✅ |

**Score: 10 / 10.** Two notes on how the score was reached:

- **Q2 check fixed:** the first run scored 9/10 because the check wanted the literal words "1 staff below 80%". The answer was correct, and the check now also accepts the person named.
- **Q10 rerun:** in one run, Google's free-tier quota ran out before Q10 reached the model. The test now waits and retries on quota errors. Full log: `agent/test_results.csv`.

## Where it still fails, and why
- **Weaker fallback models can make up numbers.** In testing, the Flash-Lite fallback once answered a Turkish question without calling a tool and invented every figure.
    - **Guard in place:** the source line is always rebuilt from the tools that really ran. Every number is checked against the tool results; a mismatch forces a tool call or a correction round, and any number still unmatched is shown with a warning.
    - **What the guard can't catch:** a real number attached to the wrong label, or a wrong claim stated in words rather than numbers.
- **Free-tier limits.** The newest Flash models hit their quota quickly, so most answers come from `gemini-3.6-flash` or `3.5-flash-lite`. Answers take 5–40 s, and longer when Google is busy. If every model is out of quota, the chat shows an error.
- **Inefficiency:** it sometimes calls the same tool twice (Q4, Q5). Harmless, but it uses quota.
- **Limited test:** 10 questions, one run each. The model isn't deterministic, so results can vary, and the data is synthetic.

## API key and spending
- **The key never appears in code or on GitHub.** It's kept in `.streamlit/secrets.toml`, which is git-ignored and has never been committed. On Streamlit Cloud it goes in the app's *Settings → Secrets*. The app reads it through `get_secret()`.
- **Scans:** the project, its full git history and the Desktop copies were scanned for keys, and none were found. It isn't in the GitHub Pages version, which can't hold secrets.
- **Spending is limited in several ways:**
    - **Free tier:** testing showed the key is on Gemini's free tier, so going over the limit gives quota errors, not charges.
    - **Per question:** at most **5 tool calls**, a **60 s timeout** per request, at most **one retry per model**, a short chat history (6 turns) and low "thinking" effort.
    - **Access:** the **password login** (`APP_PASSWORD`) keeps strangers from using the key.
    - **If billing is ever enabled**, set a budget alert or spend cap in Google Cloud / AI Studio first.
