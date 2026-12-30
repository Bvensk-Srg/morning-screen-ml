# SarpSergin AI — agent note

Chat assistant in the Morning Screen dashboard: **Gemini (Flash) with function calling** over nine tools (`agent/agent.py`, `agent/tools.py`). It uses only tool numbers; answers with numbers end with a small plain-words "Source:" line. Off-topic questions get "outside the dashboard's data"; small talk gets a short reply.

## Tools (`agent/tools.py`)
| Tool | Answers |
|---|---|
| `find_entity(name)` | **Name lookup** for staff, stores and models (details below) |
| `get_at_risk_staff(month, store)` | Who is flagged: day-15 risk probability and tier, plus the phase-1 below-80% flag |
| `explain_salesperson(name)` | Pace at day 15, target, risk and the top 3 drivers of that risk |
| `get_store_summary(store)` | Sales vs target, flag counts, segment and recommended bundle |
| `compare_store_to_segment(store)` | Pace, % of target, price and sales mix vs the segment's average |
| `top_models_and_bundles(store, period)` | Best-selling models and bundle combinations |
| `compare_with_rival(model_name)` | Specs and price vs the rival, with the price gap % |
| `what_if_prediction(name, extra_sales_tl)` | Re-runs the early-warning model with extra sales by day 15 |
| `list_available_data()` | Stores, months, fields and models available |

**How the name lookup works.** Every tool that takes a name uses the same matching:

- it ignores case and extra spaces, folds special letters (ı/i, ş/s, ç/c, ğ/g, ö/o, ü/u, æ, ø, å) and drops Turkish suffixes ("Kadıköy'de"),
- it matches the full name, then partial names (first name only, first + middle, surname only), then small typos (difflib),
- several matches → it returns the list so the agent can ask which one; none → "not found" plus the 3 closest names. Separate test (`agent/test_names.py`): **27/27**.

## Test: 10 questions, expected answers computed independently with pandas
| # | Question | Expected (pandas) | Agent's answer | ✓ |
|---|---|---|---|---|
| 1 | At-risk staff in Kadıköy | 3: Esma Denizli 76.1%, Sarp Deniz Türkkan 48.2%, Aysel Tartar 2.6% | Same 3 people and probabilities | ✅ |
| 2 | Why is Buca flagged? | 73.6% of target; Barış Güneş below 80% | 73.6% (₺2.86M of ₺3.89M), 2 risk flags, Barış Güneş | ✅ |
| 3 | Bundle for Karşıyaka | Washer + dryer bundle (Laundry volume) | Washer + dryer bundle with free installation | ✅ |
| 4 | Bornova pace vs segment | 0.944 vs 1.092 | 0.9442 vs 1.092 (14.8 points behind) | ✅ |
| 5 | Beko RF 540L Pro vs rival | Samsung RF-540E, 6.46% cheaper | ₺49,199 vs ₺52,599, 6.5% cheaper | ✅ |
| 6 | Top 3 models, last 3 months | RF 590L Plus, RF 640L Premium, RF 480L Pro | Same three, with revenue and units | ✅ |
| 7 | What-if: Seda Şahin +₺150K | Risk 95.5% → 85.8% | 95.5% → 85.8%, still High | ✅ |
| 8 | "Seda **Sahinn**" (misspelled) | Seda Şahin, 95.5% | Seda Şahin (Şahinbey), 95.5%, High | ✅ |
| 9 | Samsung's price next year? | Not in the data | "Outside the dashboard's data" | ✅ |
| 10 | Weather in Izmir? | Not in the data | "Outside the dashboard's data" | ✅ |

**Score: 10 / 10** on the run after the name-lookup fix. Full log: `agent/test_results.csv`. Two earlier issues, both fixed in the test, not the agent:

- **Q2:** one run scored 9/10 because the check was too strict.
- **Q10:** one run hit Google's free-tier quota; the test now waits and retries.

## Where it still fails, and why
- **Full names, now fixed.** The agent first failed on full names, e.g. "who is Thomas Nikolaj Brandt", saying "outside the data". The chat log shows two causes:
    - it answered **without calling the lookup**,
    - the lookup was too strict on typos and on a skipped middle name.
    - **Fix:** flexible name matching (case, spaces, special letters, typos), a rule to always look a name up first, and a check in code that forces a tool call when a known name appears but no tool ran.
- **Weaker fallback models can make up numbers.** Flash-Lite once answered without a tool and invented figures. Every number is now checked against the tool results: a mismatch triggers a forced tool call or a correction round, and anything still unmatched gets a warning. **Not caught:** a real number attached to the wrong label.
- **Free-tier limits.** The newer Flash models hit their quota fast, so most answers come from `3.5-flash-lite`. Answers take 3–40 s, and the chat shows "try again" if every model is out of quota.
- **Extra tool calls.** It now often calls `find_entity` before the main tool, even for clear names (Q2–Q4, Q8). The answers are still correct, but it uses more quota.
- **Limited test:** 10 questions, one run each; the model isn't deterministic, and the data is synthetic.

## API key and spending
- **The key is never in code or on GitHub.** It's kept in `.streamlit/secrets.toml` (git-ignored, never committed); on Streamlit Cloud it goes in *Settings → Secrets*. The repo, its history and the hand-in folder were scanned, and no key was found.
- **Spending is limited:**
    - **free tier:** going over the quota gives errors, not charges,
    - **per question:** at most 5 tool calls, a 60 s timeout, one retry per model, 6 turns of history, low "thinking",
    - **access:** a password login (`APP_PASSWORD`).
    - **if billing is ever turned on**, set a budget cap in Google Cloud first.
- Every chat is logged to `agent/chat_log.csv` (tools, model, errors), which is git-ignored.
