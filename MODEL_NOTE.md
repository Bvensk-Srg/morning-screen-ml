# Arçelik Morning Screen — model note

## What we predict and why it matters
On **day 15** of each month, the model estimates each staff member's probability of **finishing the month below 80% of target**. The phase-1 dashboard rule only flags people already behind (pace below 80%); the model also catches people who look fine at mid-month but are likely to slip, early enough to coach them. Missing an at-risk person is assumed to cost **₺50,000** in lost sales, and a coaching intervention **₺2,000**. So the flag threshold is set from these costs (break-even probability 0.04), not at 0.5.

## Features (days 1–15 only, no full-month values)
Sales so far ÷ monthly target, pace vs expected pace, number of transactions, average basket, discount rate, bundle share, category mix, tenure, **last month's attainment**, store, and month (as a seasonal cycle). The label is the only full-month value used.

## Test result vs the phase-1 rule
- **Split:** trained on Sep 2025 – Jul 2026 (990 staff-months), tuned with time-based validation, then tested **once** on Aug–Oct 2026 (270 staff-months, 58 actually below 80%).
- **Choice:** the model and its threshold were picked on validation cost, before looking at test.

| Approach | Precision | Recall | F1 | Flagged | Total cost |
|---|---|---|---|---|---|
| Phase-1 rule (pace < 80% at day 15) | 0.63 | 0.83 | **0.72** | 76 | ₺652K |
| **Gradient boosting** (chosen, threshold 0.02) | 0.35 | **1.00** | 0.52 | 167 | **₺334K** |
| Logistic regression (threshold 0.14) | 0.53 | 0.97 | 0.69 | 105 | ₺310K |

- **Cost:** the model **roughly halves the cost**. It misses no at-risk person, where the rule missed 10, but coaches more people who would have made it anyway. That's why its F1 is lower.
- **Drivers:** pace vs expected pace and sales-to-target dominate; transaction count and store add a little.
- **Daily use:** in October, 60 of 90 staff are flagged, 18 of them High (≥ 50%) and 13 Elevated (20–50%). The dashboard lists High and Elevated first.

## Store segments (K-Means, k = 4) and actions
- **Why k = 4:** best silhouette (0.37) with at least 3 stores per segment; the elbow flattens after 4.
- **Check against the generator:** agreement with the built-in store profiles is 0.80 (adjusted Rand index).

| Segment | Stores | Sales | Signature | Recommended action |
|---|---|---|---|---|
| Premium | 4 | ₺602M (33%) | Highest price (₺31.6K/unit), lowest discount | Top-tier models + extended warranty; sell premium pairs, don't discount |
| Value & promo-driven | 9 | ₺507M (28%) | Lowest price (₺23.8K), 10% discount | Entry-model 2-piece bundles at sharp prices, timed to pre-holiday weeks |
| Kitchen renovators | 6 | ₺412M (22%) | 12 kitchen sets per 100 baskets | Fridge + dishwasher + oven bundle with a free kitchen-planning visit; wedding season |
| Laundry volume | 5 | ₺314M (17%) | 16 washer+dryer bundles per 100 baskets | Washer + dryer bundle with free installation; dryer offer at every washer sale |

## Built-in data relationships
| Code | Relationship |
|---|---|
| R1 | Skill and tenure raise attainment |
| R2 | Behind at day 15 usually stays behind, but strong sellers catch up more often |
| R3 | Last month's attainment predicts this month's |
| R4 | Footfall, city size, summer (air conditioners, fridges) and pre-holiday weeks (New Year, Ramazan and Kurban Bayramı) raise sales |
| R5 | Store personalities (premium, kitchen, laundry, value) |
| R6 | Discounts raise units but lower average price |
| R7 | Each store has its own growth trend |

Each relationship has realistic noise and is documented with measured effects in `data/README.md`.

## Limits
- **Dummy data:** the patterns were designed in, so the results show the method works, not that it would work on Arçelik's real data.
- **Small sample:** 3 test months, 58 positives. A few people more or less moves the cost by ₺50–100K, and the two models are within ₺24K of each other.
- **Cost assumptions:** costs are assumed, and coaching is assumed to fully save an at-risk month. If coaching only sometimes works, the best threshold rises and fewer people are flagged.
- **No causal claim:** the model shows *who* is at risk, not *why*. `skill_level` isn't a feature yet. 24 stores is still thin for segmentation, and segments use the whole period, so they may drift over time.
