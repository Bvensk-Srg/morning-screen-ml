# Arçelik Dealer-Store Sales — Dummy Dataset (v2.1, ML-ready)

**All data here is synthetic.** It was produced by `~/Desktop/arcelik-case05/generate_data.py` with a fixed seed (`42`), so every run gives the same files. Store names, model codes, specs and prices are invented. They are not real Arçelik, Beko, Bosch, Samsung, LG or Vestel products or prices. City populations are rounded public estimates.

Version 2 builds in **real, learnable relationships** for machine-learning models (see [Built-in relationships](#built-in-relationships)), with noise added at every step so they are realistic rather than perfect. **v2.1** expands the network from 8 to **24 stores**, so store-level analysis such as clustering has enough rows. Version 1 is kept in `~/Desktop/arcelik-case05/data_backup_v1/`.

To regenerate, run the command below. ⚠️ It overwrites all CSVs. Everyone already in `staff.csv` keeps their name, role and hire date; staff are only created for stores that have none.

```bash
cd ~/Desktop/arcelik-case05 && .venv/bin/python generate_data.py
```

| File | Rows | Grain |
|---|---|---|
| `stores.csv` | 24 | one row per store |
| `staff.csv` | 90 | one row per staff member |
| `models.csv` | 35 | one row per Arçelik/Beko model |
| `rivals.csv` | 35 | one rival model per Arçelik/Beko model |
| `sales.csv` | 66,524 | one row per **product line** in a transaction |
| `targets.csv` | 1,260 | one row per staff member per month |

Period covered: **2025-09-01 to 2026-10-31** (14 full months). Currency: Turkish lira (TRY), VAT included.

---

## Relationships between files

```
stores.store_id ─┬─< staff.store_id
                 ├─< sales.store_id
                 └─< targets.store_id
staff.staff_id ──┬─< sales.staff_id
                 └─< targets.staff_id
models.model_id ─┬─< sales.model_id
                 └── rivals.matched_model_id   (1:1)
```

---

## stores.csv

| Column | Type | Description |
|---|---|---|
| `store_id` | str | Primary key, `ST01`–`ST24`. ST01–ST08 are the original stores; ST09–ST24 were added in v2.1 |
| `store_name` | str | Store name (brand + district) |
| `city` | str | 13 cities: Istanbul (5 stores), Ankara (4), Izmir (3), Bursa (2), Antalya (2), Adana (2), Konya, Gaziantep, Kayseri, Mersin, Eskişehir, Samsun, Trabzon |
| `region` | str | Geographic region of Turkey |
| `store_format` | str | `Flagship` (3 stores, 5 staff each), `Standard` (13, mostly 4 staff), `Compact` (8, 3 staff) |
| `size_sqm` | int | Sales floor area in m² |
| `opened_date` | date | Store opening date |
| `city_population_m` | float | Metro population of the city in millions (rounded estimate). Feeds traffic (R4) |
| `avg_daily_footfall` | int | Average visitors per day. The main driver of transaction volume (R4) |
| `store_profile` | str | Store "personality" (R5): `Premium` (4 stores), `Kitchen` (6), `Laundry` (5), `Value` (6), `Balanced` (3) |

## staff.csv

| Column | Type | Description |
|---|---|---|
| `staff_id` | str | Primary key, `SP01`–`SP90` |
| `store_id` | str | FK → stores. Each store has 3–5 staff |
| `full_name` | str | Staff member's name |
| `role` | str | `Store Manager` (1 per store), `Senior Sales Consultant` (1 per store), `Sales Consultant` (the rest) |
| `hire_date` | date | Hire date. Everyone was hired before the period starts |
| `tenure_months` | int | Months employed **as of 31 Oct 2026**. For month *m*, tenure is the months between `hire_date` and *m* (R1) |
| `skill_level` | int | Observed skill rating, 1 (low) to 5 (high), e.g. a manager's rating. It is a noisy measure of the person's true skill (R1, R2) |

Distribution of `skill_level`: 7 people at 1, 20 at 2, 37 at 3, 17 at 4, 9 at 5.

## models.csv

| Column | Type | Description |
|---|---|---|
| `model_id` | str | Primary key, `{ARC|BEK}-{category code}-{nn}`. Codes: WM washer, DR dryer, RF fridge, DW dishwasher, OV oven, AC air conditioner |
| `brand` | str | `Arçelik` (20 models) or `Beko` (15 models) |
| `category` | str | `Washing Machine`, `Dryer`, `Refrigerator`, `Dishwasher`, `Oven`, `Air Conditioner` |
| `model_name` | str | Readable name: brand + category code + capacity + tier suffix (none / Pro / Plus / Premium) |
| `capacity` | int | Numeric capacity, in the unit given by `capacity_unit` |
| `capacity_unit` | str | `kg` (washers, dryers), `L` (fridges, ovens), `place settings` (dishwashers), `BTU` (air conditioners) |
| `energy_class` | str | EU energy label, A–G scale (only A–D appear). Higher tiers tend to score better |
| `noise_db` | int | Noise in dB(A). Washers: spin cycle; air conditioners: indoor unit. Higher tiers are quieter |
| `warranty_years` | int | Arçelik: 3. Beko: 2, or 3 for upper-tier models |
| `list_price_try` | int | List price in TRY **as of October 2026** |

## rivals.csv

Each Arçelik/Beko model has exactly one competitor model with the same capacity.

| Column | Type | Description |
|---|---|---|
| `rival_model_id` | str | Primary key, `RV-{brand3}-{category code}-{nn}` |
| `matched_model_id` | str | FK → models.model_id (1:1) |
| `brand` | str | `Bosch`, `Samsung`, `LG` or `Vestel`, rotating through models in that order |
| `category`, `capacity`, `capacity_unit` | | Same as the matched model |
| `model_name` | str | Invented model name |
| `energy_class` | str | Matched model's class, shifted one class better or worse 50% of the time |
| `noise_db` | int | Matched model's noise ±2 dB |
| `warranty_years` | int | 2 years. Samsung washers: 3 |
| `list_price_try` | int | Price relative to the matched model, before ±5% noise: Bosch +12%, LG +7%, Samsung +5%, Vestel −15% |

## sales.csv

One row per **product line**. A bundle is 2–3 lines sharing a `transaction_id` and a `bundle_id`.

| Column | Type | Description |
|---|---|---|
| `line_id` | str | Primary key |
| `transaction_id` | str | Receipt / basket ID. All lines of a bundle share it |
| `date` | date | Sale date |
| `store_id` | str | FK → stores |
| `staff_id` | str | FK → staff. The staff member credited with the sale |
| `model_id` | str | FK → models (only Arçelik/Beko models are sold) |
| `quantity` | int | Units: usually 1, sometimes 2 (more likely on promotion days, R6) |
| `unit_price_try` | int | Shelf price per unit on the sale date, before discount (list price deflated 2.5% per month back from Oct 2026) |
| `discount_pct` | float | Total line discount as a fraction: store promotion + individual haggle (0–5%) + bundle extra (5% W+D, 8% kitchen set) |
| `discount_try` | float | `unit_price_try × quantity × discount_pct` |
| `net_amount_try` | float | `unit_price_try × quantity − discount_try`. **Use this for revenue** |
| `bundle_id` | str | Empty for single-item sales, otherwise `Bnnnnn` |
| `bundle_type` | str | Empty, `Washer+Dryer` (2 lines) or `Kitchen Set` (fridge + dishwasher + oven, 3 lines) |
| `promo_pct` | float | The store-wide promotion depth that day (0, 0.05, 0.10, 0.15, 0.20), the same for every sale in that store on that date (R6) |

## targets.csv

| Column | Type | Description |
|---|---|---|
| `month` | str | `YYYY-MM` |
| `staff_id` | str | FK → staff |
| `store_id` | str | FK → stores |
| `target_revenue_try` | int | Monthly revenue target. Compare with the sum of `net_amount_try`. Rounded to 10,000 |
| `target_units` | int | Monthly unit target. Compare with the sum of `quantity` |

**How targets are set:** targets are set *in advance*, never from actual results. Each target is the expected sales of an **average performer** in that store and month, multiplied by **1.07** (a 7% stretch). The expectation covers:
- the store's traffic, seasonality, holidays and its planned promotion calendar,
- the person's role (store managers sell about 25% less, senior consultants about 5% more),
- the store's typical basket, estimated by simulation.

The store's growth trend (R7) is *not* known when targets are set. Attainment (actual ÷ target) averages **104%** (median 101%); 25% of staff-months fall below 80%.

---

## Built-in relationships

Each relationship is listed with how it is generated, its main parameters, and the effect measured in the generated data (v2.1, 24 stores). The code blocks in `generate_data.py` are labelled with the same codes (R1–R7).

### R1. Skill and tenure raise target attainment

- Each person has a **latent skill** *z* ~ N(0, 1), mildly correlated with tenure (correlation 0.3).
- The observed **`skill_level`** (1–5) is `round(3 + 1.15·z + noise)`, where the noise has a standard deviation of 0.45. So the rating is informative but imperfect.
- Each month, the expected log-performance is `0.17·z + 0.05·ln(tenure_months / 36)`:
  - the skill effect is strong,
  - the tenure effect is smaller and diminishing, because it uses the logarithm,
  - tenure grows by 1 each month.
- **Measured:**

  | Skill level | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | Average attainment | 82% | 96% | 100% | 114% | 134% |

  Correlation of `skill_level` with average attainment: 0.64. Correlation of ln(tenure) with it: 0.26.

### R2. Month-end pace: behind at day 15 usually stays behind, strong sellers catch up more often

- Each month is split into **days 1–15** and **days 16–end**, each with its own performance level.
- The second half keeps **60%** of the first half's deviation from the person's monthly level. So someone behind at mid-month tends to stay behind.
- **Catch-up:** if a person is behind at day 15 (first-half pace below 97%), with probability `sigmoid(2.6·z − 0.7)` they push in the second half by `1 + 1.3 × (deficit) + 0.08`. The probability is higher for more skilled people.
- **Measured:**
  - Of staff-months **behind at day 15** (pace below 90% of target pace), **81% finish below target**.
  - Of those ahead at day 15, 92% finish at or above target.
  - Share of people behind at day 15 who still reach 100%:

    | Skill level | 1 | 2 | 3 | 4 | 5 |
    |---|---|---|---|---|---|
    | Caught up to 100% | 4% | 18% | 20% | 24% | 40% |

### R3. Last month's attainment predicts this month's

- Monthly log-performance follows an autoregressive process: `this month = expected + 0.70 × (last month − last month's expected) + shock`, where the shock has a standard deviation of 0.16.
- **Measured:**
  - Correlation of attainment with the previous month: **0.48** across all staff-months.
  - Within the same person (after removing each person's own average): **0.24**. Per-month sales noise dilutes it, as in real data.

### R4. Traffic, city size, seasonality and holidays drive volume

- **Traffic:**
  - Transactions per staff-day scale with `(avg_daily_footfall/1000)^0.85 × (city_population_m/5)^0.10`.
  - Weekdays: Saturday 1.45×, Tuesday 0.80×.
  - Role: store managers 0.75×, senior consultants 1.05×.
  - **Measured:** correlation of footfall with revenue per staff-day is 0.92; of city population, 0.76. The two are partly confounded, because big cities have the busiest stores.
- **Summer lifts air conditioners and fridges:**
  - The category weight for air conditioners rises from 0.25× in winter to 3.2× in July. Fridges reach 1.6× in July.
  - Hot cities buy more air conditioners: Antalya, Adana and Mersin 1.7×, Gaziantep 1.5×, Konya 0.6×.
  - **Measured:** the air-conditioner share of units goes from 3% (Jan–Feb) to 19% (July). Fridges are 25% of units in Jun–Aug versus 19% in Dec–Feb.
- **Pre-holiday months lift overall sales:**
  - The two weeks before New Year (18–31 Dec 2025) get 1.25×.
  - The two weeks before **Ramazan Bayramı** (6–19 Mar 2026, holiday ≈ 20 Mar) and **Kurban Bayramı** (13–26 May 2026, holiday ≈ 27 May) get 1.30×. The holiday dates are approximate.
  - Black Friday ("Efsane Cuma", 20–30 Nov) gets 1.7× with 15–20% promotions.
  - **Measured:** daily revenue in the pre-holiday windows is **+40% (New Year), +37% (Ramazan Bayramı) and +27% (Kurban Bayramı)** above the rest of the same month.
- **Other seasonality:** an overall month index, with November the peak and February the low; dryers peak in winter; kitchen sets are twice as common in the May–Sep wedding (çeyiz) season.

### R5. Store personalities

`store_profile` changes the category mix, bundle propensity, price-tier preference and promotion habits:

| Profile | Stores | Built-in behaviour | Measured |
|---|---|---|---|
| `Premium` | Kadıköy, Çankaya, Beşiktaş, Konyaaltı | Strong preference for top-tier models; rarely promotes (75% of days without a promotion) | Highest average list price, ₺39.5K |
| `Kitchen` | Bakırköy, Selçuklu, Ataşehir, Bornova, Melikgazi, Atakum | Dishwasher and oven 1.6×, fridge 1.3×; kitchen-set bundles 2.8× | 12.8 kitchen sets per 100 baskets; kitchen appliances are 45% of units |
| `Laundry` | Karşıyaka, Yenimahalle, Buca, Osmangazi, Tepebaşı | Washer 1.6×, dryer 2.0×; washer+dryer bundles 2.8× | 16.2 washer+dryer bundles per 100 baskets; laundry is 64% of units |
| `Value` | Nilüfer, Seyhan, Ümraniye, Keçiören, Şahinbey, Ortahisar | Strong preference for entry models; promotes most often (15% promotions on 15% of days) | Lowest average list price, ₺29.6K |
| `Balanced` | Muratpaşa, Çukurova, Yenişehir | No tilt (all in hot cities, so more air conditioners) | Close to the overall averages |

**Store-to-store variation (new in v2.1):** stores with the same profile are similar, not identical. Each store gets:
- its own random multiplier on each category (log-normal, σ 0.15),
- a shift in price-tier preference (σ 0.30),
- a bundle-propensity multiplier (log-normal, σ 0.20).

So segments found by clustering overlap with, but don't exactly reproduce, `store_profile`: k-means with 4 segments agrees at an adjusted Rand index of 0.80.

### R6. Discounts raise units but lower the average price

- Each store-day has a planned promotion depth (`promo_pct`), drawn from the store profile's promotion habits.
- Promotions raise the number of transactions by `1 + 2.5 × promo_pct`, so a 10% promotion gives about +25% transactions.
- They also make 2-unit purchases more likely: `2% + 20% × promo_pct`.
- The promotion is deducted from every line's price.
- **Measured** (each store-day compared with the same store, month and weekday; November excluded):

  | Promotion | 0% | 5% | 10% | 15% |
  |---|---|---|---|---|
  | Units vs normal | 0.94× | 1.02× | 1.07× | 1.16× |
  | Average price per unit vs normal | 1.04× | 0.99× | 0.95× | 0.91× |

### R7. Store momentum (new in v2.1)

- Each store has its own underlying volume trend, drawn from N(+0.4%, 0.8%) per month and clipped to −1%…+2% per month. Its transaction volume is multiplied by `(1 + trend)^(months since Sep 2025)`.
- The trend is **not** built into targets, so growing stores over-achieve later in the period and shrinking stores fall behind. This is a store-level signal that monthly staff features don't explain.
- **Measured:** store unit growth from Sep–Oct 2025 to Sep–Oct 2026 ranges from **−36% to +49%** (median +1%). Units, not revenue, so price inflation is excluded.

### Noise (why the patterns are not perfect)

- Daily transaction counts are Poisson-distributed.
- Category, model, bundle, haggle discount and quantity are drawn randomly for every basket.
- The month-level performance shock has a standard deviation of 0.16; each half-month adds another 0.10.
- The skill rating has its own noise, only some behind-at-mid-month strong sellers catch up, and stores vary within their profile.

### For ML: useful features and leakage to avoid

- **Good predictors of monthly attainment:**
  - `skill_level`, tenure in that month, last month's attainment,
  - store traffic (`avg_daily_footfall`, `city_population_m`), `store_profile` and the store's recent growth,
  - month and holiday flags, the planned promotion share of the month,
  - and, for intra-month forecasts, **attainment pace at day 15**.
- **Avoid leakage:** don't use same-month sales from after the prediction cut-off (e.g. second-half sales when predicting at day 15).

---

## Simplifications

- There are no returns, stock-outs, online sales, staff turnover or rival sales volumes.
- Every model is on sale for the whole period.
- Holiday dates are approximate, and city populations are rounded.

## Changes from v1

- **v2:**
  - Air conditioners added (5 models plus 5 rivals).
  - New columns: stores `city_population_m`, `avg_daily_footfall`, `store_profile`; staff `tenure_months`, `skill_level`; sales `promo_pct`.
  - Targets are set in advance from expected sales.
  - v1's five "forced" underperformers are gone; low attainment now comes from low skill, short tenure and bad streaks.
- **v2.1:**
  - 16 more stores (24 in total) and 59 more staff (90 in total).
  - Store-to-store variation within profiles.
  - Store momentum (R7).
  - The original 8 stores and 31 staff keep their names, roles and hire dates.
