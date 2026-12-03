"""
Generate the synthetic Arçelik dealer-store dataset (v2: learnable relationships for ML).

Outputs (in ~/Desktop/449 Files, or $ARCELIK_DATA_DIR):
    stores.csv, staff.csv, models.csv, rivals.csv, sales.csv, targets.csv
    (README.md in that folder documents them, including "Built-in relationships".)

Run:  .venv/bin/python generate_data.py

Every relationship below is deliberate and documented in README.md. Noise is added at
each step so the patterns are learnable but not perfect. Staff names, roles and hire
dates are taken from the existing staff.csv when present, so manual name edits survive.

WARNING: re-running overwrites every CSV (but keeps the staff names as described above).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = Path(os.environ.get("ARCELIK_DATA_DIR", Path.home() / "Desktop" / "449 Files"))
DATA_DIR.mkdir(exist_ok=True)

START = pd.Timestamp("2025-09-01")
END = pd.Timestamp("2026-10-31")
MONTHS = pd.period_range(START, END, freq="M")
PRICE_REF_MONTH = pd.Period("2026-10", "M")   # list prices in models.csv are as of this month
MONTHLY_PRICE_INFLATION = 0.025               # shelf prices rise ~2.5% per month


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# =============================================================================
# 1. Stores: traffic, city size, climate and "personality"
# =============================================================================
# city_population_m: approximate metro populations (millions), rounded
stores = pd.DataFrame(
    [
        ("ST01", "Arçelik Kadıköy", "Istanbul", "Marmara", "Flagship", 420, "2009-04-01", 15.7, 1450, "Premium"),
        ("ST02", "Arçelik Bakırköy", "Istanbul", "Marmara", "Standard", 300, "2014-09-15", 15.7, 1200, "Kitchen"),
        ("ST03", "Arçelik Çankaya", "Ankara", "Central Anatolia", "Flagship", 380, "2011-03-01", 5.9, 1250, "Premium"),
        ("ST04", "Arçelik Karşıyaka", "Izmir", "Aegean", "Standard", 280, "2016-06-01", 4.5, 1000, "Laundry"),
        ("ST05", "Arçelik Nilüfer", "Bursa", "Marmara", "Standard", 260, "2013-10-01", 3.2, 900, "Value"),
        ("ST06", "Arçelik Muratpaşa", "Antalya", "Mediterranean", "Standard", 240, "2018-02-15", 2.7, 850, "Balanced"),
        ("ST07", "Arçelik Seyhan", "Adana", "Mediterranean", "Compact", 180, "2019-05-01", 2.3, 700, "Value"),
        ("ST08", "Arçelik Selçuklu", "Konya", "Central Anatolia", "Compact", 170, "2020-09-01", 2.3, 650, "Kitchen"),
        # v2.1: 16 more stores so store-level analysis (e.g. clustering) has enough rows
        ("ST09", "Arçelik Beşiktaş", "Istanbul", "Marmara", "Flagship", 400, "2012-05-01", 15.7, 1400, "Premium"),
        ("ST10", "Arçelik Ataşehir", "Istanbul", "Marmara", "Standard", 320, "2017-03-01", 15.7, 1150, "Kitchen"),
        ("ST11", "Arçelik Ümraniye", "Istanbul", "Marmara", "Standard", 290, "2015-08-01", 15.7, 1100, "Value"),
        ("ST12", "Arçelik Keçiören", "Ankara", "Central Anatolia", "Standard", 270, "2016-09-01", 5.9, 950, "Value"),
        ("ST13", "Arçelik Yenimahalle", "Ankara", "Central Anatolia", "Standard", 260, "2019-04-01", 5.9, 900, "Laundry"),
        ("ST14", "Arçelik Bornova", "Izmir", "Aegean", "Standard", 300, "2014-02-01", 4.5, 1050, "Kitchen"),
        ("ST15", "Arçelik Buca", "Izmir", "Aegean", "Compact", 190, "2021-06-01", 4.5, 750, "Laundry"),
        ("ST16", "Arçelik Osmangazi", "Bursa", "Marmara", "Standard", 250, "2017-10-01", 3.2, 850, "Laundry"),
        ("ST17", "Arçelik Konyaaltı", "Antalya", "Mediterranean", "Standard", 260, "2016-04-01", 2.7, 900, "Premium"),
        ("ST18", "Arçelik Çukurova", "Adana", "Mediterranean", "Standard", 230, "2018-11-01", 2.3, 800, "Balanced"),
        ("ST19", "Arçelik Şahinbey", "Gaziantep", "Southeastern Anatolia", "Standard", 240, "2017-07-01", 2.2, 820, "Value"),
        ("ST20", "Arçelik Melikgazi", "Kayseri", "Central Anatolia", "Compact", 200, "2020-03-01", 1.4, 650, "Kitchen"),
        ("ST21", "Arçelik Yenişehir", "Mersin", "Mediterranean", "Compact", 210, "2019-09-01", 1.9, 700, "Balanced"),
        ("ST22", "Arçelik Tepebaşı", "Eskişehir", "Central Anatolia", "Compact", 180, "2021-02-01", 0.9, 550, "Laundry"),
        ("ST23", "Arçelik Atakum", "Samsun", "Black Sea", "Compact", 180, "2020-08-01", 1.4, 600, "Kitchen"),
        ("ST24", "Arçelik Ortahisar", "Trabzon", "Black Sea", "Compact", 170, "2022-01-01", 0.8, 520, "Value"),
    ],
    columns=["store_id", "store_name", "city", "region", "store_format", "size_sqm", "opened_date",
             "city_population_m", "avg_daily_footfall", "store_profile"],
)
# R1 (traffic & city size): transactions scale with footfall^0.85 and population^0.10
stores["_traffic"] = (stores.avg_daily_footfall / 1000) ** 0.85 * (stores.city_population_m / 5) ** 0.10
# Climate: hot southern cities buy more air conditioners, cold Konya fewer
AC_CLIMATE = {"Antalya": 1.7, "Adana": 1.7, "Mersin": 1.7, "Gaziantep": 1.5, "Izmir": 1.2, "Istanbul": 1.0,
              "Bursa": 0.9, "Samsun": 0.8, "Ankara": 0.8, "Kayseri": 0.7, "Eskişehir": 0.7, "Trabzon": 0.7, "Konya": 0.6}

# Structural randomness (store quirks, new staff) uses its own generator, so the main sales stream
# stays identical whether or not staff.csv already exists.
rng_struct = np.random.default_rng(SEED + 7)
# R5 (store-to-store variation): stores with the same profile are similar, not identical
CAT_NAMES = ["Washing Machine", "Dryer", "Refrigerator", "Dishwasher", "Oven", "Air Conditioner"]
stores["_cat_jitter"] = [dict(zip(CAT_NAMES, rng_struct.lognormal(0, 0.15, len(CAT_NAMES)))) for _ in range(len(stores))]
stores["_tier_jitter"] = rng_struct.normal(0, 0.30, len(stores))
stores["_bundle_jitter"] = rng_struct.lognormal(0, 0.20, len(stores))
# R7 (store momentum): each store has its own underlying monthly volume trend (-1% .. +2% per month),
# NOT known when targets are set, so growing stores over-achieve later in the period.
stores["_trend"] = np.clip(rng_struct.normal(0.004, 0.008, len(stores)), -0.010, 0.020)

# R5 (store personality): category mix, bundle propensity, price-tier preference, promo habits
PROFILE = {
    #           category multipliers                                         bundle mult (W+D, kitchen)  tier pref  promo depths & probs
    "Premium": dict(cat={}, wd=1.0, ks=1.0, tier=+1.2, promo=([0, 0.05], [0.75, 0.25])),
    "Kitchen": dict(cat={"Refrigerator": 1.3, "Dishwasher": 1.6, "Oven": 1.6, "Washing Machine": 0.75, "Dryer": 0.6},
                    wd=0.6, ks=2.8, tier=0.0, promo=([0, 0.05, 0.10], [0.45, 0.40, 0.15])),
    "Laundry": dict(cat={"Washing Machine": 1.6, "Dryer": 2.0, "Dishwasher": 0.7, "Oven": 0.6, "Refrigerator": 0.8},
                    wd=2.8, ks=0.5, tier=0.0, promo=([0, 0.05, 0.10], [0.45, 0.40, 0.15])),
    "Value":   dict(cat={}, wd=1.0, ks=1.0, tier=-1.2, promo=([0, 0.05, 0.10, 0.15], [0.20, 0.35, 0.30, 0.15])),
    "Balanced": dict(cat={}, wd=1.0, ks=1.0, tier=0.0, promo=([0, 0.05, 0.10], [0.45, 0.40, 0.15])),
}

# =============================================================================
# 2. Staff: tenure and skill (names/roles/hire dates kept from existing file)
# =============================================================================
existing = DATA_DIR / "staff.csv"
STAFF_COLS = ["staff_id", "store_id", "full_name", "role", "hire_date"]
staff = (pd.read_csv(existing, dtype=str)[STAFF_COLS] if existing.exists() else pd.DataFrame(columns=STAFF_COLS))
FIRST = ["Ahmet", "Mehmet", "Ayşe", "Fatma", "Emre", "Zeynep", "Burak", "Elif", "Can", "Merve", "Murat", "Selin",
         "Oğuz", "Deniz", "Hakan", "Ece", "Kerem", "Büşra", "Serkan", "Gizem", "Onur", "Derya", "Tolga", "İrem",
         "Volkan", "Seda", "Barış", "Cansu", "Eren", "Pınar", "Uğur", "Nazlı", "Kaan", "Sibel", "Yusuf", "Tuğba",
         "Cem", "Melis", "Alper", "Ebru", "Furkan", "Gamze", "Hande", "Ilgaz", "Kübra", "Levent", "Neslihan", "Ozan"]
LAST = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Yıldırım", "Öztürk", "Aydın", "Özdemir", "Arslan",
        "Doğan", "Kılıç", "Aslan", "Çetin", "Kara", "Koç", "Kurt", "Özkan", "Şimşek", "Polat", "Erdoğan", "Güneş",
        "Aksoy", "Tekin", "Ünal", "Bulut", "Korkmaz", "Avcı", "Taş"]
PER_FORMAT = {"Flagship": 5, "Standard": 4, "Compact": 3}
taken = set(staff.full_name.str.strip())
next_id = 1 + max([int(x[2:]) for x in staff.staff_id] or [0])
new_rows = []
for st_row in stores.itertuples():
    if (staff.store_id == st_row.store_id).any():
        continue                                   # existing staff (and any manual name edits) are kept
    for i in range(PER_FORMAT[st_row.store_format]):
        while (name := f"{rng_struct.choice(FIRST)} {rng_struct.choice(LAST)}") in taken:
            pass
        taken.add(name)
        hire = START - pd.Timedelta(days=int(rng_struct.integers(60, 365 * 11)))
        new_rows.append((f"SP{next_id:02d}", st_row.store_id, name,
                         ["Store Manager", "Senior Sales Consultant"][i] if i < 2 else "Sales Consultant",
                         hire.date().isoformat()))
        next_id += 1
staff = pd.concat([staff, pd.DataFrame(new_rows, columns=STAFF_COLS)], ignore_index=True)

staff["hire_date"] = pd.to_datetime(staff.hire_date)
tenure_start = ((START - staff.hire_date).dt.days / 30.44).clip(lower=1).to_numpy()  # months at 1 Sep 2025
# Latent skill z ~ N(0,1), mildly correlated with tenure (experienced staff are a bit better on average)
tz = (np.log(tenure_start) - np.log(tenure_start).mean()) / np.log(tenure_start).std()
skill_z = 0.30 * tz + np.sqrt(1 - 0.30 ** 2) * rng.normal(0, 1, len(staff))
# Observed skill_level 1-5 (e.g. a manager's rating): latent skill + rating noise
staff["skill_level"] = np.clip(np.round(3 + 1.15 * skill_z + rng.normal(0, 0.45, len(staff))), 1, 5).astype(int)
staff["tenure_months"] = ((END - staff.hire_date).dt.days / 30.44).round().astype(int)  # as of 31 Oct 2026
ROLE_SHARE = {"Store Manager": 0.75, "Senior Sales Consultant": 1.05, "Sales Consultant": 1.0}  # selling time

# =============================================================================
# 3. Models (now incl. air conditioners) and matched rivals
# =============================================================================
CAT_SPEC = {  # unit, capacities, noise range (dB), price range (TRY, Oct 2026)
    "Washing Machine": ("kg", [8, 9, 10, 11], (69, 77), (24000, 46000)),
    "Dryer": ("kg", [8, 9, 10], (62, 66), (29000, 52000)),
    "Refrigerator": ("L", [420, 480, 540, 590, 640], (34, 42), (33000, 95000)),
    "Dishwasher": ("place settings", [12, 13, 14, 15], (41, 49), (23000, 44000)),
    "Oven": ("L", [66, 71, 72, 80], (44, 52), (19000, 42000)),
    "Air Conditioner": ("BTU", [9000, 12000, 18000, 24000], (19, 28), (21000, 62000)),
}
CAT_CODE = {"Washing Machine": "WM", "Dryer": "DR", "Refrigerator": "RF", "Dishwasher": "DW", "Oven": "OV",
            "Air Conditioner": "AC"}
MODEL_COUNTS = {"Washing Machine": (4, 3), "Dryer": (3, 2), "Refrigerator": (4, 3), "Dishwasher": (3, 3),
                "Oven": (3, 2), "Air Conditioner": (3, 2)}
ENERGY = ["A", "B", "C", "D"]
UNIT_SUFFIX = {"kg": "kg", "L": "L", "place settings": " PS", "BTU": " BTU"}

model_rows = []
for cat, (n_arc, n_beko) in MODEL_COUNTS.items():
    unit, caps, (nlo, nhi), (plo, phi) = CAT_SPEC[cat]
    for brand, n in (("Arçelik", n_arc), ("Beko", n_beko)):
        for i in range(n):
            tier = i / max(n - 1, 1) * (0.75 if brand == "Beko" else 1.0)   # 0 = entry, 1 = premium
            cap = caps[min(int(round(tier * (len(caps) - 1))), len(caps) - 1)]
            price = (plo + tier * (phi - plo) * rng.uniform(0.9, 1.05)) * (0.88 if brand == "Beko" else 1.0)
            model_rows.append({
                "model_id": f"{'ARC' if brand == 'Arçelik' else 'BEK'}-{CAT_CODE[cat]}-{i + 1:02d}",
                "brand": brand, "category": cat,
                "model_name": f"{brand} {CAT_CODE[cat]} {cap}{UNIT_SUFFIX[unit]}{['', ' Pro', ' Plus', ' Premium'][min(i, 3)]}",
                "capacity": cap, "capacity_unit": unit,
                "energy_class": ENERGY[min(3, int(rng.integers(0, 2) + round((1 - tier) * 2)))],
                "noise_db": int(round(nhi - tier * (nhi - nlo) + rng.normal(0, 0.8))),
                "warranty_years": 3 if brand == "Arçelik" else 2 + int(tier > 0.5),
                "list_price_try": int(round(price / 100) * 100 - 1),
                "_tier": tier,
            })
models = pd.DataFrame(model_rows)

RIVAL_BRANDS = {"Bosch": 1.12, "Samsung": 1.05, "LG": 1.07, "Vestel": 0.85}
rival_rows = []
for idx, m in models.iterrows():
    brand = list(RIVAL_BRANDS)[idx % 4]
    rival_rows.append({
        "rival_model_id": f"RV-{brand[:3].upper()}-{CAT_CODE[m.category]}-{idx + 1:02d}",
        "matched_model_id": m.model_id, "brand": brand, "category": m.category,
        "model_name": f"{brand} {CAT_CODE[m.category]}-{m.capacity}{rng.choice(['X', 'S', 'E'])}",
        "capacity": m.capacity, "capacity_unit": m.capacity_unit,
        "energy_class": ENERGY[int(np.clip(ENERGY.index(m.energy_class) + rng.choice([-1, 0, 0, 1]), 0, 3))],
        "noise_db": int(m.noise_db + rng.integers(-2, 3)),
        "warranty_years": 2 + (1 if brand == "Samsung" and m.category == "Washing Machine" else 0),
        "list_price_try": int(round(m.list_price_try * RIVAL_BRANDS[brand] * rng.uniform(0.95, 1.05) / 100) * 100 - 1),
    })
rivals = pd.DataFrame(rival_rows)

# Fast per-category lookups for basket sampling
CATS = list(CAT_SPEC)
CAT_MODELS = {c: models.index[models.category == c].to_numpy() for c in CATS}
M_PRICE = models.list_price_try.to_numpy(float)
M_TIER = models._tier.to_numpy()
M_BRAND = models.brand.to_numpy()

# =============================================================================
# 4. Calendar: seasonality, holidays, weekdays
# =============================================================================
MONTH_IDX = {1: 0.85, 2: 0.80, 3: 0.92, 4: 0.98, 5: 1.03, 6: 1.05, 7: 1.03,
             8: 1.00, 9: 0.95, 10: 0.97, 11: 1.30, 12: 1.05}
# R4 (seasonality): category popularity by month. Summer lifts air conditioners and fridges.
CAT_SEASON = {
    "Washing Machine": {m: 1.0 for m in range(1, 13)},
    "Dryer": {1: 1.5, 2: 1.4, 3: 1.1, 4: 0.8, 5: 0.6, 6: 0.5, 7: 0.5, 8: 0.6, 9: 0.9, 10: 1.2, 11: 1.4, 12: 1.5},
    "Refrigerator": {1: 0.8, 2: 0.8, 3: 0.9, 4: 1.0, 5: 1.25, 6: 1.5, 7: 1.6, 8: 1.4, 9: 1.0, 10: 0.9, 11: 1.0, 12: 0.85},
    "Dishwasher": {m: 1.0 for m in range(1, 13)},
    "Oven": {1: 1.0, 2: 0.95, 3: 1.05, 4: 1.0, 5: 1.1, 6: 1.1, 7: 1.0, 8: 1.0, 9: 1.0, 10: 1.0, 11: 1.1, 12: 1.15},
    "Air Conditioner": {1: 0.25, 2: 0.25, 3: 0.4, 4: 0.8, 5: 1.6, 6: 2.8, 7: 3.2, 8: 2.4, 9: 1.0, 10: 0.45, 11: 0.35, 12: 0.3},
}
CAT_BASE = {"Washing Machine": 0.27, "Dryer": 0.10, "Refrigerator": 0.23, "Dishwasher": 0.16, "Oven": 0.12,
            "Air Conditioner": 0.12}
WEEKDAY_IDX = [0.85, 0.80, 0.85, 0.90, 1.05, 1.45, 1.10]   # Mon..Sun
WEDDING_MONTHS = {5, 6, 7, 8, 9}                          # çeyiz season: more kitchen sets
# R4 (pre-holiday): the two weeks before Ramazan Bayramı (~20 Mar 2026), Kurban Bayramı (~27 May 2026)
# and New Year lift all sales; Black Friday ("Efsane Cuma", 20-30 Nov) lifts them most.
PRE_HOLIDAY = [(pd.Timestamp("2025-12-18"), pd.Timestamp("2025-12-31"), 1.25, "New Year"),
               (pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-19"), 1.30, "Ramazan Bayramı"),
               (pd.Timestamp("2026-05-13"), pd.Timestamp("2026-05-26"), 1.30, "Kurban Bayramı")]


def holiday_mult(d: pd.Timestamp) -> float:
    if d.month == 11 and 20 <= d.day <= 30:
        return 1.7
    for a, b, mult, _ in PRE_HOLIDAY:
        if a <= d <= b:
            return mult
    return 1.0


def price_factor(period: pd.Period) -> float:
    return (1 + MONTHLY_PRICE_INFLATION) ** (-(PRICE_REF_MONTH - period).n)


# =============================================================================
# 5. Basket sampling (shared by the simulation and the target calculation)
# =============================================================================
HAGGLE = ([0.0, 0.0, 0.02, 0.03, 0.05], [0.35, 0.20, 0.20, 0.15, 0.10])   # individual extra discount


def category_weights(store: pd.Series, month: int) -> np.ndarray:
    prof = PROFILE[store.store_profile]
    w = np.array([CAT_BASE[c] * CAT_SEASON[c][month] * prof["cat"].get(c, 1.0) * store["_cat_jitter"][c]
                  * (AC_CLIMATE[store.city] if c == "Air Conditioner" else 1.0) for c in CATS])
    return w / w.sum()


def pick_model(cat: str, tier_pref: float, brand: str | None = None) -> int:
    """R5: tier preference > 0 favours premium models, < 0 favours entry models."""
    idx = CAT_MODELS[cat]
    if brand is not None and rng.random() < 0.85:
        same = idx[M_BRAND[idx] == brand]
        idx = same if len(same) else idx
    w = np.exp(tier_pref * (M_TIER[idx] - 0.5)) * (1.6 - M_TIER[idx])
    return int(rng.choice(idx, p=w / w.sum()))


def sample_basket(store: pd.Series, month: int, promo: float, cat_w: np.ndarray):
    """One transaction: returns (bundle_type, [(model_idx, qty, discount)])."""
    prof = PROFILE[store.store_profile]
    tier = prof["tier"] + store["_tier_jitter"]
    haggle = float(rng.choice(HAGGLE[0], p=HAGGLE[1]))
    p_wd = 0.06 * prof["wd"] * store["_bundle_jitter"]
    p_ks = (0.06 if month in WEDDING_MONTHS else 0.03) * prof["ks"] * store["_bundle_jitter"]
    r = rng.random()
    if r < p_wd:
        wm = pick_model("Washing Machine", tier)
        disc = min(promo + haggle + 0.05, 0.28)
        return "Washer+Dryer", [(wm, 1, disc), (pick_model("Dryer", tier, M_BRAND[wm]), 1, disc)]
    if r < p_wd + p_ks:
        rf = pick_model("Refrigerator", tier)
        disc = min(promo + haggle + 0.08, 0.30)
        return "Kitchen Set", [(rf, 1, disc), (pick_model("Dishwasher", tier, M_BRAND[rf]), 1, disc),
                               (pick_model("Oven", tier, M_BRAND[rf]), 1, disc)]
    cat = CATS[rng.choice(len(CATS), p=cat_w)]
    # R6: deeper discounts make 2-unit purchases more likely
    qty = 2 if rng.random() < 0.02 + 0.20 * promo else 1
    return "", [(pick_model(cat, tier), qty, min(promo + haggle, 0.25))]


# =============================================================================
# 6. Monthly performance with persistence (R1 skill/tenure, R3 previous month)
# =============================================================================
RHO, SIGMA = 0.70, 0.16          # month-to-month persistence and shock size (log scale)
log_perf = np.zeros((len(staff), len(MONTHS)))
mu = np.zeros_like(log_perf)
for t, per in enumerate(MONTHS):
    tenure_t = tenure_start + t                                  # months of tenure in this month
    # R1: skill and (diminishing) tenure raise the expected performance level
    mu[:, t] = 0.17 * skill_z + 0.05 * np.log(tenure_t / 36)
    if t == 0:
        log_perf[:, t] = mu[:, t] + rng.normal(0, SIGMA / np.sqrt(1 - RHO ** 2), len(staff))
    else:  # R3: this month's deviation carries over ~70% of last month's
        log_perf[:, t] = mu[:, t] + RHO * (log_perf[:, t - 1] - mu[:, t - 1]) + rng.normal(0, SIGMA, len(staff))
perf = np.exp(log_perf)

# R2 (month-end pace): split each month into days 1-15 and 16-end.
first_half = perf * np.exp(rng.normal(0, 0.10, perf.shape))
# Second half keeps 60% of the first-half deviation (behind tends to stay behind)...
second_half = perf * (first_half / perf) ** 0.6 * np.exp(rng.normal(0, 0.10, perf.shape))
# ...but strong sellers who are behind at day 15 often push harder in the second half
behind = first_half < 0.97
catch_prob = sigmoid(2.6 * skill_z[:, None] - 0.7)
catches_up = behind & (rng.random(perf.shape) < catch_prob)
second_half = np.where(catches_up, second_half * (1 + 1.3 * (1 - first_half) + 0.08), second_half)

# =============================================================================
# 7. Daily simulation
# =============================================================================
BASE_TX = 1.25                     # transactions per staff-day at traffic 1.0, no promo, performance 1.0
PROMO_ELASTICITY = 2.5             # R6: a 10% promotion lifts transactions by ~25%
store_by_id = stores.set_index("store_id")
staff_store = staff.store_id.to_numpy()
staff_role = staff.role.map(ROLE_SHARE).to_numpy()
month_ix = {p: i for i, p in enumerate(MONTHS)}
dates = pd.date_range(START, END, freq="D")

promo_plan = {}                    # (store, date) -> store-wide promotion depth (planned, known in advance)
lines, tx_n, bundle_n = [], 0, 0
for date in dates:
    per, m = date.to_period("M"), date.month
    t = month_ix[per]
    pf = price_factor(per)
    day_base = MONTH_IDX[m] * WEEKDAY_IDX[date.day_of_week] * holiday_mult(date)
    for sid, store in store_by_id.iterrows():
        depths, probs = PROFILE[store.store_profile]["promo"]
        promo = float(rng.choice(depths, p=probs))
        if m == 11 and 20 <= date.day <= 30:
            promo = float(rng.choice([0.15, 0.20]))
        elif holiday_mult(date) > 1:
            promo = max(promo, 0.05)
        promo_plan[(sid, date)] = promo
        cat_w = category_weights(store, m)
        for s in np.where(staff_store == sid)[0]:
            pace = first_half[s, t] if date.day <= 15 else second_half[s, t]
            lam = (BASE_TX * store["_traffic"] * day_base * (1 + PROMO_ELASTICITY * promo) * staff_role[s] * pace
                   * (1 + store["_trend"]) ** t)                 # R7: store momentum (unknown to targets)
            for _ in range(rng.poisson(lam)):
                tx_n += 1
                btype, items = sample_basket(store, m, promo, cat_w)
                bid = ""
                if btype:
                    bundle_n += 1
                    bid = f"B{bundle_n:05d}"
                for mi, qty, disc in items:
                    unit_price = int(round(M_PRICE[mi] * pf / 10) * 10 - 1)
                    gross = unit_price * qty
                    disc_amt = round(gross * disc, 2)
                    lines.append((f"T{tx_n:06d}", date.date(), sid, staff.staff_id[s], models.model_id[mi], qty,
                                  unit_price, round(disc, 2), disc_amt, round(gross - disc_amt, 2), bid, btype, promo))

sales = pd.DataFrame(lines, columns=["transaction_id", "date", "store_id", "staff_id", "model_id", "quantity",
                                     "unit_price_try", "discount_pct", "discount_try", "net_amount_try",
                                     "bundle_id", "bundle_type", "promo_pct"])
sales.insert(0, "line_id", [f"L{i + 1:07d}" for i in range(len(sales))])

# =============================================================================
# 8. Targets, set in advance from EXPECTED sales of an average performer (perf = 1)
# =============================================================================
TARGET_STRETCH = 1.07             # targets sit ~7% above an average performer's expected sales
# Expected revenue per transaction for each store-month, by Monte Carlo with no promotion;
# the planned promotion then scales count (1 + 2.5p) and price (1 - p) per day.
target_rows = []
for sid, store in store_by_id.iterrows():
    for per in MONTHS:
        cat_w = category_weights(store, per.month)
        pf = price_factor(per)
        rev, units = [], []
        for _ in range(1500):
            _, items = sample_basket(store, per.month, 0.0, cat_w)
            rev.append(sum(M_PRICE[mi] * pf * q * (1 - d) for mi, q, d in items))
            units.append(sum(q for _, q, _ in items))
        e_rev, e_units = np.mean(rev), np.mean(units)
        days = pd.date_range(per.start_time, per.end_time, freq="D")
        e_tx = sum(BASE_TX * store["_traffic"] * MONTH_IDX[d.month] * WEEKDAY_IDX[d.day_of_week] * holiday_mult(d)
                   * (1 + PROMO_ELASTICITY * promo_plan[(sid, d)]) * (1 - promo_plan[(sid, d)]) for d in days)
        e_tx_units = sum(BASE_TX * store["_traffic"] * MONTH_IDX[d.month] * WEEKDAY_IDX[d.day_of_week]
                         * holiday_mult(d) * (1 + PROMO_ELASTICITY * promo_plan[(sid, d)]) for d in days)
        for s in np.where(staff_store == sid)[0]:
            target_rows.append({"month": str(per), "staff_id": staff.staff_id[s], "store_id": sid,
                                "target_revenue_try": int(round(e_tx * staff_role[s] * e_rev * TARGET_STRETCH, -4)),
                                "target_units": int(round(e_tx_units * staff_role[s] * e_units * TARGET_STRETCH))})
targets = pd.DataFrame(target_rows)

# =============================================================================
# 9. Write
# =============================================================================
stores.drop(columns=[c for c in stores.columns if c.startswith("_")]).to_csv(DATA_DIR / "stores.csv", index=False)
out_staff = staff.assign(hire_date=staff.hire_date.dt.date)
out_staff[["staff_id", "store_id", "full_name", "role", "hire_date", "tenure_months", "skill_level"]] \
    .to_csv(DATA_DIR / "staff.csv", index=False)
models.drop(columns="_tier").to_csv(DATA_DIR / "models.csv", index=False)
rivals.to_csv(DATA_DIR / "rivals.csv", index=False)
sales.to_csv(DATA_DIR / "sales.csv", index=False)
targets.to_csv(DATA_DIR / "targets.csv", index=False)

print(f"stores={len(stores)} staff={len(staff)} models={len(models)} rivals={len(rivals)}")
print(f"sales lines={len(sales):,} transactions={sales.transaction_id.nunique():,} bundles={bundle_n:,}")
print(f"revenue total = {sales.net_amount_try.sum():,.0f} TRY")
print(f"Wrote CSVs to {DATA_DIR}")
