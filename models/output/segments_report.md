# Store segments — K-Means

- 24 stores, 13 standardised features: share_air_conditioner, share_dishwasher, share_dryer, share_oven, share_refrigerator, share_washing_machine, bundle_washer_dryer, bundle_kitchen_set, avg_selling_price, discount_rate, unit_growth_yoy, sales_vs_target, units_per_day.
- Chosen k = 4: highest silhouette (0.37) among options where every segment has at least 3 stores (sizes 9/6/5/4). Adding a cluster beyond k = 4 cuts inertia by only 16% (vs 32% for reaching k = 4), i.e. the elbow flattens.

## k scan

|   k |   inertia |   silhouette |   smallest_segment | sizes       |
|----:|----------:|-------------:|-------------------:|:------------|
|   2 |   206.31  |        0.32  |                  5 | 19/5        |
|   3 |   148.776 |        0.309 |                  5 | 13/6/5      |
|   4 |   101.272 |        0.373 |                  4 | 9/6/5/4     |
|   5 |    85.486 |        0.369 |                  1 | 9/5/5/4/1   |
|   6 |    70.653 |        0.342 |                  1 | 6/5/5/4/3/1 |

## Segments

| segment_name         |   stores | total_sales_try   | sales_share   | avg_selling_price   | discount_rate   | store_list                                                                               | recommended_action                                                                                                                     |
|:---------------------|---------:|:------------------|:--------------|:--------------------|:----------------|:-----------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| Premium              |        4 | ₺602M             | 33%           | ₺31,615             | 5.5%            | Kadıköy, Çankaya, Beşiktaş, Konyaaltı                                                    | Lead with top-tier models plus an extended-warranty pack; sell premium kitchen/laundry pairs instead of discounting.                   |
| Value & promo-driven |        9 | ₺507M             | 28%           | ₺23,799             | 10.0%           | Nilüfer, Muratpaşa, Seyhan, Ümraniye, Keçiören, Çukurova, Şahinbey, Yenişehir, Ortahisar | Entry-model 2-piece bundles at sharp price points, timed to pre-holiday weeks; use volume, not deeper discounts.                       |
| Kitchen renovators   |        6 | ₺412M             | 22%           | ₺26,591             | 8.5%            | Bakırköy, Selçuklu, Ataşehir, Bornova, Melikgazi, Atakum                                 | Kitchen-set bundle (fridge + dishwasher + built-in oven) with a free kitchen-planning visit; push hardest in wedding season (May-Sep). |
| Laundry volume       |        5 | ₺314M             | 17%           | ₺26,409             | 8.0%            | Karşıyaka, Yenimahalle, Buca, Osmangazi, Tepebaşı                                        | Washer + dryer bundle (9 kg washer + heat-pump dryer) with free installation; offer the dryer at every washer sale.                    |

Agreement with the generator's built-in `store_profile` (adjusted Rand index, 1 = identical): 0.80.

Charts: `segments_elbow_silhouette.png`, `segments_map.png`, `segments_profiles.png`. Per-store table: `data/store_segments.csv`.