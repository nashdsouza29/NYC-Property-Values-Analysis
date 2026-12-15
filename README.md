# The Next Hot Neighborhood: NYC Property Value Trends Before, During and After COVID-19

**Team:** Adi Hande (aah9170), Nash Dsouza (nd2449)

## Overview
We study how NYC residential property values changed before (2017–2019), during (2020–2021) and after (2022–2025) COVID-19, group neighborhoods into market types with k-means, and predict which neighborhoods will be "rising" (top third of real two-year price growth) using logistic regression and a random forest.

## Data
NYC Citywide Annualized Calendar Sales Update (NYC Open Data, dataset id `w2pb-icbu`), about 745,000 sales from 2016–2025.

The dataset is **not** included in this repository (see `data` for instructions). The notebook downloads it from the Socrata API on the first run and caches it as `nyc_sales.csv` in the same folder (about 1 hour). Later runs read the cached file.

## How to run
```
pip install -r requirements.txt
jupyter notebook capstone_final_project_aah9170_nd2449.ipynb
```
Then run Kernel → Restart Kernel and Run All. `capstone_final_project_aah9170_nd2449.ipynb` is the complete project and runs start to finish; the other files hold each section's code. All random steps use fixed seeds (`random_state=0`, `np.random.seed(0)`).

## Method
1. **Cleaning:** drop non-market sales under $100,000, label property types (1–3 family, co-op, condo, rental building), convert prices to 2025 dollars with CPI-U, remove outliers (|z| ≥ 3 on log price within each property type).
2. **Fair price comparison:** each sale's log price minus its property type's average, so neighborhoods are compared on price level, not on their mix of property types. Only neighborhoods with at least 30 sales in every year 2017–2025 are kept.
3. **Objectives 1–3:** median type-adjusted price per neighborhood and year; growth before, during and after COVID; COVID changes in price and sales volume by property type and neighborhood (with t-tests).
4. **Objective 4:** k-means (k = 3, chosen with elbow and silhouette) on standardized pre, during and post-COVID growth and COVID volume change; extreme neighborhoods set aside. Clusters are descriptive only and are not used by the models.
5. **Objective 5:** target = top third of real price growth from year t to t+2. Features from t−2 to t: price momentum, share of high-priced sales, sales-volume trend. Train on t = 2019–2020, skip 2021 (overlap), test on t = 2022–2023, then forecast 2025–2027 growth from the latest data (t = 2025). Compared against two baselines (always "not rising"; "rose before, rises again") with accuracy, precision, recall, F1 (95% bootstrap intervals) and precision@10.

## Key findings
- **Before COVID (2017–2019):** real, type-adjusted prices were flat for the median neighborhood (+1.2%). The Bronx grew (+10.9%), Brooklyn was flat and Manhattan was already falling (−6.1%).
- **During COVID (2020–21 vs 2018–19):** sales volume dropped for every property type (1–3 family −46%, rental buildings −34%, co-ops −20%, condos −8%) while median real prices rose (co-ops +22%, condos +13%, 1–3 family +8%). Prices fell in 36 of 89 neighborhoods, led by Gowanus (−49%), SoHo (−35%) and Flatiron (−20%).
- **After COVID (2022–2025):** the median neighborhood lost 6.5% in real terms; 58 of 89 are still below their 2019 level. Pre- and post-COVID growth are barely related (correlation 0.10) and no neighborhood was top 10 in both periods.
- **Market types (k-means, k = 3):** 38 Declining, 32 Stable, 11 Rising, 8 outliers. Manhattan is mostly Declining, the Bronx mostly Stable, and most Rising neighborhoods are in Brooklyn (Bedford-Stuyvesant, Crown Heights, Clinton Hill, Fort Greene).
- **Prediction:** logistic regression (F1 0.52) and random forest (F1 0.51) beat "rose before, rises again" (0.18) and "always not rising" (0). Of each model's top 10 picks, 4 and 7 really rose in the two test years (random ≈ 3). Recent growth has a *negative* effect: neighborhoods that fell recently tend to bounce back.
- **Next rising neighborhoods (2025–2027):** Upper Harlem, Lower Washington Heights, Kingsbridge Heights, Soundview, East Harlem, Pelham Parkway South, Downtown-Fulton Mall, Clinton, Brownsville, Baychester.

## Limitations
- Sale prices reflect which homes happened to sell; type adjustment helps, but building quality and size are not fully controlled (square footage is missing for most co-ops and condos).
- Only 89 neighborhoods (Manhattan, the Bronx, Brooklyn) have 30+ sales every year; Queens and Staten Island have almost no 2021 records in the dataset, so they are not covered.
- Only a few prediction windows are available (178 test rows), so model scores have wide confidence intervals.
- 2025 uses the CPI average of the months that were published.

## Contributions
- **Nash Dsouza:** data fetching instructions, data exploration and cleaning, tables and graphs, Objective 1 (pre-pandemic growth), Objective 2 (pandemic effect).
- **Adi Hande:** Objective 3 (post-pandemic growth), Objective 4 (k-means market types), Objective 5 (prediction models and evaluation), final notebook run, findings and report, README and requirements.
- **Both:** project proposal, applying TA feedback (inflation and property-type adjustment, target definition, evaluation), progress presentation.
