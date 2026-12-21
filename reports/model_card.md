# Model Card – Insurance Cost Regressor

## Model details
* **Type:** scikit-learn `Pipeline`: `InsuranceFeatures` → `ColumnTransformer` (StandardScaler, OneHotEncoder, passthrough) → `LinearRegression`.
* **Artefact:** `models/insurance_cost_model.joblib` (+ `interval_quantiles.json`, `metrics.json`).
* **Version:** 1.0.0 · trained with `python -m insurance_cost.train` (seed 42).
* **Input:** age (int), sex, BMI (float), children (int), smoker (yes/no), region.
* **Output:** predicted annual medical insurance charges (USD), optionally with a 90 % prediction interval.

## Intended use
Teaching and demonstration of an end-to-end regression workflow. **Not** intended for real underwriting, pricing, claims decisions or medical advice.

## Training data
`data/insurance.csv`, 1,338 rows (1,337 after removing one duplicate); 80 % (1,069 rows) used for training, 20 % (268 rows) held out, stratified by smoking status. The dataset is widely reported to be simulated from US demographic statistics.

## Performance
| Metric | Cross-validation (train) | Test |
|---|---|---|
| R² | 0.844 ± 0.035 | 0.918 (95 % CI 0.874–0.951) |
| MAE (USD) | 2,701 | 2,140 (95 % CI 1,835–2,484) |
| RMSE (USD) | 4,726 | 3,440 |
| 90 % interval coverage | – | 91.8 % |

The test score is optimistic relative to cross-validation; plan for R² ≈ 0.84–0.92.

## Behaviour
Most important inputs: smoking status, BMI (through the smoker × obese interaction) and age. Sex and region have negligible influence. Errors are roughly constant in dollars (MAE ≈ 2.0–2.6k across segments) and therefore largest in relative terms for low-cost people.

## Known weaknesses
* Under-predicts a minority (≈ 9 % of non-smokers) with unexplained high costs; prediction intervals for non-smokers are wide and right-skewed.
* Uses a hard BMI = 30 threshold for the obese-smoker effect; real risk is smoother.
* Interval coverage for smokers (85.5 % on 55 test cases) is slightly below nominal.
* Residuals are non-normal; do not use normal-theory intervals.

## Ethical considerations
Smoking status and BMI are health-related attributes; using them to price insurance is restricted in many places. Sex and region carry almost no weight in the model, but accuracy is not identical across groups (MAE gap ≈ 360 USD between sexes). Any real use requires a legal, actuarial and fairness review, monitoring for drift, and human oversight.

## Out-of-scope inputs
Ages outside 18–64, BMI outside ≈ 16–53, more than 5 children, or regions outside the four US regions in the data. Unknown categories are encoded as all-zeros rather than raising an error, so validate inputs upstream.
