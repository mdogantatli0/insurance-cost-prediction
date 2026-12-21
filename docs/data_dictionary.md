# Data Dictionary

Source file: `data/insurance.csv` (1,338 rows, 7 columns). Widely distributed as the Kaggle *Medical Cost Personal Datasets*; it originates from the book *Machine Learning with R* (B. Lantz) and is commonly described as **simulated from US demographic statistics**.

| Raw column | Name in code | Type | Values / range | Description |
|---|---|---|---|---|
| `age` | `Age` | int | 18 – 64 | Age of the primary beneficiary |
| `sex` | `Sex` | category | female, male | Gender of the insurance contractor |
| `bmi` | `BMI` | float | 15.96 – 53.13 | Body-mass index, kg/m². WHO: < 18.5 under, 18.5–24.9 normal, 25–29.9 over, **≥ 30 obese** |
| `children` | `Children` | int | 0 – 5 | Number of dependents covered by the insurance |
| `smoker` | `Smoker` | category | yes, no | Smoking status |
| `region` | `Region` | category | northeast, northwest, southeast, southwest | Beneficiary's residential area in the US |
| `charges` | `Charges` | float | 1,121.87 – 63,770.43 | **Target.** Individual medical costs billed by health insurance (USD) |

## Engineered features (created inside the pipeline)

| Feature | Definition | Why |
|---|---|---|
| `Obese` | `BMI >= 30` | WHO obesity threshold |
| `Smoker Obese` | `Smoker == "yes"` and `Obese == 1` | Obesity only matters for smokers (see `notebooks/01_EDA.ipynb`, section 6); this single feature lifts CV R² from 0.73 to 0.84 |

## Data-quality summary

| Check | Result |
|---|---|
| Missing values | 0 |
| Exact duplicate rows | 1 (removed -> 1,337 rows) |
| Invalid categories / out-of-range values | 0 (enforced by `insurance_cost.data.validate`) |
| Class balance (`Smoker`) | 20.5 % smokers -> train/test split is stratified |
