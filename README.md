# Medical Insurance Cost Prediction

A machine learning project that predicts individual medical insurance charges from personal
features such as age, sex, BMI, number of children, smoking status and region.

**Team:** Muhammed Doğan Tatlı (221504037) · Sudenaz Aytekin (221504027)

## Project Overview

| | |
|---|---|
| **Task** | Regression (predicting a numerical value: insurance charges in USD) |
| **Dataset** | Medical Cost Personal Datasets, 1,338 records (1,337 after removing 1 duplicate), 6 features |
| **Best Model** | Linear Regression |
| **Test Performance** | R² = 0.918, MAE = 2,140 USD, RMSE = 3,440 USD |
| **Cross-validation** | R² ≈ 0.84 (5-fold, training set) |

## Workflow

1. **Data Exploration:** Dataset shape, data types, missing values, duplicates, descriptive statistics.
2. **Visualization:** Charges distribution, age and BMI vs charges (by smoking status), charges by category, correlation heatmap.
3. **Data Cleaning & Feature Engineering:**
   - Removed 1 duplicate record (no missing values, no unrealistic values found)
   - Added `Obese` (BMI ≥ 30) and `Smoker Obese` (smoker and obese) features
4. **Preprocessing:**
   - 80% training / 20% testing split (stratified by smoking status)
   - `StandardScaler` for numerical and `OneHotEncoder` for categorical features
5. **Model Training:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
6. **Evaluation:** R², MAE, RMSE, MAPE, 5-fold cross-validation, actual vs predicted plot, error distribution, permutation feature importance and Linear Regression coefficients.

## Results

| Model | R² | MAE (USD) | RMSE (USD) | MAPE (%) | CV R² |
|---|---|---|---|---|---|
| **Linear Regression** | **0.9179** | **2,140** | **3,440** | **26.30** | 0.8425 |
| Decision Tree | 0.9132 | 2,236 | 3,537 | 30.64 | 0.8278 |
| Random Forest | 0.9142 | 2,135 | 3,516 | 29.18 | 0.8370 |
| Gradient Boosting | 0.9169 | 2,130 | 3,460 | 29.47 | 0.8414 |

All models perform very similarly, so the simplest one (Linear Regression) is selected. The test R² is higher
than the cross-validated R², because this particular test split is somewhat easier: expect **R² ≈ 0.84–0.92** on new data.

![Model Comparison](images/model_comparison.png)

### Actual vs Predicted Charges

![Actual vs Predicted](images/actual_vs_predicted.png)

- 30% of predictions are within 10% of the actual charges
- 47% of predictions are within 20% of the actual charges
- 62% of predictions are within 30% of the actual charges

MAPE is high mainly for cheap policies (young non-smokers), where small dollar errors look large in percent.

### Feature Importance

The most important features are **`Smoker Obese`** and **smoking status**, followed by **age**. BMI on its own, sex, region and number of children have very little effect.

![Feature Importance](images/feature_importance.png)

### Key Findings

- Smokers pay about 3.8 times more than non-smokers on average (32,050 vs 8,441 USD).
- Obesity (BMI ≥ 30) matters mostly for smokers: the median charge of smokers goes from about 20k to 41k USD.
- Adding the `Smoker Obese` feature raises the cross-validated R² from about 0.73 to 0.84.
- The model cannot explain about 9% of non-smokers who have unusually high bills, so some uncertainty always remains.

### Example: Same Person, Different Profiles

Predicted charges for a 35-year-old male with 1 child living in the southeast:

| Profile | Predicted Charges |
|---|---|
| Non-smoker, BMI 24 (normal) | 6,694 USD |
| Non-smoker, BMI 33 (obese) | 6,860 USD |
| Smoker, BMI 24 (normal) | 19,850 USD |
| Smoker, BMI 33 (obese) | 40,082 USD |

## Limitations

The dataset is small and widely reported to be simulated, so the results are a learning exercise and not real insurance pricing.

## Division of Work

| Muhammed Doğan Tatlı | Sudenaz Aytekin |
|---|---|
| Data exploration and visualization | Model training |
| Data cleaning and feature engineering | Evaluation and feature importance |
| Preprocessing and train/test split | Saving the model and example predictions |
| Dataset description in the README | Results and interpretation in the README |

Code review and the final README were done together.

## Project Structure

```
insurance-cost-prediction/
├── Insurance_Cost_Prediction.ipynb   # Full code, outputs and visualizations
├── data/
│   └── insurance.csv                 # Dataset
├── models/
│   └── insurance_cost_model.joblib   # Trained model pipeline
├── images/                           # Plots used in README
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Run

```bash
git clone https://github.com/mdogantatli0/insurance-cost-prediction.git
cd insurance-cost-prediction
pip install -r requirements.txt
jupyter notebook Insurance_Cost_Prediction.ipynb
```

Use the saved model:

```python
import joblib
import pandas as pd

model = joblib.load("models/insurance_cost_model.joblib")
person = pd.DataFrame([{"Age": 35, "Sex": "male", "BMI": 33, "Children": 1,
                        "Smoker": "yes", "Region": "southeast",
                        "Obese": 1, "Smoker Obese": 1}])
print(model.predict(person)[0])   # about 40,082 USD
```

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook
