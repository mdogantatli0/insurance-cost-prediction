<div align="center">

# 🩺 Medical Insurance Cost Prediction

**An end-to-end, leakage-safe machine-learning project that predicts individual medical insurance charges**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](pyproject.toml)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange?logo=scikitlearn&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen)](tests)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

| Test R² | Test MAE | CV R² | 90 % interval coverage |
|:---:|:---:|:---:|:---:|
| **0.918** | **≈ 2,140 USD** | **0.844 ± 0.035** | **91.8 %** |

<img src="reports/figures/05_smoker_obesity.png" width="48%" alt="Smoking x obesity"/> <img src="reports/figures/11_actual_vs_predicted.png" width="48%" alt="Actual vs predicted"/>

</div>

A tested Python package, two fully documented analysis notebooks (EDA + modelling), statistical hypothesis tests,
regression diagnostics, error / fairness analysis, calibrated prediction intervals, a model card, a command-line tool and a
Streamlit demo app, built on the *Medical Cost Personal Datasets*.

> **Headline result.** A plain *Linear Regression* with one engineered interaction feature (`smoker × obese`)
> matches tuned tree ensembles: **test R² = 0.918, MAE ≈ 2,140 USD** (cross-validated R² 0.844 ± 0.035),
> with 90 % prediction intervals that cover 91.8 % of unseen test cases.

<details>
<summary><b>🇹🇷 Türkçe özet (tıklayın)</b></summary>

Bu proje; yaş, cinsiyet, BMI, çocuk sayısı, sigara kullanımı ve bölge bilgilerinden bir kişinin yıllık **sağlık sigortası masrafını** tahmin eder.
Veri 1.338 kayıttan oluşur (1 tekrar eden kayıt silindi). Veri; doğrulama, istatistiksel testler ve görselleştirmeyle incelenmiş, 8 farklı regresyon modeli
tekrarlı çapraz doğrulama ile karşılaştırılmıştır.

* **En önemli bulgu:** Obezite yalnızca sigara içenlerde masrafı artırıyor (sigara içenlerde medyan 20,2 bin → 40,9 bin USD). Bu etkileşimi tek bir özellik olarak eklemek CV R²'yi 0,73'ten **0,84'e** çıkardı.
* **Seçilen model:** Doğrusal Regresyon (daha karmaşık modellerden istatistiksel olarak farksız ve açıklanabilir). Test R² = **0,918**, ortalama mutlak hata ≈ **2.140 USD**.
* **Sınırlılık:** Sigara içmeyenlerin yaklaşık %9'unun masrafı eldeki özelliklerle açıklanamıyor; veri seti simülasyon kaynaklı olarak biliniyor.
* Her tahmin için **%90 tahmin aralığı** da verilir. Çalıştırma adımları aşağıda "How to run" bölümündedir.

</details>

## Team

| | Name | Student ID |
|---|---|---|
| 👤 | **Muhammed Doğan Tatlı** ([@mdogantatli0](https://github.com/mdogantatli0)) | 221504027 |
| 👤 | **Sudenaz Aytekin** | 2215040257 |

### Division of work

The project was split into two halves that meet at the saved pipeline; both of us reviewed each other's work and wrote the README together.

| Area | Muhammed Doğan Tatlı | Sudenaz Aytekin |
|---|---|---|
| **Focus** | **Data & exploration** | **Modelling & evaluation** |
| **Notebook** | `01_EDA.ipynb`: data quality, distributions, hypothesis tests (t-test, ANOVA, Spearman, VIF), smoker × obesity discovery | `02_Modeling.ipynb`: model comparison, ablations, tuning, selection, diagnostics, error analysis |
| **Code** (`src/insurance_cost/`) | `config.py`, `data.py` (validation, cleaning, stratified split), `features.py` (`InsuranceFeatures` transformer) | `models.py`, `evaluate.py`, `intervals.py`, `train.py`, `predict.py` |
| **Tests** | `test_data.py`, `test_features.py` | `test_model.py` (metrics, intervals, saved model) |
| **Documentation** | `docs/data_dictionary.md`, data & EDA sections of the README | `reports/model_card.md`, results / interpretation / limitations sections of the README |
| **Extras** | Project structure, `pyproject.toml`, `Makefile`, GitHub Actions CI | Streamlit app, command-line prediction, prediction-interval calibration |
| **Together** | README polish, code review, final presentation | |

---

## Table of contents

0. [Team](#team)
1. [Project overview](#1-project-overview)
2. [Key findings](#2-key-findings)
3. [Dataset](#3-dataset)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Model interpretation](#6-model-interpretation)
7. [Error analysis and fairness](#7-error-analysis-and-fairness)
8. [Prediction intervals](#8-prediction-intervals)
9. [Limitations](#9-limitations)
10. [Repository structure](#10-repository-structure)
11. [How to run](#11-how-to-run)
12. [Reproducibility and quality](#12-reproducibility-and-quality)
13. [Technologies](#13-technologies)
14. [License](#14-license)

---

## 1. Project overview

| | |
|---|---|
| **Task** | Supervised regression: predict `charges` (annual medical costs, USD) |
| **Dataset** | *Medical Cost Personal Datasets* – 1,338 rows (1,337 after de-duplication), 6 features |
| **Selected model** | Linear Regression + engineered interaction feature (chosen by cross-validation, one-standard-error rule) |
| **Test performance** | R² = 0.918 (95 % CI 0.874–0.951) · MAE = 2,140 USD (95 % CI 1,835–2,484) · RMSE = 3,440 USD |
| **Cross-validated** | R² = 0.844 ± 0.035 · MAE = 2,701 USD (3×5-fold, training set only) |
| **Baseline (mean)** | R² ≈ 0 · MAE = 9,081 USD |
| **Extras** | Prediction intervals, OLS diagnostics, permutation importance, segment error analysis, Streamlit app, CLI, tests, CI |

## 2. Key findings

1. **Smoking status dominates** the cost: smokers cost 3.8× more on average (32,050 vs 8,441 USD; Cohen's d ≈ 3.2).
2. **Obesity matters only for smokers.** Median charge for smokers rises from 20.2k to 40.9k USD when BMI ≥ 30; for non-smokers it moves from 6.8k to 8.1k. Modelling this **interaction** lifts cross-validated R² from 0.73 to **0.84**; adding plain `Obese` alone does nothing.
3. **Age acts additively** (≈ +258 USD per year); an Age × Smoker term adds nothing.
4. **Sex, region and number of children are nearly irrelevant** (permutation importance ≈ 0; each explains ≲ 1 % of variance).
5. **A simple model is enough.** Ridge, Lasso, Gradient Boosting and Random Forest are statistically tied with Linear Regression (differences smaller than one standard error), so the most transparent one wins.
6. **A log-transformed target hurts** (R² 0.84 → 0.47): costs are additive in dollars, not multiplicative.
7. **There is an accuracy ceiling in the data:** ≈ 9 % of non-smokers have bills > 8k USD above prediction, yet look identical on all recorded features. Better models would need *new data* (e.g. medical history), not a fancier algorithm.

## 3. Dataset

* File: [`data/insurance.csv`](data/insurance.csv) · full description in [`docs/data_dictionary.md`](docs/data_dictionary.md).
* Features: `age`, `sex`, `bmi`, `children`, `smoker`, `region`; target `charges`.
* Quality: 0 missing values, 1 exact duplicate (removed), no out-of-range values; **20.5 % smokers** (hence stratified splitting).
* Provenance: the data comes from the book *Machine Learning with R* and is widely reported to be **simulated from US demographic statistics** – ideal for learning, but not a substitute for real actuarial data (see [Limitations](#9-limitations)).

## 4. Methodology

```
 raw CSV ─▶ validate ─▶ de-duplicate ─▶ stratified 80/20 split
                                           │
                    TRAIN (1,069)          │            TEST (268, untouched until the end)
   ┌───────────────────────────────────┐   │
   │ Pipeline: engineer features ─▶    │   │
   │   scale / one-hot ─▶ model        │   │
   │ 3×5-fold CV  → compare models     │   │
   │ RandomizedSearchCV → tune         │   │
   │ 1-SE rule → pick simplest model   │   │
   │ OOF residuals → interval quantiles│   │
   └───────────────┬───────────────────┘   │
                   └──────── final fit ────▶ one evaluation + bootstrap CIs
```

| Principle | How it is implemented |
|---|---|
| **No data leakage** | Feature engineering (`InsuranceFeatures`), scaling and encoding live *inside* a scikit-learn `Pipeline`; the test set is never used for fitting, tuning, selection or interval calibration |
| **Honest model selection** | Repeated 5-fold CV on the training set + **one-standard-error rule** (simplest model within 1 SE of the best) instead of picking the luckiest number |
| **Evidence-based design** | Every EDA hypothesis is tested with an ablation: engineered features, log vs raw target, Age × Smoker term, tuning |
| **Uncertainty is reported** | Bootstrap CIs for test metrics; residual-quantile prediction intervals with checked coverage |
| **Assumption checking** | OLS fit with robust (HC3) errors, residual/Q-Q/scale-location/Cook's-distance plots, VIF, Breusch–Pagan, Shapiro–Wilk |
| **Fairness awareness** | Error broken down by sex, region, age, BMI and smoker/obese group |

Models compared: mean baseline, Linear Regression, Ridge, Lasso, Elastic Net, Decision Tree, Random Forest, Histogram Gradient Boosting (default and `RandomizedSearchCV`-tuned versions).

## 5. Results

### 5.1 Model comparison (training-set cross-validation, 3×5 folds)

| Model | CV R² | ± std | CV MAE (USD) |
|---|---|---|---|
| Baseline (mean) | −0.006 | 0.011 | 9,141 |
| **Linear Regression** (selected) | **0.8438** | 0.035 | **2,701** |
| Ridge | 0.8438 | 0.035 | 2,704 |
| Lasso | 0.8438 | 0.035 | 2,701 |
| Gradient Boosting | 0.8398 | 0.038 | 2,734 |
| Random Forest | 0.8364 | 0.040 | 2,760 |
| Decision Tree | 0.8308 | 0.039 | 2,952 |
| Elastic Net (default `alpha=1`) | 0.5629 | 0.018 | 6,075 |

Elastic Net's poor score is a bad default penalty, not a model weakness: after tuning its CV MAE falls from 6,075 to 2,695.

![Cross-validated model comparison](reports/figures/10_model_comparison_cv.png)

### 5.2 Ablation studies (Linear Regression, same CV)

| Change | CV R² | CV MAE (USD) |
|---|---|---|
| A. Raw features only | 0.7233 | 4,395 |
| B. + `Obese` flag | 0.7297 | 4,428 |
| **C. + `Obese` + `Smoker Obese` interaction** | **0.8438** | **2,701** |
| C with **log-target** | 0.4656 | 4,250 |
| C + Age × Smoker term | 0.8436 | 2,703 |

### 5.3 Final test-set performance (evaluated once)

| Model | R² | MAE (USD) | RMSE (USD) | MAPE (%) |
|---|---|---|---|---|
| Baseline (mean) | −0.001 | 9,081 | 12,013 | 154.1 |
| **Linear Regression** (selected) | **0.9179** | **2,140** | **3,440** | **26.3** |
| Ridge | 0.9181 | 2,131 | 3,435 | 26.3 |
| Lasso | 0.9179 | 2,140 | 3,439 | 26.3 |
| Gradient Boosting | 0.9169 | 2,130 | 3,460 | 29.5 |
| Random Forest | 0.9142 | 2,135 | 3,516 | 29.2 |
| Decision Tree | 0.9132 | 2,236 | 3,537 | 30.6 |

* **95 % bootstrap CI** (2,000 resamples): R² 0.874–0.951; MAE 1,835–2,484 USD.
* **30 %** of predictions are within 10 % of the true charge, **47 %** within 20 %, **62 %** within 30 %.
* ⚠️ The test R² (0.918) is higher than the CV R² (0.844): this particular split contains relatively few hard cases. **Expect R² between ≈ 0.84 and ≈ 0.92 on new data**, not a flat 0.92.
* MAPE looks high only because cheap policies (young non-smokers) make small dollar errors large in relative terms.

![Actual vs predicted](reports/figures/11_actual_vs_predicted.png)

## 6. Model interpretation

**Coefficients** (OLS on the training set, HC3 robust 95 % CIs, USD, other features held fixed):

| Effect | Estimate | 95 % CI |
|---|---|---|
| Smoker (vs non-smoker) | **+13,155** | 12,329 – 13,981 |
| Obese **and** smoker (extra) | **+20,067** | 18,796 – 21,338 |
| Age (per year) | **+258** | 237 – 278 |
| Child (each) | +617 | 383 – 851 |
| Obese (non-smoker) | −632 | −1,691 – +428 (not significant) |
| Region southwest (vs northeast) | −1,533 | −2,340 – −726 |
| Male (vs female) | −630 | −1,206 – −53 |

**Permutation importance** (drop in test R²): `Smoker` 1.45 ≫ `BMI` 0.28 > `Age` 0.20 ≫ `Children` 0.004 > `Sex` ≈ `Region` ≈ 0.

![Smoking × obesity](reports/figures/05_smoker_obesity.png)

A Gradient Boosting model independently discovers the same **step at BMI ≈ 30 for smokers**, confirming the engineered feature captures real structure:

![BMI response](reports/figures/14_bmi_response.png)

## 7. Error analysis and fairness

| Segment (test set) | n | MAE (USD) | MAPE (%) |
|---|---|---|---|
| Non-smoker / not obese | 116 | 1,977 | 32.5 |
| Non-smoker / obese | 97 | 2,236 | 29.3 |
| Smoker / not obese | 25 | 2,587 | 10.9 |
| Smoker / obese | 30 | 2,086 | 5.1 |
| Female / Male | 140 / 128 | 1,968 / 2,328 | 27.0 / 25.5 |
| Regions (range) | 62–71 | 2,024 – 2,296 | 17.8 – 30.3 |

* Absolute errors are similar across groups; MAPE is highest for low-charge non-smokers.
* The ten largest errors are all **under-predictions** (9.7k–18.5k USD): mostly non-smokers with unusually high bills that no recorded feature explains.
* `Sex` and `Region` contribute ≈ 0 to the predictions, but accuracy is not perfectly equal across groups (≈ 360 USD MAE gap between sexes). Any real pricing use would need a legal/fairness review.

Regression diagnostics (`reports/figures/12_diagnostics.png`): residuals are **non-normal with a heavy right tail** and form a two-population mixture; no single observation is influential (max Cook's D = 0.029); VIF ≤ 3.0. Because of this, inference uses robust standard errors and the intervals below are distribution-free.

## 8. Prediction intervals

A point estimate hides uncertainty, so each prediction comes with a **90 % interval** built from out-of-fold *training* residual quantiles, computed separately for smokers and non-smokers.

* Empirical coverage on the untouched test set: **91.8 %** (nominal 90 %); 93.4 % for non-smokers, 85.5 % for smokers (only 55 test smokers → sampling noise of about ±4 points).
* Non-smoker intervals are wide and asymmetric (tight below, generous above) because of the unexplained expensive cases. This is a feature, not a bug: it reflects the real uncertainty.

![Prediction intervals](reports/figures/16_prediction_intervals.png)

## 9. Limitations

* **Simulated data.** Relationships (for example the exact BMI = 30 step) may not hold in real insured populations.
* **Small sample** (1,337 rows): confidence intervals are wide and a single split is optimistic compared with cross-validation.
* **Few features.** No medical history, income, plan type or year; the learning curve is flat, so more rows of the same kind will not help.
* **Ethics.** Smoking and BMI are health/behavioural attributes with regulatory limits for pricing in many jurisdictions. This repository is a learning project, **not** an underwriting tool.
* **Extrapolation.** Training range is age 18–64 and BMI ≈ 16–53.

More detail in [`reports/model_card.md`](reports/model_card.md).

## 10. Repository structure

```
insurance-cost-prediction/
├── README.md
├── LICENSE
├── pyproject.toml                 # package metadata, dependencies, pytest/ruff config
├── requirements.txt
├── Makefile                       # make install | train | test | lint | notebooks | app
├── .github/workflows/ci.yml       # lint + train + tests on every push
├── data/
│   └── insurance.csv
├── docs/
│   └── data_dictionary.md
├── notebooks/
│   ├── 01_EDA.ipynb               # data quality, statistics, hypothesis tests, findings -> decisions
│   └── 02_Modeling.ipynb          # CV, ablations, tuning, selection, diagnostics, error analysis, intervals
├── src/insurance_cost/
│   ├── config.py                  # paths, constants, column names
│   ├── data.py                    # load, validate, clean, split
│   ├── features.py                # InsuranceFeatures transformer + preprocessing
│   ├── models.py                  # model zoo and search spaces
│   ├── evaluate.py                # metrics, bootstrap CIs, segment analysis
│   ├── intervals.py               # residual-quantile prediction intervals
│   ├── train.py                   # reproducible training entry point
│   └── predict.py                 # Python API + command-line prediction
├── app/
│   └── streamlit_app.py           # interactive demo
├── tests/                         # 22 unit tests (data, features, model, intervals)
├── models/
│   ├── insurance_cost_model.joblib
│   ├── interval_quantiles.json
│   └── metrics.json               # every number reported above comes from here / the notebooks
└── reports/
    ├── model_card.md
    └── figures/                   # all plots used in this README and the notebooks
```

## 11. How to run

```bash
git clone https://github.com/mdogantatli0/insurance-cost-prediction.git
cd insurance-cost-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,app]"                            # or: pip install -r requirements.txt && pip install -e .

python -m insurance_cost.train        # retrain, evaluate, save model + metrics (under a minute)
pytest -q                             # run the test-suite
jupyter notebook notebooks/           # open 01_EDA.ipynb then 02_Modeling.ipynb
streamlit run app/streamlit_app.py    # interactive demo
```

> **Note on `InconsistentVersionWarning`.** The committed `models/*.joblib` was saved with one scikit-learn version. If yours differs, scikit-learn prints a harmless version warning when loading it; running `python -m insurance_cost.train` once re-creates the model with your version and removes it.

Command-line prediction:

```bash
python -m insurance_cost.predict --age 35 --sex male --bmi 33 --children 1 --smoker yes --region southeast
# Predicted charges: 40,082 USD   (90% prediction interval: 36,694 - 46,536)
```

Python API:

```python
from insurance_cost.predict import predict_with_interval
point, low, high = predict_with_interval(age=45, sex="female", bmi=27.5, children=2, smoker="no", region="northwest")
```

## 12. Reproducibility and quality

* Fixed random seeds (`random_state = 42`) for splits, CV, tuning and bootstrap.
* Single source of truth for settings in `config.py`; notebooks import the same pipeline as the training script and assert that the saved model reproduces their predictions.
* 22 automated tests cover data validation, leakage-safe feature engineering, pipeline behaviour (including unseen categories), metrics, interval coverage and the saved model; `ruff` linting; GitHub Actions workflow included.

## 13. Technologies

Python · pandas · NumPy · scikit-learn · SciPy · statsmodels · Matplotlib · Seaborn · Jupyter · Streamlit · pytest · ruff

## 14. License

Copyright © 2026 Muhammed Doğan Tatlı and Sudenaz Aytekin. Released under the [MIT License](LICENSE). The dataset belongs to its original authors; see [`docs/data_dictionary.md`](docs/data_dictionary.md) for provenance.
