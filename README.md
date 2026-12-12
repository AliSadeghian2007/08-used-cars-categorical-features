# Used Cars: Adding Categorical Features

Predicting used car prices (in lakh) and measuring how much categorical
features (brand, fuel type, transmission, owner type, location) improve
a numeric-only polynomial regression model.

## Dataset
[Used Cars Price Prediction](https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction)
(`train-data.csv`, 6019 cars). Download it and place it in a `data/`
folder. The data is not included in this repository.

## Approach
1. Clean the data: strip units from `Mileage`, `Engine` and `Power`, and
   turn invalid zeros into missing values.
2. Extract `Brand` from `Name` and fix inconsistent spellings.
3. Split once (80% train, 20% test, `random_state=42`) and reuse the same
   split for both models.
4. Fill missing values (median or mean, fitted on the train set only) and
   remove train rows with 320,000 km or more.
5. Model A (baseline): `StandardScaler` + `PolynomialFeatures(degree=4)` +
   `LinearRegression` on 6 numeric features.
6. Model B: the same numeric branch plus one-hot encoded categorical
   features. Categories with fewer than 20 train rows are merged into one
   "infrequent" group, and unseen categories go to the same group.
7. Compare both models and analyze residuals by brand.

## Results
| Metric | Model A (numeric) | Model B (+ categorical) |
|--------|-------------------|--------------------------|
| R² train | 0.887 | 0.927 |
| R² test | 0.704 | 0.750 |
| MAE (lakh) | 2.53 | 2.15 |
| RMSE (lakh) | 6.03 | 5.55 |

## Key findings
- Adding categorical features improves the test R² by about 0.045 and
  lowers the MAE by about 0.38 lakh.
- The gap between train and test R² is about 0.18 for both models, so
  overfitting is not reduced.
- Errors are small for mass-market brands but large and inconsistent for
  Mercedes-Benz, BMW and Audi. A few very large errors in these brands
  explain why RMSE is much larger than MAE.

![Residuals by brand](images/residuals_by_brand.png)

## Limitations
- Results come from a single train/test split, without cross-validation,
  so the difference between the models is not certain.
- The polynomial degree (4) was taken from an earlier exercise and not
  tuned here.
- `min_frequency=20` was chosen from the category counts. The merged brand
  group mixes cheap and expensive brands, so its coefficient is only an
  average.
- Only the brand is used, not the car model, so cars of the same brand
  with very different prices look similar to the model.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook
```
Open `notebook.ipynb` and run all cells.

## Project structure
```
.
├── README.md
├── requirements.txt
├── notebook.ipynb
├── images/
│   └── residuals_by_brand.png
└── data/            (not tracked, see Dataset)
```