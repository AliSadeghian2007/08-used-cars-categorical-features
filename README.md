# Used Cars: Adding Categorical Features

Predicting used car prices (in lakh) and measuring how much categorical
features (brand, fuel type, transmission, owner type, location) improve
a numeric-only polynomial regression model.

## Dataset
[Used Cars Price Prediction](https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction)
(`train-data.csv`). Download it and place it in a `data/` folder.

## Approach
1. Reuse the cleaning steps from exercise 07.
2. Extract `Brand` from `Name` and inspect categorical columns.
3. Build a numeric-only baseline (polynomial regression).
4. Build a `ColumnTransformer` pipeline: polynomial features on numeric
   columns, one-hot encoding on categorical columns.
5. Compare both models on the same train/test split.
6. Analyze residuals by brand.

## Results
_To be filled in after the experiments._

## How to run
```bash
pip install -r requirements.txt
jupyter notebook
```