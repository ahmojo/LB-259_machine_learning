# LB-259 Machine Learning

School project for module LB-259: predict California median house values as a regression problem.

The work lives in three Jupyter notebooks. Data analysis, model training, and evaluation use Python, pandas, and scikit-learn. The trained model is `LinearRegression`.

## Goal

Predict `median_house_value` for California census districts from location, housing stock, population, income, and ocean proximity.

This is a regression task: the target is a continuous dollar value.

## Dataset

**California Housing Prices** — 1990 California census figures, published as public domain (CC0).

- Source: [Kaggle — California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices)
- File in this repo: `housing.csv` (semicolon-separated)
- Rows: 20,433 districts
- Target: `median_house_value`

| Column | Meaning |
| --- | --- |
| `longitude`, `latitude` | District coordinates |
| `housing_median_age` | Median house age in the district |
| `total_rooms`, `total_bedrooms` | Room and bedroom counts |
| `population`, `households` | People and households in the district |
| `median_income` | Median income (tens of thousands of USD) |
| `median_house_value` | Median house value in USD |
| `ocean_proximity` | Location category (`<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`) |

The copy in this repository has no missing values. `median_house_value` is capped at `500001`; 958 rows sit on that cap.

A second copy of the same file is stored in `Teilaufgaben/` so the notebooks can load `housing.csv` from their working directory.

### Privacy

The dataset stores aggregated district-level values: coordinates, population, households, and medians. Direct personal identifiers such as names, addresses, phone numbers, or email addresses are absent. The analysis keeps that district-level grouping.

## Approach

The notebooks follow the LB-259 assignment steps.

### Data analysis (`Teilaufgaben/data_description.ipynb`)

- Chose `median_house_value` as the prediction target.
- Computed per-column statistics with the Python standard library (`csv`, `math`): mean, median, variance, standard deviation, 75th percentile, and mode.
- Plotted a histogram of `housing_median_age`. Most districts fall between about 10 and 40 years; a spike at 52 marks the survey cap.
- Scaled `median_income` with min-max scaling as a preprocessing example. The later model uses the original numeric columns.

Selected saved statistics from that notebook:

| Field | Statistic | Value |
| --- | --- | --- |
| `housing_median_age` | Mean | 28.63 |
| `total_rooms` | Median | 2127.0 |
| `total_bedrooms` | Median | 435.0 |
| `population` | Median | 1166.0 |
| `households` | 75th percentile | 604.0 |
| `median_income` | Standard deviation | 1.90 |
| `median_house_value` | Mean / median | 206864.41 / 179700.0 |
| `ocean_proximity` | Mode | `<1H OCEAN` |
| `longitude` | Mean | -119.57 |
| `latitude` | Mean | 35.63 |

### Feature work (`Teilaufgaben/model.ipynb`)

- Loaded the CSV with pandas (`sep=";"`).
- Dropped rows with missing values (`dropna()`). On the current file this keeps all 20,433 rows.
- One-hot encoded `ocean_proximity` with `pandas.get_dummies`.
- Used every remaining column except the target as model input.

### Models tried

The assignment asked for at least one suitable scikit-learn algorithm. This project trains **one** model:

- `sklearn.linear_model.LinearRegression`

Linear regression was chosen because the target is numeric and several inputs, especially `median_income`, have a readable relationship with house value. The evaluation notebook mentions Random Forest as a possible follow-up for the non-linear parts of the data. Saved metrics exist only for `LinearRegression`.

Train/test split: 80% / 20% with `random_state=42`.

- Total rows after cleaning: 20,433
- Training rows: 16,346
- Test rows: 4,087

## Results

Metrics below are the values saved in the notebook outputs. Re-run the notebooks to reproduce them.

### Correlations with `median_house_value`

From `Teilaufgaben/evaluation.ipynb`, strongest absolute correlations first:

| Feature | Correlation |
| --- | --- |
| `median_income` | 0.6884 |
| `ocean_proximity_INLAND` | -0.4848 |
| `ocean_proximity_<1H OCEAN` | 0.2576 |
| `ocean_proximity_NEAR BAY` | 0.1605 |
| `latitude` | -0.1446 |
| `ocean_proximity_NEAR OCEAN` | 0.1404 |
| `total_rooms` | 0.1333 |
| `housing_median_age` | 0.1064 |
| `households` | 0.0649 |
| `total_bedrooms` | 0.0497 |
| `longitude` | -0.0454 |
| `population` | -0.0253 |
| `ocean_proximity_ISLAND` | 0.0235 |

Income is the strongest single signal. Inland districts tend to have lower values.

### Regression metrics

Computed on the test set in `evaluation.ipynb`:

| Metric | Value |
| --- | --- |
| R² | 0.6488 |
| MAE | 50413.43 USD |

R² around 0.65 means the linear model explains about two thirds of the variance in the test targets. MAE around 50,000 USD is the average absolute miss on prices that range from 14,999 to 500,001.

The first ten test predictions in `model.ipynb` stay in a realistic range. Errors are larger for very cheap or very expensive districts, including capped values at 500,001.

### Confusion matrix

Regression output was split into “expensive” and “cheap” at the dataset median house value (`179700`). Positive class: expensive.

|  | Predicted expensive | Predicted cheap |
| --- | --- | --- |
| Actually expensive | 1859 | 164 |
| Actually cheap | 612 | 1452 |

| Metric | Value |
| --- | --- |
| Recall / sensitivity | 0.9189 |
| Precision | 0.7523 |
| Specificity | 0.7035 |

The model finds most expensive districts and is more conservative on the cheap class.

## Project structure

```text
LB-259_machine_learning/
├── README.md
├── requirements.txt
├── housing.csv                      # California housing data (semicolon-separated)
├── LB-259-2021.pdf                  # Assignment brief
└── Teilaufgaben/
    ├── housing.csv                  # Same dataset, loaded by the notebooks
    ├── data_description.ipynb       # Statistics, histogram, min-max scaling
    ├── model.ipynb                  # Split, LinearRegression, sample predictions
    └── evaluation.ipynb             # Correlations, R², MAE, confusion matrix
```

Notebook markdown is in German, matching the original school submission. This README is the English project overview.

## How to run

Use a current Python 3 install. The notebooks were written for Python 3.

```bash
git clone https://github.com/ahmojo/LB-259_machine_learning.git
cd LB-259_machine_learning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The notebooks open `housing.csv` with a relative path, so start Jupyter from `Teilaufgaben/`:

```bash
cd Teilaufgaben
jupyter notebook
```

Run the notebooks in this order:

1. `data_description.ipynb`
2. `model.ipynb`
3. `evaluation.ipynb`

To reproduce the saved metrics without the browser UI:

```bash
cd Teilaufgaben
jupyter nbconvert --to notebook --execute --inplace data_description.ipynb
jupyter nbconvert --to notebook --execute --inplace model.ipynb
jupyter nbconvert --to notebook --execute --inplace evaluation.ipynb
```

`evaluation.ipynb` prints the correlation table, R², MAE, confusion matrix, recall, precision, and specificity.
