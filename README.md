# AI305 – Saudi Arabia Used Cars: Price Regression and Classification

Course project for **AI305 – Introduction to Machine Learning (Fall 2026)**.

We use the *Saudi Arabia Used Cars* dataset (Kaggle: `turkibintalib/saudi-arabia-used-cars-dataset`):
8,248 car listings scraped from syarah.com, with the columns
`Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type, Gear_Type, Mileage, Region, Price, Negotiable`.

## Team members

| Name | Student ID |
|------|------------|
| _Member 1_ | _ID_ |
| _Member 2_ | _ID_ |
| _Member 3_ | _ID_ |
| _Member 4_ | _ID_ |

## Tasks

- [x] **Setup**: repo, folder structure, virtual environment, data download, shared clean/split script
- [ ] **Task 1: Data exploration**: descriptive statistics, data types, class balance, correlations, how each feature affects price, data quality issues
- [ ] **Task 2: Regression on `Price`**: Linear Regression, Decision Tree, Random Forest, SVR, MLP (each tuned with GridSearchCV); MAE, MSE/RMSE, R²
- [ ] **Task 3: Classification on `Options` and `Origin`**: Logistic Regression, Decision Tree, Random Forest, SVM, MLP (each tuned with GridSearchCV); class-imbalance handling; confusion matrix, accuracy, precision, recall, F1
- [ ] **Task 4: Deployment**: Flask app (regression and classification routes), Dockerfile, requirements.txt, run as a container

## Project structure

```
data/raw/          original CSV downloaded from Kaggle (not committed)
data/processed/    train.csv / test.csv made by src/clean_split.py (not committed)
notebooks/         Jupyter notebooks for exploration and experiments
src/               Python scripts (data loading, cleaning, training)
models/            final saved models (.joblib)
app/               Flask application (Task 4)
reports/figures/   plots used in the report
```

## Setup (Windows / PowerShell)

1. Clone the repo:
   ```powershell
   gh repo clone Zubyda44/ai305-saudi-used-cars
   cd ai305-saudi-used-cars
   ```
2. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks the script, run this once and then activate again:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
3. Install the packages:
   ```powershell
   pip install -r requirements-dev.txt
   ```
4. Kaggle access: put your own Kaggle API token in `%USERPROFILE%\.kaggle\access_token`.
   **Never copy it into the project folder or commit it.**

## Run

Every member must run these two scripts in this order so that we all work on identical data:

```powershell
python src/load_data.py     # downloads the dataset into data/raw/
python src/clean_split.py   # cleans and splits into data/processed/train.csv and test.csv
```

`clean_split.py` uses `random_state=42`, so the train/test split is the same on every computer.
The test set is only used for the final evaluation. All preprocessing (scaling, encoding, imputing)
is fitted on the training set only, to avoid data leakage.
