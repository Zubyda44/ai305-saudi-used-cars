# AI305 – Saudi Arabia Used Cars: Price Regression and Classification

Course project for **AI305 – Introduction to Machine Learning (Fall 2026)**.

We use the *Saudi Arabia Used Cars* dataset (Kaggle: `turkibintalib/saudi-arabia-used-cars-dataset`):
8,248 car listings scraped from syarah.com, with the columns
`Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type, Gear_Type, Mileage, Region, Price, Negotiable`.

## Team members

| Name | Student ID |
|------|------------|
| Zwabida Khairy | 4412341 |
| Zean Adnan Abuouf | 4510093 |
| Shahad Ghazi Alrawi | 252610760 |
| Reema Mostafa | 4313345 |

## Tasks

- [x] **Setup**: repo, folder structure, virtual environment, data download, shared clean/split script
- [x] **Task 1: Data exploration**: descriptive statistics, data types, class balance, correlations, how each feature affects price, data quality issues
- [x] **Task 2: Regression on `Price`**: Linear Regression, Decision Tree, Random Forest, SVR, MLP (each tuned with GridSearchCV); MAE, MSE/RMSE, R²
- [x] **Task 3: Classification on `Options` and `Origin`**: Logistic Regression, Decision Tree, Random Forest, SVM, MLP (each tuned with GridSearchCV); class-imbalance handling; confusion matrix, accuracy, precision, recall, F1
- [x] **Task 4: Deployment**: Flask app (regression and classification routes), Dockerfile, requirements.txt, run as a container

## Project structure

```
data/raw/          original CSV downloaded from Kaggle (not committed)
data/processed/    train.csv / test.csv made by src/clean_split.py (not committed)
notebooks/         Jupyter notebooks for exploration and experiments
src/               Python scripts (data loading, cleaning, training)
models/            final saved models (.joblib)
app/               Flask API (Task 4): app.py and test_requests.ps1
reports/            final report (AI305_Final_Report.docx), result tables (CSV);
                   reports/figures/ plots and screenshots used in the report
Dockerfile         Docker image for the API
requirements.txt   packages for the API only (requirements-dev.txt = training)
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

## How to run the API (Task 4)

The Flask API in `app/app.py` serves the best regression model (price) and
the best Options classifier. It runs in a Docker container with gunicorn.
Docker Desktop must be running.

| Route | Method | Input | Output |
|---|---|---|---|
| `/health` | GET | - | `{"status": "ok"}` |
| `/predict_price` | POST | JSON with the 11 features in `models/regressor_info.json` | `{"predicted_price_sar": ...}` |
| `/predict_options` | POST | JSON with the 11 features in `models/classifier_info.json` (Options model) | predicted class + probability of each class |

Input rules: every feature must be present; numbers must be numbers and
text fields non-empty strings; `Engine_Size` may be `null`; for
`/predict_options`, `Price` must be `null` when no price is given (never `0`);
`Mileage` must be at most 1,000,000 km. Invalid input returns HTTP 400 with an
`"error"` message. Unknown categories are accepted with a warning.

1. Build the image (from the project folder):
   ```powershell
   docker build -t ai305-car-api .
   ```
2. Run the container:
   ```powershell
   docker run -d --name car-api -p 5000:5000 ai305-car-api
   ```
3. Test it (health check, both predictions with the example inputs from the
   info JSONs, and three bad requests that return 400):
   ```powershell
   powershell -ExecutionPolicy Bypass -File app	est_requests.ps1
   ```
   Or a single request with curl:
   ```powershell
   curl.exe http://localhost:5000/health
   ```
4. Show the logs (every request and prediction is logged):
   ```powershell
   docker logs car-api
   ```
5. Stop and remove the container:
   ```powershell
   docker rm -f car-api
   ```

`requirements.txt` pins scikit-learn to **1.9.1**, the exact version used for
training; a different version may fail to load the `.joblib` models.

