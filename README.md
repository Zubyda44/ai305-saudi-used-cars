# AI305 – Saudi Arabia Used Cars: Price Regression and Classification

Course project for **AI305 – Introduction to Machine Learning (Fall 2026)**, Lab LB04, instructor Zainab Abdulhadi.

We use the *Saudi Arabia Used Cars* dataset (Kaggle: `turkibintalib/saudi-arabia-used-cars-dataset`):
8,248 car listings scraped from syarah.com, with the columns
`Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type, Gear_Type, Mileage, Region, Price, Negotiable`.

**What the project does:**

1. **Explores** the data and its quality problems (Task 1).
2. **Predicts the price** of a car in SAR with five regression models (Task 2).
3. **Classifies** a car's equipment level (`Options`: Full / Semi Full / Standard) and its origin
   (`Origin`: Saudi / Gulf Arabic / Other) with five classification models each (Task 3).
4. **Deploys** the best models as a Flask API in a Docker container (Task 4).

## Team members

| Name | Student ID | Main task |
|------|------------|-----------|
| Zwabida Khairy | 4412341 | Task 4: deployment |
| Zean Adnan Abuouf | 4510093 | Task 1: data exploration |
| Shahad Ghazi Alrawi | 252610760 | Task 3: classification |
| Reema Mostafa | 4313345 | Task 2: regression |

## Results (test set)

| Task | Best model | Result | Simple baseline |
|---|---|---|---|
| Price (regression) | SVR on log(Price) | MAE **15,062 SAR**, R² **0.745** | – |
| Options (3 classes) | Random Forest | macro F1 **0.585**, accuracy 0.601 | always "Full": macro F1 0.191, accuracy 0.401 |
| Origin (3 classes) | Random Forest | macro F1 **0.597**, accuracy 0.751 | always "Saudi": macro F1 0.282, accuracy 0.734 |

All results, tables and figures are explained in the report: `reports/AI305_Final_Report.pdf`.

## What is in this repository

```
src/load_data.py           downloads the dataset from Kaggle into data/raw/
src/clean_split.py         shared cleaning + duplicate removal + 80/20 train/test split (random_state=42)
                           -> data/processed/train.csv and test.csv
notebooks/Task1_Data_Exploration.ipynb   Task 1: statistics, distributions, correlations, missing values, data quality
notebooks/02_regression.ipynb            Task 2: 5 regression models tuned with GridSearchCV, evaluation,
                                         error analysis; saves models/best_regressor.joblib
notebooks/03_classification.ipynb        Task 3: 5 classifiers for Options and for Origin, class-imbalance
                                         handling, evaluation; saves the two classifier .joblib files
models/                    final trained models (scikit-learn Pipelines, including all preprocessing):
                             best_regressor.joblib             SVR – price
                             best_classifier_options.joblib    Random Forest – Options
                             best_classifier_origin.joblib     Random Forest – Origin
                             regressor_info.json / classifier_info.json   features, categories, example inputs
app/app.py                 Flask API (Task 4): /health, /predict_price, /predict_options
app/test_requests.ps1      test script: health check, two predictions, three invalid requests
Dockerfile                 builds the API image (python:3.13-slim + gunicorn)
requirements.txt           packages for the API (used by the Dockerfile)
requirements-dev.txt       packages for the scripts and notebooks (exploration and training)
reports/                   final report (.docx + .pdf), result tables (CSV), figures and screenshots
presentation/              slides (AI305_Presentation.html + .pdf), speaker notes, slide screenshots
submission/                repository link (github_link.txt) and a zip of the source code
data/raw/, data/processed/ data folders; the CSVs are NOT committed (re-created by the two scripts)
```

## Quick start: run the API with the trained models (no training needed)

The trained models are already in `models/`, so you can test the API without downloading data or
training anything. You only need **Docker Desktop** (running) and **git**.

```powershell
git clone https://github.com/Zubyda44/ai305-saudi-used-cars.git
cd ai305-saudi-used-cars
docker build -t ai305-car-api .
docker run -d --name car-api -p 5000:5000 ai305-car-api
curl.exe http://localhost:5000/health
```

Then follow "How to run the API" below for test requests.

## Full setup: reproduce all results (Windows / PowerShell)

1. **Clone the repo** (git or the GitHub CLI):
   ```powershell
   git clone https://github.com/Zubyda44/ai305-saudi-used-cars.git
   cd ai305-saudi-used-cars
   ```
2. **Create and activate a virtual environment** (Python 3.13):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks the script, run this once and then activate again:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

   On macOS / Linux: `python3 -m venv .venv` and `source .venv/bin/activate`.
3. **Install the packages** (versions are pinned, so everyone gets identical results):
   ```powershell
   pip install -r requirements-dev.txt
   ```
4. **Kaggle access:** put your own Kaggle API token in `%USERPROFILE%\.kaggle\access_token`
   (on macOS/Linux `~/.kaggle/access_token`). **Never copy it into the project folder or commit it.**

   Without a Kaggle token: download the dataset manually from
   https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset and put
   `UsedCarsSA_Unclean_EN.csv` into `data/raw/`; then skip `load_data.py` in the next step.

### Step 1: prepare the data

Run these two scripts in this order, from the project folder:

```powershell
python src/load_data.py     # downloads the dataset into data/raw/
python src/clean_split.py   # cleans, removes duplicates, splits into data/processed/train.csv and test.csv
```

`clean_split.py` uses `random_state=42`, so the train/test split is the same on every computer.
It removes duplicate listings **before** the split, so no car is in both the training and the test set.
The test set is only used for the final evaluation. All preprocessing (scaling, encoding, imputing)
is inside scikit-learn Pipelines and is fitted on the training set only, to avoid data leakage.

### Step 2: run the notebooks

Open Jupyter and run each notebook from top to bottom (**Kernel → Restart & Run All**), in this order:

```powershell
jupyter notebook
```

1. `notebooks/Task1_Data_Exploration.ipynb`: exploration; saves figures in `reports/figures/`
2. `notebooks/02_regression.ipynb`: trains and tunes the regression models (takes several minutes);
   saves `reports/regression_results.csv` and `models/best_regressor.joblib`
3. `notebooks/03_classification.ipynb`: trains and tunes the classifiers (takes several minutes);
   saves `reports/classification_results_*.csv` and the two classifier models

Or run all three without opening Jupyter:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/Task1_Data_Exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_classification.ipynb
```

Re-running the notebooks overwrites the files in `models/` with identical models (fixed random seeds).

## How to run the API (Task 4)

The Flask API in `app/app.py` loads the saved Pipelines from `models/` and serves the best regression
model (price) and the best Options classifier. It runs in a Docker container with gunicorn.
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
   If the container already exists from an earlier run, start it with `docker start car-api` instead.
3. Test it (health check, both predictions with the example inputs from the
   info JSONs, and three bad requests that return 400):
   ```powershell
   powershell -ExecutionPolicy Bypass -File app\test_requests.ps1
   ```
   Or a single prediction from PowerShell:
   ```powershell
   $car = @{ Year = 2012; Engine_Size = 5.3; Mileage = 300000; Make = "Chevrolet"; Type = "Tahoe";
             Origin = "Saudi"; Color = "Brown"; Options = "Semi Full"; Fuel_Type = "Gas";
             Gear_Type = "Automatic"; Region = "Dammam" } | ConvertTo-Json
   Invoke-RestMethod http://localhost:5000/predict_price -Method Post -ContentType "application/json" -Body $car
   ```
   Expected answer: `predicted_price_sar` = 51315.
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

## Presentation

Open `presentation/AI305_Presentation.html` in Edge or Chrome (works offline). Keys: ← / → or click to
move, **F** = fullscreen, **A** = appendix. Slide 9 has a live demo form that calls the API, so start
the Docker container first. A PDF version is `presentation/AI305_Presentation.pdf`, and the speaker
notes are in `presentation/speaker_notes.md`.
