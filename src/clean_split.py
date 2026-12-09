"""
clean_split.py
--------------
The SHARED cleaning + splitting script for the whole team.
Every member runs this so that we all use exactly the same train and test data.

What it does:
  1. Load the raw CSV from data/raw/
  2. Light, "safe" cleaning only (whitespace, data types, useless columns)
  3. Drop duplicate listings: exact duplicates, and rows that are identical
     in every column except the ad Link (the same car posted twice)
  4. Split into train (80%) and test (20%) with a fixed random_state
  5. Save data/processed/train.csv and data/processed/test.csv
  6. Print a short summary

What it deliberately does NOT do (decided later, after exploration):
  - remove Price == 0 rows (they matter differently for regression vs classification)
  - remove outliers
  - fill missing values, scale or encode features. These steps LEARN something
    from the data (a mean, a scale, a list of categories), so they must be fitted
    on the training set only, after the split, to avoid data leakage.

Run from the project root (after src/load_data.py):
    python src/clean_split.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# We use the "Unclean" file, which is the original scraped data (8,248 listings).
# The dataset also includes a "Clean" file, but that one was cleaned by the
# dataset author (rows removed, missing values dropped). We want to make and
# justify our own cleaning decisions, so we start from the original data.
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "UsedCarsSA_Unclean_EN.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TEST_SIZE = 0.2      # 20% of rows go to the test set
RANDOM_STATE = 42    # fixed seed -> identical split on every computer


def main():
    # ------------------------------------------------------------------
    # 1. Load the raw data
    # ------------------------------------------------------------------
    df = pd.read_csv(RAW_FILE)
    print("Raw data shape:", df.shape)

    # ------------------------------------------------------------------
    # 2. Light cleaning
    # ------------------------------------------------------------------
    # 2a. Strip leading/trailing spaces from all text columns.
    #     WHY: "Riyadh" and "Riyadh " would otherwise be treated as two
    #     different categories by the models.
    text_columns = df.select_dtypes(include=["object", "string"]).columns
    for col in text_columns:
        df[col] = df[col].str.strip()

    # 2b. Drop exact duplicate rows (identical in every column, including the
    #     listing Link).
    #     WHY: the same ad scraped twice is not new information. If one copy
    #     lands in train and the other in test, the test score becomes too
    #     optimistic (the model has already "seen" that test row).
    rows_before = len(df)
    df = df.drop_duplicates()
    print("Exact duplicate rows dropped:", rows_before - len(df))

    # 2c. Drop rows that are duplicates on all columns EXCEPT Link, keeping
    #     the first occurrence.
    #     WHY: these listings describe exactly the same car (same make, model,
    #     year, mileage, color, region, price, ...) and only have a different
    #     ad URL, so they are almost certainly the same car posted twice.
    #     If we kept both, the random split could put one copy in train and
    #     the other in test. The model would then be tested on a car it has
    #     already seen, which makes the test score too optimistic (leakage).
    #     Removing them BEFORE the split guarantees no test row is a copy of
    #     a training row.
    columns_except_link = [col for col in df.columns if col != "Link"]
    rows_before = len(df)
    df = df.drop_duplicates(subset=columns_except_link, keep="first")
    print("Duplicate rows (same in every column except Link) dropped:",
          rows_before - len(df))

    # 2d. Drop columns that are not useful features.
    #     WHY: 'Link' is just the ad's URL, a unique ID with no predictive meaning.
    #     'Condition' has the same value ("Used") in every row, so it cannot
    #     help any model.
    print("Values in 'Condition':", df["Condition"].unique().tolist())
    df = df.drop(columns=["Link", "Condition"])

    # 2e. Fix the type of 'Price'.
    #     WHY: in the raw file, Price is text because sellers who did not give
    #     a price have the word "Negotiable" instead of a number. We convert it
    #     to a number and use 0 for those rows ("no price given"). This is the
    #     same meaning as the 'Negotiable' column. We keep these rows for now;
    #     how to handle Price == 0 is decided per task later.
    df["Price"] = df["Price"].replace("Negotiable", "0")
    df["Price"] = pd.to_numeric(df["Price"])   # fails loudly if other text exists

    # 2f. Check the remaining types. Year and Mileage should be integers,
    #     Engine_Size a float (it has missing values) and Negotiable a boolean.
    print("\nColumn data types after cleaning:")
    print(df.dtypes.to_string())

    # Sanity check: after step 2c no two rows may be identical.
    print("\nIdentical rows remaining:", df.duplicated().sum())

    # ------------------------------------------------------------------
    # 3. Train/test split, BEFORE any preprocessing is fitted
    # ------------------------------------------------------------------
    # WHY: the test set must act like brand-new data. If we computed things
    # like means or scales on the full data first, information from the test
    # set would "leak" into training and the scores would be too optimistic.
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # ------------------------------------------------------------------
    # 4. Save the two files
    # ------------------------------------------------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print("\n===== SUMMARY =====")
    print("Rows after cleaning:", len(df))
    print("Train rows:", len(train_df), "| Test rows:", len(test_df))
    print("\nMissing values per column (whole cleaned data):")
    print(df.isna().sum().to_string())
    print("\nRows with Price == 0:", (df["Price"] == 0).sum())
    print("  of which Negotiable == True:",
          ((df["Price"] == 0) & (df["Negotiable"])).sum())
    print("  in train:", (train_df["Price"] == 0).sum(),
          "| in test:", (test_df["Price"] == 0).sum())

    # Leakage check: test rows that are identical (in every column) to a
    # training row. Because of step 2c this must be 0.
    overlap = test_df.merge(train_df.drop_duplicates(), how="inner")
    print("\nTest rows identical to a training row:", len(overlap))
    print("\nSaved: data/processed/train.csv and data/processed/test.csv")


if __name__ == "__main__":
    main()
