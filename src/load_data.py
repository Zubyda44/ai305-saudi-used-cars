"""
load_data.py
------------
Downloads the Saudi Arabia Used Cars dataset from Kaggle and copies the CSV
into data/raw/ so every team member has the same raw file in the same place.

Authentication: kagglehub automatically reads the Kaggle API token from
%USERPROFILE%\\.kaggle\\ (outside the project). We never read or print it here.

Run from the project root:
    python src/load_data.py
"""

import shutil
from pathlib import Path

import kagglehub
import pandas as pd

# The Kaggle dataset id ("owner/dataset-name")
DATASET_ID = "turkibintalib/saudi-arabia-used-cars-dataset"

# Build paths relative to this file, so the script works no matter
# which folder it is run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def main():
    # 1. Download the dataset. kagglehub stores it in its own cache folder
    #    and returns the path to that folder. If it was downloaded before,
    #    it just returns the cached copy.
    download_path = Path(kagglehub.dataset_download(DATASET_ID))
    print("Downloaded to cache:", download_path)

    # 2. Find the CSV file(s) inside the downloaded folder.
    csv_files = list(download_path.rglob("*.csv"))
    if len(csv_files) == 0:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")

    # 3. Copy each CSV into data/raw/ so we always read from the same place.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for csv_file in csv_files:
        destination = RAW_DIR / csv_file.name
        shutil.copy(csv_file, destination)
        print("Copied to:", destination.relative_to(PROJECT_ROOT))

        # 4. Quick check that the file loads correctly.
        df = pd.read_csv(destination)
        print("Shape (rows, columns):", df.shape)
        print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
