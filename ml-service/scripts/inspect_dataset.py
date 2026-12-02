
from pathlib import Path
import sys

import pandas as pd


# Locate the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Location of the original CSV datasets.
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_dataset(file_path: Path) -> None:
    """Inspect one CSV dataset and display its basic statistics."""

    print("\n" + "=" * 75)
    print(f"FILE: {file_path.name}")
    print("=" * 75)

    try:
        # Load the CSV file into a Pandas DataFrame.
        df = pd.read_csv(file_path, low_memory=False)

        # 1. Dataset dimensions.
        rows, columns = df.shape

        print(f"\nRows: {rows:,}")
        print(f"Columns: {columns}")

        # 2. Column names and data types.
        print("\nCOLUMN INFORMATION:")

        for column_name, data_type in df.dtypes.items():
            print(f"  {column_name:<45} {data_type}")

        # 3. Missing values.
        missing_counts = df.isna().sum()
        missing_percentages = (missing_counts / len(df)) * 100

        missing_summary = pd.DataFrame({
            "Missing Count": missing_counts,
            "Missing Percentage": missing_percentages
        })

        missing_summary = missing_summary[
            missing_summary["Missing Count"] > 0
        ]

        print("\nMISSING VALUES:")

        if missing_summary.empty:
            print("  No missing values found.")
        else:
            print(missing_summary.to_string())

        # 4. Duplicate records.
        duplicate_count = df.duplicated().sum()

        print(f"\nDuplicate Rows: {duplicate_count:,}")

        print("\nInspection completed successfully.")

        # Release the DataFrame before inspecting the next file.
        del df

    except Exception as error:
        print(f"\nERROR inspecting {file_path.name}: {error}")
        raise


def main() -> None:
    """Inspect every CSV file inside the raw dataset directory."""

    print("=" * 75)
    print("SHIPSURE - DATASET INSPECTOR")
    print("=" * 75)

    if not RAW_DATA_DIR.exists():
        print(f"Dataset directory not found: {RAW_DATA_DIR}")
        sys.exit(1)

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        sys.exit(1)

    print(f"\nDataset directory: {RAW_DATA_DIR}")
    print(f"CSV files found: {len(csv_files)}")

    failed_files = []

    for file_path in csv_files:
        try:
            inspect_dataset(file_path)
        except Exception:
            failed_files.append(file_path.name)

    print("\n" + "=" * 75)
    print("INSPECTION SUMMARY")
    print("=" * 75)

    print(f"Total CSV files: {len(csv_files)}")
    print(f"Successful inspections: {len(csv_files) - len(failed_files)}")
    print(f"Failed inspections: {len(failed_files)}")

    if failed_files:
        print("\nFiles requiring attention:")

        for file_name in failed_files:
            print(f"  - {file_name}")

        sys.exit(1)

    print("\nAll CSV files inspected successfully.")


if __name__ == "__main__":
    main()
