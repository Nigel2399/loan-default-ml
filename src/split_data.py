"""
Split the clean data into train and test sets.
The test set is locked away until final evaluation - the model never learns from it.

Input:  data/processed/loans_clean.csv
Output: data/processed/train.csv, data/processed/test.csv
Run from the project root:  python -m src.split_data
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config, path


def main():
    cfg = load_config()
    target = cfg["target"]

    df = pd.read_csv(path(cfg["paths"]["clean_data"]), parse_dates=["application_date"])

    train_df, test_df = train_test_split(
        df,
        test_size=cfg["split"]["test_size"],
        random_state=cfg["split"]["random_state"],
        stratify=df[target],          # keep the same default rate in both sets
    )

    train_df.to_csv(path(cfg["paths"]["train_data"]), index=False)
    test_df.to_csv(path(cfg["paths"]["test_data"]), index=False)

    print(f"Train: {train_df.shape}  default rate {train_df[target].mean():.2%}")
    print(f"Test:  {test_df.shape}  default rate {test_df[target].mean():.2%}")


if __name__ == "__main__":
    main()