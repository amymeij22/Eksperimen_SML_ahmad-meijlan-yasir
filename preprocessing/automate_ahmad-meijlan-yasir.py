from pathlib import Path
import argparse
import pandas as pd
from sklearn.preprocessing import StandardScaler

CAPPING_COLS = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
]

CATEGORICAL_COLS = ["Month", "VisitorType"]

NUMERIC_SCALE_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]


def load_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates().reset_index(drop=True)

    # Cap upper outliers at 99th percentile so zero-inflated columns retain positive signal.
    for col in CAPPING_COLS:
        upper_bound = cleaned[col].quantile(0.99)
        cleaned[col] = cleaned[col].clip(lower=0, upper=upper_bound)

    cleaned["Weekend"] = cleaned["Weekend"].astype(int)
    cleaned["Revenue"] = cleaned["Revenue"].astype(int)

    cleaned = pd.get_dummies(
        cleaned,
        columns=CATEGORICAL_COLS,
        drop_first=True,
        dtype=int,
    )

    scaler = StandardScaler()
    cleaned[NUMERIC_SCALE_COLS] = scaler.fit_transform(cleaned[NUMERIC_SCALE_COLS])
    return cleaned


def run_pipeline(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    raw_df = load_data(input_path)
    processed_df = preprocess_data(raw_df)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(output_file, index=False)
    return processed_df


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    default_input = base_dir.parent / "online_shoppers_raw" / "online_shoppers_intention.csv"
    default_output = base_dir / "online_shoppers_preprocessing" / "online_shoppers_clean.csv"

    parser = argparse.ArgumentParser(description="Preprocess online shoppers dataset.")
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()

    result = run_pipeline(args.input, args.output)
    print(f"Preprocessed dataset saved to {args.output} with shape {result.shape}")


if __name__ == "__main__":
    main()
