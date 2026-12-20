# Member 1 - data collection and preprocessing
import os

import pandas as pd

DATA_PATH = "data/cleaned_housing.csv"


DATA_URL = "https://raw.githubusercontent.com/emanrao/AmesHousing/master/train.csv"


def member1_prepare_dataset(output_path=DATA_PATH):
    # Load the dataset
    df = pd.read_csv(DATA_URL)
    print("Dataset loaded successfully! Shape:", df.shape)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove the ID column if it exists
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    # Check whether target values are missing
    print("Missing SalePrice values:", df["SalePrice"].isnull().sum())
    print("Shape after basic cleaning:", df.shape)

    # Save the cleaned dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print("Dataset saved successfully!", output_path)
    return df


if __name__ == "__main__":
    member1_prepare_dataset()
