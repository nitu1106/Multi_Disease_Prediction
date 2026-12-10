
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder



BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models" / "preprocessors"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


def inspect_data(df, target, dataset_name):

    print("\n" + "=" * 60)
    print(dataset_name, "- DATA INSPECTION")
    print("=" * 60)

    print("\nDataset shape:")
    print(df.shape)

    print("\nFirst five rows:")
    print(df.head())

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    categorical_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns

    print("\nUnique categorical values:")

    if len(categorical_cols) == 0:
        print("No categorical columns.")

    for col in categorical_cols:
        print(col, ":", df[col].dropna().unique())

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    print("\nNumeric minimum and maximum:")
    print(df[numeric_cols].agg(["min", "max"]))

    print("\nTarget label counts:")
    print(df[target].value_counts())



def create_preprocessor(X_train):

    numeric_cols = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_cols:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return preprocessor, numeric_cols, categorical_cols



def preprocess_dataset(df, target, dataset_name):

    df = df.copy()

    df = df.dropna(subset=[target])

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    preprocessor, numeric_cols, categorical_cols = (
        create_preprocessor(X_train)
    )

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    model_path = MODEL_DIR / f"{dataset_name}_preprocessor.joblib"

    joblib.dump(preprocessor, model_path)

    print("\n" + "=" * 60)
    print(dataset_name.upper(), "- PREPROCESSING RESULTS")
    print("=" * 60)

    print("\nTarget column:", target)
    print("Numeric columns:", numeric_cols)
    print("Categorical columns:", categorical_cols)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nProcessed training shape:")
    print(X_train_processed.shape)

    print("\nProcessed testing shape:")
    print(X_test_processed.shape)

    print("\nTraining labels:")
    print(y_train.value_counts())

    print("\nTesting labels:")
    print(y_test.value_counts())

    print("\nSaved preprocessing pipeline:")
    print(model_path)

    return X_train_processed, X_test_processed, y_train, y_test

def process_diabetes():

    file_path = DATA_DIR / "diabetes" / "diabetes.csv"

    if not file_path.exists():
        print("\nDiabetes dataset not found:", file_path)
        return

    df = pd.read_csv(file_path)

    print("\nLoading Diabetes Dataset...")

    expected_columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome"
    ]

    missing_columns = [
        col for col in expected_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected diabetes columns: {missing_columns}"
        )

    inspect_data(df, "Outcome", "DIABETES")

    # In this dataset, zero in these measurements
    # commonly represents an unrecorded value.
    # Zero pregnancies is valid, so it is not changed.

    zero_as_missing = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for col in zero_as_missing:
        df[col] = df[col].replace(0, np.nan)

    print("\nZero measurement values changed to missing values.")

    preprocess_dataset(
        df,
        target="Outcome",
        dataset_name="diabetes"
    )



def process_breast_cancer():

    folder = DATA_DIR / "breast_cancer"
    csv_file = folder / "data.csv"

    print("\nLoading Breast Cancer Dataset...")

    if not csv_file.exists():
        print("\nBreast cancer dataset not found:", csv_file)
        return

  
    df = pd.read_csv(csv_file)
    
    # Remove completely empty columns
    df = df.dropna(axis=1, how="all")

    
    if "diagnosis" not in df.columns:
        raise ValueError(
            "Diagnosis column not found. Check the CSV column names."
        )

    
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    
    df["diagnosis"] = (
        df["diagnosis"].astype(str).str.strip().str.upper()
    )

    
    inspect_data(
        df,
        "diagnosis",
        "BREAST CANCER"
    )

    
    preprocess_dataset(
        df,
        target="diagnosis",
        dataset_name="breast_cancer"
    )



def main():

    print("=" * 60)
    print("WEEK 02 - CLINICAL DATA PREPROCESSING")
    print("=" * 60)

    print("\nProject directory:", BASE_DIR)

    process_diabetes()

    process_breast_cancer()

    print("\n" + "=" * 60)
    print("WEEK 02 TASK COMPLETED")
    print("=" * 60)

    print("\nCheck models/preprocessors/ for saved pipelines.")

    print("\nNote: Pneumonia images are not processed here.")
    print("This task covers structured clinical records only.")
    print("Educational use only; not for medical diagnosis.")


if __name__ == "__main__":

    warnings.filterwarnings("ignore", category=FutureWarning)

    main()
