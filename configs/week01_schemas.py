
"""Week 01: Dataset schemas and definitions for the Multi-Disease Prediction System."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

DIABETES_DATASET = DATA_DIR / "diabetes" / "diabetes.csv"
BREAST_CANCER_DATASET = DATA_DIR / "breast_cancer" / "data.csv"
PNEUMONIA_DATASET = DATA_DIR / "pneumonia"



DIABETES_FEATURES = {
    "Pregnancies": {
        "type": "integer",
        "description": "Number of pregnancies"
    },
    "Glucose": {
        "type": "float",
        "description": "Plasma glucose concentration"
    },
    "BloodPressure": {
        "type": "float",
        "description": "Diastolic blood pressure (mm Hg)"
    },
    "SkinThickness": {
        "type": "float",
        "description": "Triceps skin-fold thickness (mm)"
    },
    "Insulin": {
        "type": "float",
        "description": "Two-hour serum insulin"
    },
    "BMI": {
        "type": "float",
        "description": "Body mass index (kg/m^2)"
    },
    "DiabetesPedigreeFunction": {
        "type": "float",
        "description": "Diabetes pedigree function score"
    },
    "Age": {
        "type": "integer",
        "description": "Patient age in years"
    },
}

DIABETES_TARGET = {
    "column": "Outcome",
    "type": "binary",
    "labels": {
        0: "No diabetes",
        1: "Diabetes"
    },
}

DIABETES_ELIGIBILITY = {
    "age": "Original dataset includes women aged 21 years or older",
    "target_values": [0, 1],
    "valid_records": "Records with valid clinical feature values"
}


# Ten nucleus measurements multiplied by three statistics = 30 features.

BREAST_MEASUREMENTS = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave points",
    "symmetry",
    "fractal dimension",
]

BREAST_STATISTICS = [
    "mean",
    "se",
    "worst"
]

BREAST_CANCER_FEATURES = {
    f"{measurement}_{statistic}".replace(" ", "_"): {
        "type": "float",
        "description": f"{measurement.title()} measurement ({statistic})"
    }
    for measurement in BREAST_MEASUREMENTS
    for statistic in BREAST_STATISTICS
}

BREAST_CANCER_TARGET = {
    "column": "diagnosis",
    "type": "binary",
    "labels": {
        "B": "Benign",
        "M": "Malignant"
    },
}

BREAST_CANCER_EXCLUDED_COLUMNS = ["id"]

BREAST_CANCER_ELIGIBILITY = {
    "target_values": ["B", "M"],
    "valid_records": "Records with valid diagnostic measurements",
    "excluded_columns": ["id"]
}



PNEUMONIA_INPUT_SCHEMA = {
    "image_path": {
        "type": "image_file",
        "formats": ["jpg", "jpeg", "png"]
    },
    "image_size": [224, 224],
    "color_mode": "Grayscale",
    "normalization": "Pixel values will be scaled from 0-255 to 0-1 during model input preparation"
}

PNEUMONIA_TARGET = {
    "column": "class_folder",
    "type": "binary",
    "labels": {
        "NORMAL": "Normal X-ray",
        "PNEUMONIA": "Pneumonia-labelled X-ray"
    },
}

PNEUMONIA_ELIGIBILITY = {
    "image_types": ["jpg", "jpeg", "png"],
    "allowed_classes": ["NORMAL", "PNEUMONIA"],
    "valid_records": "Readable chest X-ray images",
    "population": "Dataset is primarily pediatric"
}



DATASET_INDEPENDENCE = """
Diabetes, Breast Cancer and Pneumonia use three
independent datasets.

These datasets contain different records and images.
They are not assumed to belong to the same patients.

Each disease has its own input features, target
labels and eligibility rules.
"""



def print_project_schemas():

    print("MULTI-DISEASE PREDICTION SYSTEM - WEEK 01")
    print("=" * 50)

    print("\n1. DIABETES DATASET")
    print("-" * 30)
    print("Dataset path:", DIABETES_DATASET)
    print("Feature count:", len(DIABETES_FEATURES))
    print("Features:", list(DIABETES_FEATURES))
    print("Target:", DIABETES_TARGET)
    print("Eligibility:", DIABETES_ELIGIBILITY)

    print("\n2. BREAST CANCER DATASET")
    print("-" * 30)
    print("Dataset path:", BREAST_CANCER_DATASET)
    print("Feature count:", len(BREAST_CANCER_FEATURES))
    print("Features:", list(BREAST_CANCER_FEATURES))
    print("Target:", BREAST_CANCER_TARGET)
    print("Excluded columns:", BREAST_CANCER_EXCLUDED_COLUMNS)
    print("Eligibility:", BREAST_CANCER_ELIGIBILITY)

    print("\n3. PNEUMONIA DATASET")
    print("-" * 30)
    print("Dataset path:", PNEUMONIA_DATASET)
    print("Input schema:", PNEUMONIA_INPUT_SCHEMA)
    print("Target:", PNEUMONIA_TARGET)
    print("Eligibility:", PNEUMONIA_ELIGIBILITY)

    print("\n4. DATASET INDEPENDENCE")
    print("-" * 30)
    print(DATASET_INDEPENDENCE)

if __name__ == "__main__":
    print_project_schemas()
