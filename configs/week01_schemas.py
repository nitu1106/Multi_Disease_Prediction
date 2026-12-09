"""Week 01 schema definitions. This file does not train models or diagnose disease."""

DIABETES_FEATURES = {
    "Pregnancies": {"type": "integer", "description": "Number of pregnancies"},
    "Glucose": {"type": "float", "description": "Plasma glucose concentration"},
    "BloodPressure": {"type": "float", "description": "Diastolic blood pressure (mm Hg)"},
    "SkinThickness": {"type": "float", "description": "Triceps skin-fold thickness (mm)"},
    "Insulin": {"type": "float", "description": "Two-hour serum insulin"},
    "BMI": {"type": "float", "description": "Body mass index (kg/m^2)"},
    "DiabetesPedigreeFunction": {"type": "float", "description": "Diabetes pedigree function score"},
    "Age": {"type": "integer", "description": "Patient age in years"},
}
DIABETES_TARGET = {
    "column": "Outcome",
    "type": "binary",
    "labels": {0: "No diabetes", 1: "Diabetes"},
}

# Ten nucleus measurements x three statistics = 30 input features.
BREAST_MEASUREMENTS = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry",
    "fractal dimension",
]
BREAST_STATISTICS = ["mean", "se", "worst"]
BREAST_CANCER_FEATURES = {
    f"{measurement}_{statistic}".replace(" ", "_"): {
        "type": "float",
        "description": f"{measurement.title()} measurement ({statistic})",
    }
    for measurement in BREAST_MEASUREMENTS
    for statistic in BREAST_STATISTICS
}
BREAST_CANCER_TARGET = {
    "column": "diagnosis",
    "type": "binary",
    "labels": {"B": "Benign", "M": "Malignant"},
}
BREAST_CANCER_EXCLUDED_COLUMNS = ["id"]

PNEUMONIA_INPUT_SCHEMA = {
    "image_path": {"type": "image_file", "formats": ["jpg", "jpeg"]},
    "image_size": [224, 224],
    "color_mode": "RGB",
    "normalization": "Scale pixel values from 0-255 to 0-1",
}
PNEUMONIA_TARGET = {
    "column": "class_folder",
    "type": "binary",
    "labels": {"NORMAL": "Normal X-ray", "PNEUMONIA": "Pneumonia-labelled X-ray"},
}

def print_project_schemas():
    print("MULTI-DISEASE PREDICTION SYSTEM - WEEK 01")
    print("=" * 48)
    print("\n1. DIABETES")
    print("Feature count:", len(DIABETES_FEATURES))
    print("Features:", list(DIABETES_FEATURES))
    print("Target:", DIABETES_TARGET)
    print("\n2. BREAST CANCER")
    print("Feature count:", len(BREAST_CANCER_FEATURES))
    print("Features:", list(BREAST_CANCER_FEATURES))
    print("Target:", BREAST_CANCER_TARGET)
    print("Excluded columns:", BREAST_CANCER_EXCLUDED_COLUMNS)
    print("\n3. PNEUMONIA")
    print("Input schema:", PNEUMONIA_INPUT_SCHEMA)
    print("Target:", PNEUMONIA_TARGET)

if __name__ == "__main__":
    print_project_schemas()
