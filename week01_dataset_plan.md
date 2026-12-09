# Multi-Disease Prediction System - Week 01

## Objective
Select feasible disease modules and independent labelled datasets. Define a separate input schema, feature dictionary and target label for every module. This week is planning only; model training comes later.

## 1. Selected modules

| Module | Disease | Dataset | Input type | Task |
|---|---|---|---|---|
| 1 | Diabetes | Pima Indians Diabetes Database | CSV patient records | Binary classification |
| 2 | Breast cancer | Wisconsin Diagnostic Breast Cancer | CSV diagnostic measurements | Binary classification |
| 3 | Pneumonia | Chest X-Ray Images (Pneumonia) | JPEG chest X-ray images | Binary image classification |

### Dataset links
- Diabetes: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- Breast cancer: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Pneumonia dataset information: https://complexity.cecs.ucf.edu/chest-x-ray-images-pneumonia/
- Pneumonia download: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

## 2. Diabetes module

**Dataset:** Pima Indians Diabetes Database  
**Size:** 768 records, 8 input features and 1 target.

| Input feature | Meaning |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin-fold thickness (mm) |
| Insulin | Two-hour serum insulin |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Diabetes pedigree function score |
| Age | Patient age in years |

**Target:** `Outcome`
- 0 = No diabetes recorded
- 1 = Diabetes recorded

**Limitation:** The original dataset contains women aged 21 or older from the Pima population. It is not representative of every population.

## 3. Breast cancer module

**Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC)  
**Size:** 569 samples, 30 numerical features and one target.

The 30 features are created from ten cell-nucleus measurements, each summarized by three statistics:

| Measurement | Statistics |
|---|---|
| radius | mean, se, worst |
| texture | mean, se, worst |
| perimeter | mean, se, worst |
| area | mean, se, worst |
| smoothness | mean, se, worst |
| compactness | mean, se, worst |
| concavity | mean, se, worst |
| concave points | mean, se, worst |
| symmetry | mean, se, worst |
| fractal dimension | mean, se, worst |

**Target:** `diagnosis`
- B = Benign
- M = Malignant

**Excluded field:** `id` is an identifier, not a model input.

**Important distinction:** These are numerical measurements extracted from digitized fine-needle aspirate images. The dataset does not provide a raw image for every sample.

## 4. Pneumonia module

**Dataset:** Chest X-Ray Images (Pneumonia)  
**Size:** Approximately 5,863 JPEG images.

### Input schema
- `image_path`: path to the chest X-ray image
- File format: JPG/JPEG
- Resize: 224 × 224 pixels
- Color mode: RGB
- Normalization: scale pixel values from 0–255 to 0–1

**Target:** the class folder containing the image
- `NORMAL` = Normal X-ray
- `PNEUMONIA` = Pneumonia-labelled X-ray

The dataset provides train, validation and test folders. Keep these predefined splits separate.

**Limitation:** These images are from pediatric patients aged approximately 1–5 years. A model trained on them must not be assumed to work for adults or all populations.

## 5. Separate feature dictionaries

The Python file defines:
- `DIABETES_FEATURES` and `DIABETES_TARGET`
- `BREAST_CANCER_FEATURES` and `BREAST_CANCER_TARGET`
- `PNEUMONIA_INPUT_SCHEMA` and `PNEUMONIA_TARGET`

Keep these independent. Do not merge all three datasets into one CSV or use one shared target column because their inputs and labels are different.

## 6. Suggested folder structure

```text
Multi_Disease_Prediction_System/
|
|-- datasets/
|   |-- diabetes/
|   |   |-- diabetes.csv
|   |-- breast_cancer/
|   |   |-- data.csv
|   |-- pneumonia/
|       |-- train/
|       |-- val/
|       |-- test/
|
|-- configs/
|   |-- week01_schemas.py
|-- notebooks/
|-- models/
|-- README.md
|-- requirements.txt
```

Large image datasets should not be uploaded directly to GitHub. Put download instructions and dataset citations in the README.

## 7. Week 01 verification checklist

- [x] Selected three feasible disease modules.
- [x] Selected an independent dataset for each module.
- [x] Defined each module's input format.
- [x] Created separate feature dictionaries.
- [x] Defined target columns and class meanings.
- [x] Identified excluded identifier columns.
- [x] Recorded important dataset limitations.
- [ ] Download datasets and verify actual filenames and columns.
- [ ] Record dataset versions, licenses and citations in the final README.

## 8. Safety and scope

This is an educational machine-learning project, not a clinical diagnostic product. Predictions must not be used to diagnose, treat or rule out disease. Real clinical use requires representative external validation, privacy safeguards, regulatory review and qualified medical oversight.
