
from pathlib import Path
import pandas as pd
import numpy as np
import random
import re #to extract patient ID from image filename

from PIL import Image, ImageEnhance, ImageOps # for image processing

from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
IMAGE_DIR = DATA_DIR / "pneumonia"

OUTPUT_DIR = BASE_DIR / "processed_images"

IMAGE_SIZE = (224, 224)
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def get_patient_id(image_path):

    filename = image_path.stem.lower()

    # Example: person1_bacteria_1.jpeg
    match = re.search(r"person[_-]?\d+", filename)

    if match:
        return match.group(0)

    # If patient ID is not present, use filename
    return filename


def create_image_manifest():

    records = []

    print("\nScanning Pneumonia dataset...")

    for original_split in ["train", "test", "val"]:

        split_folder = IMAGE_DIR / original_split

        if not split_folder.exists():
            print("Folder not found:", split_folder)
            continue

        for label in ["NORMAL", "PNEUMONIA"]:

            class_folder = split_folder / label

            if not class_folder.exists():
                continue

            for image_path in class_folder.rglob("*"):

                if image_path.suffix.lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                records.append({
                    "image_path": str(image_path),
                    "label": label,
                    "patient_id": get_patient_id(image_path)
                })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError(
            "No images found. Check your chest_xray folder structure."
        )

    print("\nTotal images found:", len(df))
    print("\nClass distribution:")
    print(df["label"].value_counts())

    print("\nUnique patient groups:", df["patient_id"].nunique())

    return df


def split_by_patient(df):

    print("\nCreating patient-level splits...")

    # First: keep 15% of patient groups for testing
    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

    train_val_index, test_index = next(
        splitter1.split(
            df,
            groups=df["patient_id"]
        )
    )

    train_val_df = df.iloc[train_val_index].copy()
    test_df = df.iloc[test_index].copy()

    # Second: keep 15% of the complete dataset for validation
    # 0.17647 of the remaining 85% is approximately 15% overall
    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.17647,
        random_state=RANDOM_STATE
    )

    train_index, val_index = next(
        splitter2.split(
            train_val_df,
            groups=train_val_df["patient_id"]
        )
    )

    train_df = train_val_df.iloc[train_index].copy()
    val_df = train_val_df.iloc[val_index].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    print("\nSplit distribution:")
    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Testing images:", len(test_df))

    # Verify that patient groups do not overlap
    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    print("\nPatient-level split verification passed.")

    return train_df, val_df, test_df

def resize_image(image_path, output_path):

    with Image.open(image_path) as image:

        # X-ray images are processed in grayscale
        image = image.convert("L")

        # Resize and add padding to preserve aspect ratio
        image = ImageOps.pad(
            image,
            IMAGE_SIZE,
            method=Image.Resampling.LANCZOS,
            color=0
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        image.save(output_path, format="JPEG")


# --------------------------------------------------
# 6. CONSERVATIVE IMAGE AUGMENTATION
# --------------------------------------------------

def augment_image(image_path, output_folder, image_name):

    with Image.open(image_path) as image:

        image = image.convert("L")

        # Mild rotation
        rotated = image.rotate(
            random.uniform(-5, 5),
            resample=Image.Resampling.BICUBIC,
            fillcolor=0
        )

        # Slight brightness adjustment
        brighter = ImageEnhance.Brightness(
            rotated
        ).enhance(random.uniform(0.95, 1.05))

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = output_folder / image_name

        brighter.save(output_path, format="JPEG")

    return output_path



def process_images(train_df, val_df, test_df):

    all_splits = [
        ("train", train_df),
        ("val", val_df),
        ("test", test_df)
    ]

    processed_records = []
    augmented_records = []

    image_number = 0

    for split_name, split_df in all_splits:

        print(f"\nProcessing {split_name} images...")

        for _, row in split_df.iterrows():

            image_number += 1

            original_path = Path(row["image_path"])
            label = row["label"]
            patient_id = row["patient_id"]

            # Save resized original image
            image_name = f"image_{image_number}.jpg"

            output_path = (
                OUTPUT_DIR /
                split_name /
                label /
                image_name
            )

            resize_image(
                original_path,
                output_path
            )

            processed_records.append({
                "image_path": str(output_path),
                "original_path": str(original_path),
                "patient_id": patient_id,
                "label": label,
                "split": split_name,
                "augmentation": "original"
            })

            # Augmentation is applied ONLY to training images
            if split_name == "train":

                augmented_folder = (
                    OUTPUT_DIR /
                    "augmented" /
                    "train" /
                    label
                )

                for aug_number in range(2):

                    aug_name = (
                        f"image_{image_number}_aug_{aug_number + 1}.jpg"
                    )

                    aug_path = augment_image(
                        output_path,
                        augmented_folder,
                        aug_name
                    )

                    augmented_records.append({
                        "image_path": str(aug_path),
                        "original_path": str(original_path),
                        "patient_id": patient_id,
                        "label": label,
                        "split": "train",
                        "augmentation": "rotation_brightness"
                    })

    # Save original processed image manifest
    manifest_df = pd.DataFrame(processed_records)

    manifest_path = OUTPUT_DIR / "image_manifest.csv"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_df.to_csv(
        manifest_path,
        index=False
    )

    # Save augmented image manifest separately
    augmented_df = pd.DataFrame(augmented_records)

    augmented_manifest_path = (
        OUTPUT_DIR / "augmented_manifest.csv"
    )

    augmented_df.to_csv(
        augmented_manifest_path,
        index=False
    )

    print("\nImage processing completed.")

    print("Processed images:", len(manifest_df))
    print("Augmented images:", len(augmented_df))

    print("\nManifest saved:", manifest_path)
    print("Augmented manifest saved:", augmented_manifest_path)



def main():

    print("====================================")
    print("WEEK 03 - MEDICAL IMAGE PREPARATION")
    print("====================================")

    # Create image manifest
    df = create_image_manifest()

    # Split images by patient
    train_df, val_df, test_df = split_by_patient(df)

    split_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

# Create output folder if it does not exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_df.to_csv(
    OUTPUT_DIR / "patient_split_manifest.csv",
    index=False
)

    # Resize images and augment training images
    process_images(
        train_df,
        val_df,
        test_df
    )

    print("\n====================================")
    print("WEEK 03 TASK COMPLETED")
    print("====================================")


if __name__ == "__main__":
    main()
