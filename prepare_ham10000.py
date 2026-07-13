import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# paths
DATA_ROOT = "ham10000"
IMG_DIRS = [
    os.path.join(DATA_ROOT, "HAM10000_images_part_1"),
    os.path.join(DATA_ROOT, "HAM10000_images_part_2"),
]
CSV_PATH = os.path.join(DATA_ROOT, "HAM10000_metadata.csv")
OUT_DIR = os.path.join(DATA_ROOT, "split")

# create output dirs
for split in ["train", "val"]:
    os.makedirs(os.path.join(OUT_DIR, split), exist_ok=True)

# load metadata
df = pd.read_csv(CSV_PATH)

# label mapping
LABEL_MAP = {
    "mel": "Melanoma",
    "nv": "Nevus",
    "bkl": "Benign keratosis",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis",
    "df": "Dermatofibroma",
    "vasc": "Vascular lesion"
}

df["label"] = df["dx"].map(LABEL_MAP)

# split dataset
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

def find_image(image_id):
    filename = image_id + ".jpg"
    for d in IMG_DIRS:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None

def copy_images(split_df, split_name):
    for label in split_df["label"].unique():
        os.makedirs(os.path.join(OUT_DIR, split_name, label), exist_ok=True)

    missing = 0
    for _, row in split_df.iterrows():
        src = find_image(row["image_id"])
        if src is None:
            missing += 1
            continue

        dst = os.path.join(
            OUT_DIR, split_name, row["label"], row["image_id"] + ".jpg"
        )
        shutil.copy(src, dst)

    print(f"{split_name}: missing images -> {missing}")

copy_images(train_df, "train")
copy_images(val_df, "val")

print("\n✅ HAM10000 dataset prepared successfully!")
print("📁 Output:", OUT_DIR)
