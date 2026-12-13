import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm


# =====================================
# DATASET PATHS
# =====================================

DATASET = Path("dataset/reduced")
OUTPUT = Path("dataset/features.csv")

CLASSES = [
    "Bacterial_Spot",
    "Cercospora_Leaf_Spot",
    "Curl_Virus",
    "Healthy_Leaf",
    "Nutrition_Deficiency",
    "Powdery_Mildew",
    "Non_Chilli"
]

EXTENSIONS = {".jpg", ".jpeg", ".png"}


# =====================================
# FEATURE EXTRACTION FUNCTION
# =====================================

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, (224, 224))

    features = []

    total_pixels = 224 * 224

    # =================================
    # 1. RGB COLOUR FEATURES (6)
    # =================================

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for channel in cv2.split(rgb):
        features.append(np.mean(channel))
        features.append(np.std(channel))

    # =================================
    # 2. HSV COLOUR FEATURES (6)
    # =================================

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    for channel in cv2.split(hsv):
        features.append(np.mean(channel))
        features.append(np.std(channel))

    H, S, V = cv2.split(hsv)

    # =================================
    # 3. COLOUR PERCENTAGES (4)
    # =================================

    yellow = cv2.inRange(
        hsv, (15, 40, 40), (35, 255, 255)
    )

    dark = cv2.inRange(
        hsv, (0, 0, 0), (180, 255, 70)
    )

    green = cv2.inRange(
        hsv, (25, 30, 30), (90, 255, 255)
    )

    brown = cv2.inRange(
        hsv, (5, 40, 20), (25, 255, 200)
    )

    features.extend([
        np.count_nonzero(yellow) / total_pixels * 100,
        np.count_nonzero(dark) / total_pixels * 100,
        np.count_nonzero(green) / total_pixels * 100,
        np.count_nonzero(brown) / total_pixels * 100
    ])

    # =================================
    # 4. TEXTURE FEATURES (5)
    # =================================

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    gray_small = cv2.resize(
        gray, (112, 112)
    )

    gray_small = (
        gray_small // 16
    ).astype(np.uint8)

    glcm = graycomatrix(
        gray_small,
        distances=[1],
        angles=[0],
        levels=16,
        symmetric=True,
        normed=True
    )

    features.extend([
        graycoprops(glcm, "contrast")[0, 0],
        graycoprops(glcm, "energy")[0, 0],
        graycoprops(glcm, "homogeneity")[0, 0],
        graycoprops(glcm, "correlation")[0, 0],
        graycoprops(glcm, "dissimilarity")[0, 0]
    ])

    # =================================
    # 5. EDGE FEATURE (1)
    # =================================

    edges = cv2.Canny(
        gray, 50, 150
    )

    edge_density = (
        np.count_nonzero(edges) / total_pixels
    )

    # =================================
    # 6. VEIN FEATURES (2)
    # =================================

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9)
    )

    vein_image = cv2.morphologyEx(
        enhanced,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    _, vein_mask = cv2.threshold(
        vein_image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Vein Density
    vein_density = (
        np.count_nonzero(vein_mask) / total_pixels
    )

    # Vein Pattern Distribution
    h, w = vein_mask.shape

    quadrants = [
        vein_mask[:h//2, :w//2],
        vein_mask[:h//2, w//2:],
        vein_mask[h//2:, :w//2],
        vein_mask[h//2:, w//2:]
    ]

    quadrant_density = [
        np.mean(q > 0) for q in quadrants
    ]

    vein_pattern = np.std(quadrant_density)

    # =================================
    # 7. SHAPE FEATURES (5)
    # =================================

    _, threshold = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:

        contour = max(
            contours,
            key=cv2.contourArea
        )

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(
            contour, True
        )

        circularity = (
            4 * np.pi * area / (perimeter ** 2)
            if perimeter > 0 else 0
        )

        x, y, w, h = cv2.boundingRect(contour)

        aspect_ratio = (
            w / h if h > 0 else 0
        )

        contour_percentage = (
            area / total_pixels * 100
        )

    else:

        area = 0
        perimeter = 0
        circularity = 0
        aspect_ratio = 0
        contour_percentage = 0

    # Add all remaining features
    features.extend([
        edge_density,
        vein_density,
        vein_pattern,
        area,
        perimeter,
        circularity,
        aspect_ratio,
        contour_percentage
    ])

    return features


# =====================================
# FEATURE NAMES (29 FEATURES)
# =====================================

feature_names = [

    "mean_R",
    "std_R",
    "mean_G",
    "std_G",
    "mean_B",
    "std_B",

    "mean_H",
    "std_H",
    "mean_S",
    "std_S",
    "mean_V",
    "std_V",

    "yellow_percentage",
    "dark_percentage",
    "green_percentage",
    "brown_percentage",

    "glcm_contrast",
    "glcm_energy",
    "glcm_homogeneity",
    "glcm_correlation",
    "glcm_dissimilarity",

    "edge_density",
    "vein_density",
    "vein_pattern",

    "area",
    "perimeter",
    "circularity",
    "aspect_ratio",
    "contour_area_percentage"
]


# =====================================
# PROCESS ALL DATASET IMAGES
# =====================================

data = []

for class_name in CLASSES:

    if class_name == "Non_Chilli":
        folder = DATASET / "Non_Chilli"
    else:
        folder = DATASET / "Chilli" / class_name

    if not folder.exists():
        print("Missing folder:", folder)
        continue

    images = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ]

    print(
        f"\nExtracting {class_name}: {len(images)} images"
    )

    for image_path in tqdm(images):

        feature_values = extract_features(image_path)

        if feature_values is not None:

            data.append(
                feature_values + [class_name]
            )


# =====================================
# CREATE DATAFRAME
# =====================================

columns = feature_names + ["label"]

df = pd.DataFrame(
    data,
    columns=columns
)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT,
    index=False
)


# =====================================
# FINAL RESULTS
# =====================================

print("\nFEATURE EXTRACTION COMPLETED")

print("Total samples:", len(df))

print("Total features:", len(feature_names))

print("Dataset saved:", OUTPUT)

print("\nCLASS DISTRIBUTION:")

print(df["label"].value_counts())