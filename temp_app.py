import os
import cv2
import joblib
import numpy as np
import pandas as pd
import uuid

from pathlib import Path
from flask import Flask, request, render_template_string, send_from_directory
from werkzeug.utils import secure_filename
from skimage.feature import graycomatrix, graycoprops


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
UPLOAD_FOLDER = BASE_DIR / "temp_uploads"
STATIC_FOLDER = BASE_DIR / "website" / "static"

UPLOAD_FOLDER.mkdir(exist_ok=True)
STATIC_FOLDER.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(STATIC_FOLDER))

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# ==========================================
# LOAD RANDOM FOREST MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

print("Random Forest model loaded successfully!")
print("Model classes:", model.classes_)


# ==========================================
# FEATURE NAMES - 29 FEATURES
# ==========================================

FEATURE_NAMES = [
    "mean_R", "std_R",
    "mean_G", "std_G",
    "mean_B", "std_B",
    "mean_H", "std_H",
    "mean_S", "std_S",
    "mean_V", "std_V",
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


if hasattr(model, "n_features_in_"):
    if model.n_features_in_ != 29:
        raise ValueError(
            f"Model expects {model.n_features_in_} features, not 29."
        )

if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != FEATURE_NAMES:
        raise ValueError("Feature names do not match the model.")


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, (224, 224))

    features = []

    total_pixels = 224 * 224

    # RGB FEATURES

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for channel in cv2.split(rgb):
        features.append(np.mean(channel))
        features.append(np.std(channel))

    # HSV FEATURES

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    for channel in cv2.split(hsv):
        features.append(np.mean(channel))
        features.append(np.std(channel))

    # COLOUR PERCENTAGES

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

    # GRAYSCALE

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # GLCM FEATURES

    gray_small = cv2.resize(gray, (112, 112))
    gray_small = (gray_small // 16).astype(np.uint8)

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

    # EDGE DENSITY

    edges = cv2.Canny(gray, 50, 150)

    edge_density = (
        np.count_nonzero(edges) / total_pixels
    )

    # VEIN FEATURES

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

    vein_density = (
        np.count_nonzero(vein_mask) / total_pixels
    )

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

    # SHAPE FEATURES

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

        perimeter = cv2.arcLength(contour, True)

        circularity = (
            4 * np.pi * area / (perimeter ** 2)
            if perimeter > 0 else 0
        )

        x, y, w, h = cv2.boundingRect(contour)

        aspect_ratio = w / h if h > 0 else 0

        contour_percentage = (
            area / total_pixels * 100
        )

    else:

        area = 0
        perimeter = 0
        circularity = 0
        aspect_ratio = 0
        contour_percentage = 0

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

    if len(features) != 29:
        raise ValueError(
            f"Expected 29 features, got {len(features)}"
        )

    return features


# ==========================================
# WEBSITE DESIGN
# ==========================================

HTML = """

<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport" content="width=device-width, initial-scale=1">

<title>Chilli AI | Disease Detection</title>

<style>

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

html {
    scroll-behavior: smooth;
}

body {
    font-family: Arial, sans-serif;
    color: #174b27;
    min-height: 100vh;
}


/* =====================================
   FARM BACKGROUND
===================================== */

.hero {

    min-height: 100vh;

    background:
        linear-gradient(
            rgba(0, 30, 10, 0.25),
            rgba(0, 30, 10, 0.35)
        ),
        url("/static/background.jpg");

    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;

    display: flex;
    flex-direction: column;

}


/* =====================================
   NAVIGATION BAR
===================================== */

.navbar {

    width: 100%;
    min-height: 85px;

    display: flex;
    align-items: center;
    justify-content: space-between;

    padding: 15px 5%;

    background: rgba(0, 65, 30, 0.94);

    border-bottom: 2px solid #75bd56;

}

.brand {

    display: flex;
    align-items: center;
    gap: 12px;

}

.brand-icon {
    font-size: 42px;
}

.brand h2 {

    font-size: 27px;
    color: white;

}

.brand p {

    font-size: 12px;
    color: #d7f5c8;
    margin-top: 4px;

}

.nav-links {

    display: flex;
    gap: 30px;

}

.nav-links a {

    color: white;
    text-decoration: none;

    font-size: 15px;
    font-weight: bold;

    transition: 0.3s;

}

.nav-links a:hover {
    color: #b6f58a;
}


/* =====================================
   MAIN CONTENT
===================================== */

.main-content {

    flex: 1;

    display: flex;
    flex-direction: column;
    align-items: center;

    padding: 40px 15px 30px;

}


/* =====================================
   MAIN HEADING
===================================== */

.page-heading {

    text-align: center;
    margin-bottom: 30px;

}

.page-heading h1 {

    font-size: 40px;
    color: white;

    text-shadow: 2px 3px 7px black;

    margin-bottom: 12px;

}

.page-heading h1 span {
    color: #a9ed60;
}

.page-heading p {

    font-size: 18px;
    color: white;

    text-shadow: 1px 2px 5px black;

}


/* =====================================
   WHITE UPLOAD CARD
===================================== */

.upload-card {

    width: 100%;
    max-width: 700px;

    padding: 30px 30px;

    background: rgba(245, 255, 237, 0.94);

    border: 2px solid #269b45;

    border-radius: 24px;

    box-shadow:
        0 10px 35px rgba(0,0,0,0.35),
        0 0 15px rgba(60,150,60,0.25);

    text-align: center;

}


/* =====================================
   CARD HEADING
===================================== */

.card-icon {

    font-size: 50px;
    margin-bottom: 8px;

}

.upload-card h2 {

    font-size: 30px;

    color: #07552a;

    margin-bottom: 8px;

}

.card-subtitle {

    font-size: 16px;

    color: #435b48;

    margin-bottom: 25px;

}


/* =====================================
   UPLOAD AREA
===================================== */

.upload-area {

    width: 100%;

    padding: 25px 15px;

    background: rgba(255,255,255,0.45);

    border: 2px dashed #389b53;

    border-radius: 15px;

    cursor: pointer;

    transition: 0.3s;

}

.upload-area:hover {

    background: #e8f8df;

    border-color: #08752f;

}

.upload-icon {

    font-size: 55px;

    color: #08752f;

    margin-bottom: 10px;

}

.upload-area p {

    font-size: 18px;

    font-weight: bold;

    color: #164c27;

    margin-bottom: 8px;

}

.upload-area small {

    font-size: 14px;

    color: #526b56;

}


/* =====================================
   FILE INPUT
===================================== */

input[type="file"] {

    display: block;

    width: 100%;
    max-width: 400px;

    margin: 15px auto 0;

    padding: 10px;

    background: white;

    border: 1px solid #83b88c;

    border-radius: 10px;

    color: #234c2e;

}

input[type="file"]::file-selector-button {

    background: #087d32;

    color: white;

    border: none;

    padding: 10px 16px;

    border-radius: 8px;

    cursor: pointer;

    margin-right: 10px;

}


/* =====================================
   IMAGE PREVIEW
===================================== */

.preview {

    display: none;

    max-width: 280px;
    width: 100%;

    max-height: 180px;

    object-fit: contain;

    margin: 18px auto 0;

    border: 3px solid white;

    border-radius: 12px;

    box-shadow: 0 3px 12px rgba(0,0,0,0.2);

}


/* =====================================
   PREDICT BUTTON
===================================== */

.predict-button {

    width: 280px;
    max-width: 100%;

    padding: 15px;

    margin-top: 25px;

    background: #078b2b;

    color: white;

    border: 2px solid #006b24;

    border-radius: 14px;

    font-size: 20px;

    font-weight: bold;

    cursor: pointer;

    box-shadow: 0 5px 10px rgba(0,0,0,0.2);

    transition: 0.3s;

}

.predict-button:hover {

    background: #056321;

    transform: translateY(-2px);

}


/* =====================================
   PREDICTION RESULT
===================================== */

.result {

    margin-top: 25px;

    padding: 18px;

    background: #e4f7dd;

    border: 2px solid #a3d49b;

    border-radius: 15px;

}

.result h2 {

    color: #15572b;

    font-size: 21px;

    margin-bottom: 12px;

}

.prediction-name {

    color: #08772c;

    font-size: 26px;

    font-weight: bold;

    margin-bottom: 15px;

}

.result img {

    max-width: 280px;
    width: 100%;

    max-height: 200px;

    object-fit: contain;

    border-radius: 12px;

    border: 3px solid white;

}


/* =====================================
   ERROR MESSAGE
===================================== */

.error {

    margin-top: 20px;

    padding: 13px;

    background: #ffe4e4;

    color: #a00000;

    border: 1px solid #e59a9a;

    border-radius: 10px;

}


/* =====================================
   TAGLINE
===================================== */

.tagline {

    margin-top: 22px;

    color: #15582a;

    font-size: 17px;

    font-weight: bold;

}


/* =====================================
   FOOTER
===================================== */

.footer {

    padding: 17px;

    text-align: center;

    background: rgba(0, 65, 30, 0.94);

    color: white;

    font-size: 14px;

}


/* =====================================
   RESPONSIVE DESIGN
===================================== */

@media(max-width: 750px) {

    .navbar {

        flex-direction: column;
        gap: 15px;

        padding: 18px 10px;

    }

    .nav-links {

        gap: 18px;

        flex-wrap: wrap;

        justify-content: center;

    }

    .nav-links a {
        font-size: 13px;
    }

    .page-heading h1 {
        font-size: 29px;
    }

    .page-heading p {
        font-size: 15px;
    }

    .upload-card {
        padding: 23px 15px;
    }

    .upload-card h2 {
        font-size: 24px;
    }

    .card-subtitle {
        font-size: 14px;
    }

    .upload-area {
        padding: 20px 10px;
    }

    .tagline {
        font-size: 14px;
    }

    .hero {
        background-attachment: scroll;
    }

}

</style>

</head>


<body>

<div class="hero">


<!-- =====================================
     NAVIGATION
===================================== -->

<header class="navbar">

    <div class="brand">

        <div class="brand-icon">🌿</div>

        <div>

            <h2>Chilli AI</h2>

            <p>Smart Farming • Healthy Crops</p>

        </div>

    </div>


    <nav class="nav-links">

        <a href="/">Home</a>

        <a href="#about">About</a>

        <a href="#benefits">Benefits</a>

        <a href="#contact">Contact</a>

    </nav>

</header>


<!-- =====================================
     MAIN SECTION
===================================== -->

<main class="main-content" id="about">


    <div class="page-heading">

        <h1>
            <span>Chilli</span> Leaf Disease Detection
        </h1>

        <p>
            AI-Based Chilli Plant Health Classification
        </p>

    </div>


    <!-- =====================================
         WHITE UPLOAD CARD
    ===================================== -->

    <div class="upload-card">


        <div class="card-icon">
            🌿
        </div>


        <h2>
            Upload Chilli Leaf Image
        </h2>


        <p class="card-subtitle">

            Select an image of chilli leaf and click Predict
            to check for disease.

        </p>


        <!-- UPLOAD FORM -->

        <form method="POST"
              action="/predict"
              enctype="multipart/form-data">


            <div class="upload-area">


                <div class="upload-icon">
                    ☁
                </div>


                <p>
                    Choose an image to upload
                </p>


                <small>
                    JPG, JPEG, PNG supported
                </small>


                <input
                    type="file"
                    name="image"
                    id="imageInput"
                    accept=".jpg,.jpeg,.png"
                    required
                    onchange="previewImage(event)"
                >


                <img
                    id="preview"
                    class="preview"
                    alt="Uploaded chilli leaf preview"
                >


            </div>


            <button
                type="submit"
                class="predict-button"
            >

                🔍 Predict Disease

            </button>


        </form>


        <!-- ERROR MESSAGE -->

        {% if error %}

            <div class="error">
                {{ error }}
            </div>

        {% endif %}


        <!-- PREDICTION RESULT -->

        {% if prediction %}

            <div class="result">

                <h2>
                    🌿 Prediction Result
                </h2>

                <div class="prediction-name">
                    {{ prediction }}
                </div>

                <img
                    src="{{ image_url }}"
                    alt="Uploaded chilli leaf"
                >

            </div>

        {% endif %}


        <!-- TAGLINE -->

        <div class="tagline">

            🌿 Healthy Leaves • Healthy Crops • Better Future

        </div>


    </div>

</main>


<!-- =====================================
     FOOTER
===================================== -->

<footer class="footer" id="contact">

    © 2026 Chilli AI | AI-Based Plant Disease Detection

</footer>


</div>


<!-- =====================================
     IMAGE PREVIEW JAVASCRIPT
===================================== -->

<script>

function previewImage(event) {

    const preview = document.getElementById("preview");

    const file = event.target.files[0];

    if (file) {

        preview.src = URL.createObjectURL(file);

        preview.style.display = "block";

    }

}

</script>


</body>

</html>

"""


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return render_template_string(
        HTML,
        prediction=None,
        image_url=None,
        error=None
    )


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])

def predict():

    if "image" not in request.files:

        return render_template_string(
            HTML,
            error="Please select an image.",
            prediction=None,
            image_url=None
        )

    file = request.files["image"]

    if file.filename == "":

        return render_template_string(
            HTML,
            error="No image selected.",
            prediction=None,
            image_url=None
        )

    extension = file.filename.rsplit(".", 1)[-1].lower()

    if extension not in ALLOWED_EXTENSIONS:

        return render_template_string(
            HTML,
            error="Upload JPG, JPEG or PNG images only.",
            prediction=None,
            image_url=None
        )

    filename = secure_filename(file.filename)

    unique_name = str(uuid.uuid4()) + "_" + filename

    image_path = UPLOAD_FOLDER / unique_name

    file.save(str(image_path))

    try:

        feature_values = extract_features(image_path)

        if feature_values is None:

            raise ValueError(
                "Unable to read the uploaded image."
            )

        input_data = pd.DataFrame(
            [feature_values],
            columns=FEATURE_NAMES
        )

        prediction = model.predict(input_data)[0]

        return render_template_string(
            HTML,
            prediction=prediction,
            image_url="/uploads/" + unique_name,
            error=None
        )

    except Exception as e:

        print("Prediction error:", e)

        return render_template_string(
            HTML,
            error="Prediction failed: " + str(e),
            prediction=None,
            image_url=None
        )


# ==========================================
# DISPLAY UPLOADED IMAGE
# ==========================================

@app.route("/uploads/<filename>")

def uploaded_file(filename):

    return send_from_directory(
        str(UPLOAD_FOLDER),
        filename
    )


# ==========================================
# RUN WEBSITE
# ==========================================

if __name__ == "__main__":

    print("\nStarting Chilli AI Website...")

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=False
    )