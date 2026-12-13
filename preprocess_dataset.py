import cv2
from pathlib import Path

RAW = Path("dataset/raw")
PROCESSED = Path("dataset/processed")

SIZE = (224, 224)

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total = 0
failed = 0

for image_path in RAW.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in extensions:
        continue

    relative_path = image_path.relative_to(RAW)

    output_path = PROCESSED / relative_path
    output_path = output_path.with_suffix(".jpg")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))

    if image is None:
        failed += 1
        continue

    resized = cv2.resize(image, SIZE)

    success = cv2.imwrite(str(output_path), resized)

    if success:
        total += 1
    else:
        failed += 1

print("\nPREPROCESSING COMPLETED")
print("Processed images:", total)
print("Failed images:", failed)
print("Image size: 224 x 224")
print("Output folder:", PROCESSED)