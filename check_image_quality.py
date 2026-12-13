import cv2
from pathlib import Path

RAW = Path("dataset/raw")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total = 0
valid = 0
corrupted = 0
corrupted_files = []

for image in RAW.rglob("*"):

    if image.is_file() and image.suffix.lower() in extensions:

        total += 1
        img = cv2.imread(str(image))

        if img is None:
            corrupted += 1
            corrupted_files.append(str(image))
        else:
            valid += 1

print("\nIMAGE QUALITY REPORT")
print("--------------------")
print("Total images:", total)
print("Valid images:", valid)
print("Corrupted images:", corrupted)

if corrupted_files:
    print("\nCorrupted files:")
    for file in corrupted_files:
        print(file)