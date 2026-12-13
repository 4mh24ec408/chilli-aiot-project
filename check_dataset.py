from pathlib import Path

RAW = Path("dataset/raw")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total = 0

categories = [
    RAW / "Chilli" / "Bacterial_Spot",
    RAW / "Chilli" / "Cercospora_Leaf_Spot",
    RAW / "Chilli" / "Curl_Virus",
    RAW / "Chilli" / "Healthy_Leaf",
    RAW / "Chilli" / "Nutrition_Deficiency",
    RAW / "Chilli" / "Powdery_Mildew",
    RAW / "Non_Chilli"
]

for folder in categories:
    count = sum(
        1 for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    )

    print(f"{folder.name}: {count}")
    total += count

print("\nTotal images:", total)