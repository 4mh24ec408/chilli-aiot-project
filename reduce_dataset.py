import shutil
import random
from pathlib import Path

SOURCE = Path("dataset/processed")
DESTINATION = Path("dataset/reduced")

random.seed(42)

# Copy all six Chilli classes
chilli_source = SOURCE / "Chilli"
chilli_dest = DESTINATION / "Chilli"

if chilli_dest.exists():
    shutil.rmtree(chilli_dest)

shutil.copytree(chilli_source, chilli_dest)

# Select 2000 Non-Chilli images
non_chilli_source = SOURCE / "Non_Chilli"
non_chilli_dest = DESTINATION / "Non_Chilli"

non_chilli_dest.mkdir(parents=True, exist_ok=True)

images = [
    p for p in non_chilli_source.iterdir()
    if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

selected = random.sample(images, min(2000, len(images)))

for image in selected:
    shutil.copy2(image, non_chilli_dest / image.name)

print("REDUCED DATASET CREATED")
print("Chilli images:", sum(1 for p in chilli_dest.rglob("*") if p.is_file()))
print("Non-Chilli images:", len(selected))