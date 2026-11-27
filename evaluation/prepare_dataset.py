
import csv
import random
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split

COUNT = 5000
SEED = 42

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "data" / "20191226-reviews.csv"
OUTPUT = BASE / "data"

random.seed(SEED)

print("Reading real Amazon phone reviews...")

rows = []
seen = set()

with open(SOURCE, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for item in reader:
        review = (item.get("body") or "").strip()

        try:
            rating = int(float(item.get("rating") or 0))
        except (ValueError, TypeError):
            continue

        if len(review) < 20:
            continue

        if rating not in (1, 2, 3, 4, 5):
            continue

        # Remove duplicate review texts
        key = " ".join(review.lower().split())

        if key in seen:
            continue

        seen.add(key)

        label = (
            "negative" if rating <= 2
            else "neutral" if rating == 3
            else "positive"
        )

        rows.append({
            "review": review,
            "rating": rating,
            "label": label
        })

print(f"Valid unique reviews found: {len(rows)}")

if len(rows) < COUNT:
    raise RuntimeError(
        f"Only {len(rows)} valid reviews found. Need {COUNT}."
    )

# Reproducible random sample
random.shuffle(rows)
rows = rows[:COUNT]

print("Selected 5000 authentic reviews.")

def save_csv(filename, records, fields):
    path = OUTPUT / filename

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in records:
            writer.writerow({
                field: row[field]
                for field in fields
            })

save_csv(
    "reviewsense_upload_5000.csv",
    rows,
    ["review"]
)

save_csv(
    "reviews_labeled_5000.csv",
    rows,
    ["review", "rating", "label"]
)

train, test = train_test_split(
    rows,
    test_size=0.2,
    random_state=SEED,
    stratify=[row["label"] for row in rows]
)

fields = ["review", "rating", "label"]

save_csv("train.csv", train, fields)
save_csv("test.csv", test, fields)

print("\nDATASET PREPARATION COMPLETE!")
print("------------------------------")
print(f"Total reviews: {len(rows)}")
print(f"Training reviews: {len(train)}")
print(f"Testing reviews: {len(test)}")

print("\nSentiment distribution:")
for label, count in Counter(
    row["label"] for row in rows
).items():
    print(f"{label}: {count}")

print(f"\nFiles saved to: {OUTPUT}")
