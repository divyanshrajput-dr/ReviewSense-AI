# ReviewSense AI — Authentic Amazon phone/accessory reviews

This package **does not contain fabricated reviews**. Run the downloader to obtain 5,000 real reviews directly from the McAuley Lab Amazon Reviews 2023 source.

Source: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
Category file: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/Cell_Phones_and_Accessories.jsonl.gz

## Windows PowerShell setup

Open PowerShell in this extracted folder, then run:

```powershell
py -m pip install -r requirements.txt
py prepare_dataset.py
py evaluate_models.py
```

The downloader streams the official compressed source, sampling up to 5,000 unique reviews from the first 120,000 records that it scans, with a fixed random seed. This is a reproducible **prefix-based sample**, not a statistically representative random sample of all Amazon phone reviews. It may take several minutes and requires internet access. Use `py prepare_dataset.py --scan-limit 300000` if too few eligible reviews are found. The script does not save the full source file.

## Generated files

- `data/reviewsense_upload_5000.csv`: **review** column only; directly upload into ReviewSense AI.
- `data/reviews_labeled_5000.csv`: original text, star-rating-derived label, rating, parent product ID and source.
- `data/train.csv`: 80% stratified train split.
- `data/test.csv`: 20% stratified test split.
- `data/manifest.json`: source, seed and label rules.
- `results/metrics.json`: accuracy, macro precision, macro recall, macro F1, per-class metrics, confusion matrices.
- `results/test_predictions.csv`: side-by-side predictions for error analysis.

## Methodology

Ratings 1–2 -> negative; 3 -> neutral; 4–5 -> positive. These are **weak labels** inferred from customer ratings, not gold-standard sentiment annotations. VADER is rule-based and requires no training. The TF-IDF + Logistic Regression pipeline trains only on `train.csv`. Both models are evaluated against exactly the same held-out `test.csv`, avoiding test-data leakage. Macro metrics give equal weight to each class. A high score measures agreement with rating-derived labels, not necessarily true human sentiment. Product category includes accessories, not only phones. Summaries on the dashboard are extractive, not abstractive.

## Privacy, attribution and usage

The dataset belongs to its original publishers; follow its licensing and research-use terms. Do not publish personal identifiers. This export intentionally omits reviewer IDs. Cite: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, Amazon Reviews 2023, https://amazon-reviews-2023.github.io/ .

## Tests

```powershell
py -m unittest discover -s tests -v
```
