# Spam Mail Detector

Classifies SMS text messages as **spam** or **ham** (not spam) using textual features.

## Dataset
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI) — 5,572 labeled messages (`data/sms.tsv`, tab-separated: label, message).

## Approach
1. Load messages and labels.
2. Preprocess text: lowercase, strip punctuation/digits, normalize whitespace.
3. Convert text to numeric features using **Bag of Words** and **TF-IDF** (stopwords removed via `CountVectorizer`/`TfidfVectorizer`).
4. Split into train/test sets (80/20, stratified).
5. Train and compare: **Naive Bayes** (BoW and TF-IDF) and **Logistic Regression** (TF-IDF).
6. Evaluate with accuracy, precision, F1 score, classification report, and a confusion matrix for the best model.

## Results

| Model | Accuracy | Precision | F1 score |
|---|---|---|---|
| Naive Bayes (BoW) | 0.984 | 0.958 | 0.938 |
| Naive Bayes (TF-IDF) | 0.968 | 1.000 | 0.863 |
| Logistic Regression (TF-IDF) | 0.966 | 0.991 | 0.855 |

Best model: **Naive Bayes (BoW)**. Plots (class distribution, message length, confusion matrix) are in `plots/`.

## How to run
```bash
pip install -r requirements.txt
python spam_detector.py
```

## Project structure
```
spam-mail-detector/
├── spam_detector.py
├── requirements.txt
├── README.md
├── data/
│   └── sms.tsv
└── plots/
    ├── class_distribution.png
    ├── length_distribution.png
    └── confusion_matrix.png
```
