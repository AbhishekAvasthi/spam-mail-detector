"""
Spam Mail Detector
Classifies SMS messages as spam or ham (not spam) using text features.

Dataset: SMS Spam Collection (UCI) - data/sms.tsv (tab-separated: label, message)
"""

import re
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv("data/sms.tsv", sep="\t", header=None, names=["label", "message"])

print("Dataset shape:", df.shape)
print("\nClass distribution:\n", df["label"].value_counts())
print("\nSample rows:\n", df.head())

# ---------------------------------------------------------
# 2. Preprocess text
# ---------------------------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # remove digits/punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_message"] = df["message"].apply(clean_text)
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# quick EDA plot: message length by class
df["length"] = df["message"].apply(len)
plt.figure(figsize=(8, 5))
df[df["label"] == "ham"]["length"].hist(bins=50, alpha=0.6, label="ham")
df[df["label"] == "spam"]["length"].hist(bins=50, alpha=0.6, label="spam")
plt.xlabel("Message length (characters)")
plt.ylabel("Count")
plt.title("Message Length Distribution: Spam vs Ham")
plt.legend()
plt.savefig("plots/length_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(5, 5))
df["label"].value_counts().plot(kind="bar", color=["steelblue", "salmon"])
plt.title("Class Distribution")
plt.xlabel("Label")
plt.ylabel("Count")
plt.savefig("plots/class_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nEDA plots saved to plots/")

# ---------------------------------------------------------
# 3. Train/test split
# ---------------------------------------------------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean_message"], df["label_num"], test_size=0.2,
    random_state=42, stratify=df["label_num"]
)

# ---------------------------------------------------------
# 4. Feature extraction: Bag of Words + TF-IDF (stopwords removed here)
# ---------------------------------------------------------
count_vec = CountVectorizer(stop_words="english")
X_train_bow = count_vec.fit_transform(X_train_text)
X_test_bow = count_vec.transform(X_test_text)

tfidf_vec = TfidfVectorizer(stop_words="english")
X_train_tfidf = tfidf_vec.fit_transform(X_train_text)
X_test_tfidf = tfidf_vec.transform(X_test_text)

# ---------------------------------------------------------
# 5. Train models
# ---------------------------------------------------------
experiments = {
    "Naive Bayes (BoW)": (MultinomialNB(), X_train_bow, X_test_bow),
    "Naive Bayes (TF-IDF)": (MultinomialNB(), X_train_tfidf, X_test_tfidf),
    "Logistic Regression (TF-IDF)": (LogisticRegression(max_iter=1000), X_train_tfidf, X_test_tfidf),
}

results = {}
for name, (model, X_train_f, X_test_f) in experiments.items():
    model.fit(X_train_f, y_train)
    y_pred = model.predict(X_test_f)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results[name] = {"accuracy": acc, "precision": prec, "f1": f1, "y_pred": y_pred}

    print(f"\n=== {name} ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# ---------------------------------------------------------
# 6. Confusion matrix for the best model
# ---------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["f1"])
best_pred = results[best_name]["y_pred"]

cm = confusion_matrix(y_test, best_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["ham", "spam"])
disp.plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("plots/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nBest model: {best_name} (F1 = {results[best_name]['f1']:.4f})")
print("Confusion matrix saved to plots/confusion_matrix.png")
