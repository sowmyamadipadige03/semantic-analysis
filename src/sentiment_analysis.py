"""
Twitter Sentiment Analysis
---------------------------
End-to-end pipeline: load data -> clean text -> EDA -> TF-IDF + Logistic
Regression classifier -> evaluation -> save visuals + trained model.

Run:  python src/sentiment_analysis.py
"""

import re
import string
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_curve, auc
)

sns.set_style("whitegrid")
DATA_PATH = "data/tweets_sample.csv"
VISUALS_DIR = "visuals"

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, encoding="latin-1")
df = df.rename(columns={"SentimentText": "text", "Sentiment": "label"})
print(f"Loaded {len(df)} tweets | class balance:\n{df['label'].value_counts()}")

# ----------------------------------------------------------------------
# 2. CLEAN TEXT
# ----------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # URLs
    text = re.sub(r"@\w+", "", text)                     # mentions
    text = re.sub(r"#", "", text)                         # hashtag symbol (keep word)
    text = re.sub(r"[^a-z\s]", " ", text)                 # punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

# ----------------------------------------------------------------------
# 3. EDA VISUALS
# ----------------------------------------------------------------------
# 3a. Class distribution
plt.figure(figsize=(5, 4))
sns.countplot(x="label", data=df, palette=["#e74c3c", "#2ecc71"])
plt.xticks([0, 1], ["Negative", "Positive"])
plt.title("Class Distribution")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/class_distribution.png", dpi=150)
plt.close()

# 3b. Word clouds per sentiment
for label, name, cmap in [(1, "positive", "Greens"), (0, "negative", "Reds")]:
    text_blob = " ".join(df[df["label"] == label]["clean_text"].sample(
        min(8000, (df["label"] == label).sum()), random_state=42))
    wc = WordCloud(width=800, height=400, background_color="white",
                    colormap=cmap, max_words=100).generate(text_blob)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Most Common Words - {name.title()} Tweets")
    plt.tight_layout()
    plt.savefig(f"{VISUALS_DIR}/wordcloud_{name}.png", dpi=150)
    plt.close()

# 3c. Tweet length distribution
df["length"] = df["clean_text"].str.split().apply(len)
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="length", hue="label", bins=30, kde=True, palette=["#e74c3c", "#2ecc71"])
plt.title("Tweet Length Distribution by Sentiment")
plt.xlabel("Word count")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/length_distribution.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT + TF-IDF
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=3)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ----------------------------------------------------------------------
# 5. TRAIN MODEL
# ----------------------------------------------------------------------
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_tfidf, y_train)

# ----------------------------------------------------------------------
# 6. EVALUATE
# ----------------------------------------------------------------------
y_pred = model.predict(X_test_tfidf)
y_proba = model.predict_proba(X_test_tfidf)[:, 1]

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")
print("\n" + classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

# 6a. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
plt.title(f"Confusion Matrix (Accuracy: {acc:.2%})")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/confusion_matrix.png", dpi=150)
plt.close()

# 6b. ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, color="#2ecc71", label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/roc_curve.png", dpi=150)
plt.close()

# 6c. Top predictive words
feature_names = np.array(vectorizer.get_feature_names_out())
coefs = model.coef_[0]
top_pos_idx = np.argsort(coefs)[-15:]
top_neg_idx = np.argsort(coefs)[:15]

plt.figure(figsize=(8, 6))
top_words = list(feature_names[top_neg_idx]) + list(feature_names[top_pos_idx])
top_coefs = list(coefs[top_neg_idx]) + list(coefs[top_pos_idx])
colors = ["#e74c3c"] * 15 + ["#2ecc71"] * 15
plt.barh(top_words, top_coefs, color=colors)
plt.title("Top 15 Words Driving Positive vs Negative Predictions")
plt.xlabel("Model Coefficient (Logistic Regression)")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/top_predictive_words.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 7. SAVE MODEL
# ----------------------------------------------------------------------
joblib.dump(model, "src/sentiment_model.joblib")
joblib.dump(vectorizer, "src/tfidf_vectorizer.joblib")

# ----------------------------------------------------------------------
# 8. QUICK MANUAL TEST
# ----------------------------------------------------------------------
def predict_sentiment(text: str) -> str:
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    return "Positive" if pred == 1 else "Negative"

samples = [
    "I absolutely love this, best day ever!",
    "This is the worst experience I've ever had.",
    "It's okay, nothing special but not bad either."
]
print("\nSample predictions:")
for s in samples:
    print(f"  '{s}' -> {predict_sentiment(s)}")

print("\nAll visuals saved to /visuals, model saved to /src")
