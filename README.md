# Twitter Sentiment Analysis

An end-to-end NLP pipeline that classifies tweets as **positive** or **negative** using TF-IDF vectorization and Logistic Regression, with a full exploratory data analysis and evaluation suite.

## 📌 Overview

This project walks through a complete text classification workflow:
1. Clean and preprocess raw tweet text (remove URLs, mentions, punctuation)
2. Explore the data visually (class balance, word clouds, tweet length)
3. Vectorize text with TF-IDF (unigrams + bigrams)
4. Train a Logistic Regression classifier
5. Evaluate with accuracy, F1, confusion matrix, and ROC-AUC
6. Inspect which words most drive positive vs. negative predictions

## 📊 Dataset

40,000 balanced tweets (20k positive / 20k negative), sampled from a public [Twitter Sentiment dataset](https://github.com/vineetdhanawat/twitter-sentiment-analysis) originally derived from the Sentiment140 corpus.

## 🛠️ Tech Stack

`Python` · `pandas` · `scikit-learn` · `matplotlib` / `seaborn` · `WordCloud`

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | 76.2% |
| F1 Score | 0.763 |

A simple TF-IDF + Logistic Regression baseline gets to ~76% on noisy, real-world tweet text — a solid, fully-explainable starting point before reaching for heavier models like BERT.

### Key visuals

| Class Distribution | Confusion Matrix |
|---|---|
| ![class](visuals/class_distribution.png) | ![cm](visuals/confusion_matrix.png) |

| Positive Word Cloud | Negative Word Cloud |
|---|---|
| ![pos](visuals/wordcloud_positive.png) | ![neg](visuals/wordcloud_negative.png) |

| ROC Curve | Top Predictive Words |
|---|---|
| ![roc](visuals/roc_curve.png) | ![words](visuals/top_predictive_words.png) |

## 🚀 Getting Started

```bash
git clone https://github.com/<your-username>/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
pip install -r requirements.txt
python src/sentiment_analysis.py
```

This will regenerate all visuals in `/visuals` and save the trained model to `/src`.

## 🔮 Try it yourself

```python
import joblib
model = joblib.load("src/sentiment_model.joblib")
vectorizer = joblib.load("src/tfidf_vectorizer.joblib")

text = "I absolutely love this!"
pred = model.predict(vectorizer.transform([text]))[0]
print("Positive" if pred == 1 else "Negative")
```

## 📁 Project Structure

```
twitter-sentiment-analysis/
├── data/
│   └── tweets_sample.csv
├── src/
│   ├── sentiment_analysis.py
│   ├── sentiment_model.joblib
│   └── tfidf_vectorizer.joblib
├── visuals/
│   └── *.png
├── requirements.txt
└── README.md
```

## 💡 Future Improvements
- Try a transformer-based model (DistilBERT) and compare performance
- Add neutral sentiment as a third class
- Deploy as a simple Streamlit app for live predictions

## 👤 Author

Built by Sweety — final-year BTech CSE (AI/ML) student.
