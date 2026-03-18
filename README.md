# 📰 Fake News Detector using BERT + Logistic Regression

A machine learning project that classifies news headlines as **Real** or **Fake** using BERT embeddings and Logistic Regression, with an additional live source verification layer powered by the Google Custom Search API.

---

## 🧠 How It Works

This project uses a two-stage detection approach:

1. **Source Verification** — The headline is first cross-checked against real web sources using the Google Custom Search API. If a highly similar headline (≥90% match) is found on a trusted site, it proceeds to the model prediction. Otherwise, it is immediately flagged as likely fake.

2. **ML Prediction** — The headline is converted into a semantic vector using BERT (`bert-base-uncased`), then classified by a trained Logistic Regression model.

---

## 📊 Model Performance

Tested on 11,173 samples (75/25 train-test split):

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Fake (0) | 0.92 | 0.92 | 0.92 | 5,856 |
| Real (1) | 0.91 | 0.91 | 0.91 | 5,317 |
| **Overall Accuracy** | | | **0.92** | **11,173** |

---

## 🛠️ Tech Stack

- **Python 3.11**
- **BERT** (`bert-base-uncased`) via HuggingFace Transformers
- **PyTorch** — for running BERT inference
- **Scikit-learn** — Logistic Regression classifier
- **NLTK** — text preprocessing (stopwords, lemmatization)
- **FuzzyWuzzy** — string similarity for source matching
- **Google Custom Search API** — live source verification
- **Pandas / NumPy** — data handling
- **Google Colab** (T4 GPU) — training environment

---

## 📁 Project Structure

```
├── Fake_News_BERT.ipynb   # Main notebook
├── .env.example           # Environment variable template
├── .gitignore             # Git ignore rules
└── README.md              # This file
```

---

## 🚀 Getting Started

### Prerequisites
This project is designed to run on **Google Colab** due to BERT's GPU requirements. Running on CPU only is possible but will be very slow.

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/fake-news-bert.git
```

### 2. Prepare the Dataset
The notebook uses two CSV files:
- `cleaned_fake.csv` — fake news articles
- `cleaned_true.csv` — real news articles

Upload these to your Google Drive under a folder named `datasets_fake-news/`, then update the file paths in the notebook if needed.

### 3. Set Up API Credentials
This project uses the **Google Custom Search API** for source verification. You will need:
- A **Google API Key** with Custom Search API enabled
- A **Custom Search Engine ID (CX)**

In Google Colab, store these as **Secrets** (🔑 icon in the left sidebar):

| Secret Name | Value |
|-------------|-------|
| `GOOGLE_API_KEY` | Your Google API Key |
| `GOOGLE_CX` | Your Custom Search Engine ID |

Then access them in the notebook like this:
```python
from google.colab import userdata

GOOGLE_API_KEY = userdata.get("GOOGLE_API_KEY")
GOOGLE_CX = userdata.get("GOOGLE_CX")
```

> ⚠️ **Never hardcode API keys directly in the notebook.**

### 4. Run the Notebook
Open `Fake_News_BERT.ipynb` in Google Colab, connect to a **T4 GPU runtime**, and run all cells in order.

---

## 🔍 Example Usage

```
Enter a news title to check: Johnny Sins says he will help Duterte
❌ No exact match found. Likely Fake News.
🚨 Prediction: Fake News (No Trusted Source Found)
```

---

## ⚙️ Pipeline Overview

```
Raw News Title
      │
      ▼
Text Cleaning (lowercase, remove stopwords, lemmatize)
      │
      ▼
Google Source Verification (FuzzyWuzzy ≥ 90% match)
      │
   ┌──┴──┐
  Found  Not Found
   │        │
   ▼        ▼
BERT     Flag as
Embedding  Fake News
   │
   ▼
Logistic Regression
   │
   ▼
Real / Fake + Confidence Score
```

---

## ⚠️ Limitations

- The model classifies based on **headline only**, not the full article body.
- Source verification depends on Google Custom Search API quota limits.
- The Logistic Regression solver may hit iteration limits on large datasets — consider increasing `max_iter` or scaling the data for better convergence.
- BERT is resource-intensive; a GPU runtime is strongly recommended.

---

## 📌 Notes

- Training was done on Google Colab using a **T4 GPU**.
- The model achieves **92% accuracy** on the test set.
- For future work, fine-tuning BERT end-to-end (instead of using it as a feature extractor) could improve performance further.

---

## 📄 License

This project is for educational purposes.