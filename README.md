# DocSense — Document Classifier

NLP-powered document classification into 6 business categories.  
Built with scikit-learn · FastAPI · Docker.

---

## Categories

| Category | Example documents |
|---|---|
| Invoice | Bills, pro forma invoices, tax invoices |
| Contract | Service agreements, NDAs, employment contracts |
| Email | Business emails, follow-ups, newsletters |
| Financial Report | P&L statements, annual reports, budget forecasts |
| Legal Document | Court rulings, powers of attorney, articles of incorporation |
| Technical Manual | API docs, installation guides, runbooks |

---

## Architecture

```
doc-classifier/
├── model/
│   └── classifier.py     # TF-IDF + Logistic Regression + keyword boosting
├── app/
│   ├── main.py           # FastAPI REST API
│   └── static/
│       └── index.html    # Single-page UI
├── tests/
│   └── test_classifier.py
├── requirements.txt
└── Dockerfile
```

**Model pipeline:**
1. Text → TF-IDF vectorizer (unigrams + bigrams + trigrams, 8k features)
2. Logistic Regression classifier (C=5, balanced class weights)
3. Keyword signal boosting (regex patterns per category)
4. Blended score: 70% ML + 30% keyword → normalised confidence

---

## Run locally

```bash
# Install dependencies
pip install -r requirements.txt

# Start the API + UI
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload

# Open in browser
open http://localhost:8080
```

---

## Run with Docker

```bash
# Build
docker build -t docsense:latest .

# Run
docker run -p 8080:8080 docsense:latest

# Open
open http://localhost:8080
```

---

## API Reference

### `POST /classify/text`
Classify raw text.

```json
// Request
{ "text": "Invoice #001 amount due 4500 EUR..." }

// Response
{
  "label": "Invoice",
  "confidence": 78.3,
  "confidence_label": "High",
  "color": "#3B82F6",
  "scores": [
    { "category": "Invoice", "score": 78.3, "color": "#3B82F6" },
    ...
  ],
  "word_count": 42,
  "char_count": 210,
  "latency_ms": 4.2
}
```

### `POST /classify/file`
Upload a `.txt`, `.md`, or `.csv` file (multipart form).

### `GET /categories`
List all supported categories with their display colors.

---

## Run tests

```bash
python -m pytest tests/ -v
```

Current test coverage includes category predictions, response structure, score normalization, validation, and singleton loading.

---

## Limitations

This is a portfolio-ready MVP trained on a small demo dataset. It is useful for showing the full ML application workflow, but production use would require a larger labeled dataset, validation metrics on held-out real documents, monitoring, and model retraining.

---

## Extend the model

To add a new category:
1. Add the category name to `CATEGORIES` in `model/classifier.py`
2. Add keyword patterns to `KEYWORD_SIGNALS`
3. Add at least 5 training examples to `TRAINING_DATA`
4. Delete `model/classifier.pkl` to force retraining
5. Restart the server

---

## Tech stack

| Component | Technology |
|---|---|
| NLP | scikit-learn TF-IDF + LogisticRegression |
| API | FastAPI + uvicorn |
| UI | Vanilla HTML/CSS/JS |
| Container | Docker |
| Testing | pytest |
