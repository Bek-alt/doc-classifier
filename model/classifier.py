"""
Document Classifier — NLP-based document type detection.
Uses TF-IDF + Logistic Regression with keyword boosting.
"""

import re
import pickle
import warnings
from pathlib import Path
from typing import Optional
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

CATEGORIES = [
    "Invoice",
    "Contract",
    "Email",
    "Financial Report",
    "Legal Document",
    "Technical Manual",
]

CATEGORY_ICONS = {
    "Invoice": "receipt",
    "Contract": "file-signature",
    "Email": "envelope",
    "Financial Report": "chart-line",
    "Legal Document": "scale-balanced",
    "Technical Manual": "book-open",
}

CATEGORY_COLORS = {
    "Invoice": "#3B82F6",
    "Contract": "#8B5CF6",
    "Email": "#10B981",
    "Financial Report": "#F59E0B",
    "Legal Document": "#EF4444",
    "Technical Manual": "#6366F1",
}

# Keyword signals per category (boost scoring)
KEYWORD_SIGNALS = {
    "Invoice": [
        r"\binvoice\b", r"\binv[-#]\d+", r"\bamount due\b", r"\bpayment due\b",
        r"\bvat\b", r"\bsubtotal\b", r"\bbill to\b", r"\bpro forma\b",
        r"\biban\b", r"\btax invoice\b", r"\bline items?\b",
    ],
    "Contract": [
        r"\bagreement\b", r"\bcontract\b", r"\bparty [ab]\b", r"\bgoverned by\b",
        r"\bterms and conditions\b", r"\bnon-?disclosure\b", r"\bnda\b",
        r"\blicensee\b", r"\bwhereas\b", r"\bhereby\b", r"\bindemnif",
    ],
    "Email": [
        r"\bdear\b", r"\bhi\b", r"\bhello\b", r"\bregards\b", r"\bsincerely\b",
        r"\bhope you('re| are)\b", r"\bfollow.?up\b", r"\bplease find\b",
        r"\blooking forward\b", r"\bsubject:\b", r"\bfrom:\b", r"\bto:\b",
    ],
    "Financial Report": [
        r"\brevenue\b", r"\bebitda\b", r"\bp&l\b", r"\bnet profit\b",
        r"\bbalance sheet\b", r"\bcash flow\b", r"\bgross margin\b",
        r"\byoy\b", r"\bfiscal year\b", r"\bq[1-4]\b", r"\bshareholders?\b",
    ],
    "Legal Document": [
        r"\bcourt\b", r"\bruling\b", r"\bdefendant\b", r"\bplaintiff\b",
        r"\bpower of attorney\b", r"\bstatutory\b", r"\bhereby ordered\b",
        r"\barticles of\b", r"\bincorporation\b", r"\bsolemnly\b",
    ],
    "Technical Manual": [
        r"\binstallation\b", r"\bstep \d+\b", r"\bconfigure\b", r"\bdeploy\b",
        r"\bapi\b", r"\bendpoint\b", r"\bdocker\b", r"\bsystem requirements\b",
        r"\buser manual\b", r"\brunbook\b", r"\bdocumentation\b",
    ],
}

TRAINING_DATA = [
    # --- Invoice ---
    ("Invoice #INV-001 for consulting services. Amount due: 4500 EUR. Payment due in 30 days. VAT 21% included.", "Invoice"),
    ("Please find the invoice for March services rendered. Total billed: 12,000. Bank transfer to IBAN BE123456789.", "Invoice"),
    ("Pro forma invoice for software licenses. Quantity: 10 units at 200 each. Subtotal 2000 + VAT.", "Invoice"),
    ("Bill to: Acme Corp. Invoice date: March 2024. Due date: April 2024. Line items: design services 3000 EUR.", "Invoice"),
    ("Tax invoice number 2024-089. Vendor: Tech Solutions BVBA. Customer PO 5521. Amount: 8750 incl. VAT.", "Invoice"),
    ("Invoice for web development work completed in Q1. Net 30 payment terms. Late fees apply after due date.", "Invoice"),
    ("Recurring monthly invoice for SaaS subscription. Auto-debit on the 1st. Billing period: April 2024.", "Invoice"),
    # --- Contract ---
    ("This Service Agreement is entered into between Party A and Party B. Term: 12 months. Governed by Belgian law.", "Contract"),
    ("Employment contract effective January 2025. The employee agrees to the following terms and conditions of employment.", "Contract"),
    ("Non-disclosure agreement between the undersigned parties. All confidential information shall not be disclosed to third parties.", "Contract"),
    ("This Software License Agreement grants the licensee a non-exclusive, non-transferable right to use the software.", "Contract"),
    ("Partnership agreement. Whereas the parties wish to enter into a joint venture for the purpose of developing a new product.", "Contract"),
    ("Consulting agreement. The consultant hereby agrees to provide services as described in Annex A. Fee: 850 EUR/day.", "Contract"),
    ("Lease agreement for commercial property at Rue de la Loi 12, Brussels. Monthly rent 3500 EUR. Duration 3 years.", "Contract"),
    # --- Email ---
    ("Hi John, hope you are doing well. I wanted to follow up on our last meeting about the project timeline.", "Email"),
    ("Dear team, please find attached the agenda for tomorrow's call. Looking forward to speaking with everyone.", "Email"),
    ("Thanks for your email. I will get back to you by end of week. Best regards, Sarah.", "Email"),
    ("From: manager@company.com. Subject: Team update. Hi everyone, quick note regarding Q2 planning and deadlines.", "Email"),
    ("Re: your inquiry. Please note our office will be closed next Monday. We will respond upon our return.", "Email"),
    ("Hi Maria, just checking in to see if you received the documents I sent last Friday. Let me know if you need anything.", "Email"),
    ("Good morning, I hope this email finds you well. I am reaching out regarding the open position in your Data team.", "Email"),
    # --- Financial Report ---
    ("Q3 2024 Financial Results. Revenue: 2.3M EUR, up 12% YoY. EBITDA margin improved to 18%. Net profit 340K.", "Financial Report"),
    ("Annual report 2023. Balance sheet total assets 15M. Shareholders equity 8M. Debt ratio 0.45. ROE 11%.", "Financial Report"),
    ("Monthly P&L statement. Operating income 450K. Cost of goods sold 280K. Gross margin 38%. Overheads flat.", "Financial Report"),
    ("Consolidated financial statements for fiscal year. Cash flow from operations: 1.2M positive. CapEx 340K.", "Financial Report"),
    ("Budget forecast Q1 2025. Projected revenue 900K. Headcount costs 320K. CapEx 80K. Net margin target 12%.", "Financial Report"),
    ("Half-year financial review. Revenue growth 8%. Operating expenses ratio down 2pp. Liquidity ratio 1.8.", "Financial Report"),
    # --- Legal Document ---
    ("Court ruling case number 2024/CR/182. The defendant is hereby ordered to pay damages of 50,000 EUR.", "Legal Document"),
    ("Power of attorney granted to the undersigned. The attorney-in-fact is authorized to sign on behalf of the principal.", "Legal Document"),
    ("Terms and conditions. By using this service you agree to be bound by these legally binding terms of use.", "Legal Document"),
    ("Statutory declaration made under oath. I the undersigned solemnly declare that the following statement is true.", "Legal Document"),
    ("Articles of incorporation of XYZ BV. Registered office Brussels. Share capital 18,500 EUR. Directors: two.", "Legal Document"),
    ("Cease and desist notice. You are hereby required to immediately stop the unauthorized use of our trademark.", "Legal Document"),
    # --- Technical Manual ---
    ("Installation guide. Step 1: extract the archive. Step 2: run setup.exe as administrator. Step 3: configure.", "Technical Manual"),
    ("API documentation. Endpoint: POST /v1/classify. Request body: JSON with text field. Returns 200 OK with label.", "Technical Manual"),
    ("User manual for DataPro software. Chapter 3: importing data. Supported formats: CSV, JSON, XML, Excel.", "Technical Manual"),
    ("Technical specification. System requirements: 8GB RAM, 4 CPU cores, Ubuntu 22.04 LTS, Python 3.10+.", "Technical Manual"),
    ("Operations runbook. Section 2: deployment procedure. Docker image: myapp:latest. Expose port 8080.", "Technical Manual"),
    ("Troubleshooting guide. Error code E404: service not found. Verify the endpoint URL and retry the request.", "Technical Manual"),
    ("Developer guide. Authentication: pass your API key in the Authorization header as Bearer token.", "Technical Manual"),
]


def _keyword_score(text: str) -> dict[str, float]:
    """Return a bonus score per category based on keyword matches."""
    text_lower = text.lower()
    scores = {cat: 0.0 for cat in CATEGORIES}
    for cat, patterns in KEYWORD_SIGNALS.items():
        for pattern in patterns:
            if re.search(pattern, text_lower):
                scores[cat] += 1.0
    total = sum(scores.values()) or 1
    return {cat: v / total for cat, v in scores.items()}


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=8000,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(max_iter=2000, C=5, class_weight="balanced")),
    ])


class DocumentClassifier:
    MODEL_PATH = Path(__file__).parent / "classifier.pkl"

    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self._load_or_train()

    def _load_or_train(self):
        if self.MODEL_PATH.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    with open(self.MODEL_PATH, "rb") as f:
                        self.pipeline = pickle.load(f)
            except InconsistentVersionWarning:
                self.train()
        else:
            self.train()

    def train(self):
        texts, labels = zip(*TRAINING_DATA)
        self.pipeline = build_pipeline()
        self.pipeline.fit(texts, labels)
        with open(self.MODEL_PATH, "wb") as f:
            pickle.dump(self.pipeline, f)

    def classify(self, text: str) -> dict:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        # ML probabilities
        ml_proba = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        # Keyword scores
        kw = _keyword_score(text)

        # Blend: 70% ML + 30% keywords
        blended = {}
        for i, cat in enumerate(classes):
            blended[cat] = 0.7 * ml_proba[i] + 0.3 * kw.get(cat, 0)

        # Normalise
        total = sum(blended.values())
        blended = {k: v / total for k, v in blended.items()}

        sorted_cats = sorted(blended.items(), key=lambda x: x[1], reverse=True)
        top_cat, top_score = sorted_cats[0]

        confidence_label = (
            "High" if top_score >= 0.55 else
            "Medium" if top_score >= 0.35 else
            "Low"
        )

        return {
            "label": top_cat,
            "confidence": round(top_score * 100, 1),
            "confidence_label": confidence_label,
            "color": CATEGORY_COLORS[top_cat],
            "scores": [
                {
                    "category": cat,
                    "score": round(score * 100, 1),
                    "color": CATEGORY_COLORS[cat],
                }
                for cat, score in sorted_cats
            ],
            "word_count": len(text.split()),
            "char_count": len(text),
        }


# Singleton
_classifier: Optional[DocumentClassifier] = None


def get_classifier() -> DocumentClassifier:
    global _classifier
    if _classifier is None:
        _classifier = DocumentClassifier()
    return _classifier
