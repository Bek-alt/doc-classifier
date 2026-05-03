"""
Test suite for the Document Classifier.
Run with: python -m pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from model.classifier import DocumentClassifier, get_classifier

@pytest.fixture(scope="module")
def clf():
    return DocumentClassifier()


class TestClassification:
    def test_invoice(self, clf):
        text = "Invoice #INV-2024-001. Bill to Acme Corp. Amount due 4500 EUR VAT included. Payment due 30 days."
        result = clf.classify(text)
        assert result["label"] == "Invoice"
        assert result["confidence"] > 20

    def test_contract(self, clf):
        text = "This Service Agreement is entered into between the parties. Governed by Belgian law. Term 12 months."
        result = clf.classify(text)
        assert result["label"] == "Contract"

    def test_email(self, clf):
        text = "Hi Sarah, hope you are doing well. Following up on our meeting. Best regards, Tom."
        result = clf.classify(text)
        assert result["label"] == "Email"

    def test_financial_report(self, clf):
        text = "Q3 results. Revenue 2.3M EUR up 12% YoY. EBITDA margin 18%. Net profit 340K."
        result = clf.classify(text)
        assert result["label"] == "Financial Report"

    def test_legal_document(self, clf):
        text = "Court ruling 2024/CR/182. The defendant is hereby ordered to pay damages of 50000 EUR."
        result = clf.classify(text)
        assert result["label"] == "Legal Document"

    def test_technical_manual(self, clf):
        text = "Installation guide. Step 1 extract archive. Step 2 run docker container. Step 3 configure port."
        result = clf.classify(text)
        assert result["label"] == "Technical Manual"


class TestResultStructure:
    def test_result_keys(self, clf):
        result = clf.classify("Invoice #001 amount due 500 EUR payment 30 days VAT included.")
        assert "label" in result
        assert "confidence" in result
        assert "confidence_label" in result
        assert "scores" in result
        assert "word_count" in result
        assert "char_count" in result

    def test_scores_sum(self, clf):
        result = clf.classify("This is a short email. Hi there, regards.")
        total = sum(s["score"] for s in result["scores"])
        assert abs(total - 100) < 1  # scores sum to ~100%

    def test_confidence_label(self, clf):
        result = clf.classify("Invoice #INV-2024 amount due 4500 EUR VAT payment 30 days IBAN transfer billing.")
        assert result["confidence_label"] in ("High", "Medium", "Low")

    def test_empty_text_raises(self, clf):
        with pytest.raises(ValueError):
            clf.classify("   ")

    def test_word_count(self, clf):
        text = "Hello world this is a test document with ten words here"
        result = clf.classify(text)
        assert result["word_count"] == len(text.split())


class TestSingleton:
    def test_singleton(self):
        a = get_classifier()
        b = get_classifier()
        assert a is b
