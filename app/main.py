"""
Document Classifier API — FastAPI backend.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from model.classifier import get_classifier

app = FastAPI(title="Document Classifier API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TextRequest(BaseModel):
    text: str


@app.on_event("startup")
async def startup():
    """Pre-load classifier at startup."""
    get_classifier()


@app.get("/")
def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"status": "Document Classifier API running", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model": "loaded"}


@app.post("/classify/text")
def classify_text(req: TextRequest):
    if len(req.text.strip()) < 10:
        raise HTTPException(400, "Text too short — provide at least 10 characters.")
    t0 = time.time()
    result = get_classifier().classify(req.text)
    result["latency_ms"] = round((time.time() - t0) * 1000, 1)
    return result


@app.post("/classify/file")
async def classify_file(file: UploadFile = File(...)):
    allowed = {".txt", ".md", ".csv"}
    ext = Path(file.filename).suffix.lower()

    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use: .txt, .md, .csv")

    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    if len(text.strip()) < 10:
        raise HTTPException(400, "File content too short.")

    t0 = time.time()
    result = get_classifier().classify(text)
    result["filename"] = file.filename
    result["latency_ms"] = round((time.time() - t0) * 1000, 1)
    return result


@app.get("/categories")
def list_categories():
    from model.classifier import CATEGORIES, CATEGORY_COLORS
    return [
        {"name": cat, "color": CATEGORY_COLORS[cat]}
        for cat in CATEGORIES
    ]
