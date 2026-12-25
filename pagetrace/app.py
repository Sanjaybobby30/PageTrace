"""Stateless local API. The browser holds extracted text, never a server-side account."""
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .reader import read, tesseract, MAX_FILE, MAX_TEXT
from .search import ask

ROOT = Path(__file__).resolve().parent
FILES = ROOT.parent
app = FastAPI(title="PageTrace", version="1.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class Page(BaseModel):
    text: str = Field(max_length=MAX_TEXT)


class Query(BaseModel):
    pages: list[Page] = Field(min_length=1, max_length=24)
    question: str = Field(min_length=1, max_length=400)
    use_llm: bool = False


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/sample")
def sample():
    raw = (FILES / "fixtures" / "studio.txt").read_bytes()
    m = os.getenv("PAGETRACE_MODEL", "").strip()
    return {"pages": read(raw, "studio.txt"), "ocr": bool(tesseract()),
            "llm": bool(m and "cloud" not in m.lower())}


@app.get("/api/metrics")
def metrics():
    return {k: json.loads((FILES / "evaluation" / (k + "_metrics.json")).read_text())
            for k in ("rotation", "stress", "retrieval")}


@app.post("/api/read")
def extract(file: UploadFile = File(...), rotate: bool = Form(True)):
    raw = file.file.read(MAX_FILE + 1)
    try:
        return {"pages": read(raw, file.filename or "", rotate)}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/ask")
def query(payload: Query):
    if sum(len(p.text) for p in payload.pages) > MAX_TEXT:
        raise HTTPException(422, "Too much text.")
    try:
        return ask([p.model_dump() for p in payload.pages], payload.question, payload.use_llm)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
