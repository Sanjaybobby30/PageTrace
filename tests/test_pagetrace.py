"""Run with python -m unittest discover -v. No credentials or downloads needed."""
import io
import unittest
from unittest.mock import patch

import pypdfium2 as pdfium
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from evaluation.retrieval import evaluate
from pagetrace.app import app, sample
from pagetrace.reader import read, tesseract
from pagetrace.rotation import correct
from pagetrace.search import ask

Q = "How long can I borrow a camera?"


def fixture():
    buf = io.BytesIO()
    canvas = Canvas(buf, pagesize=(480, 620), invariant=1)
    canvas.setFont("Helvetica", 13)
    for i in range(10):
        canvas.drawString(38, 540-23*i, "Please bring the camera back within 48 hours of collection.")
    canvas.showPage()
    canvas.save()
    return buf.getvalue()


def scan():
    with pdfium.PdfDocument(fixture()) as doc:
        return doc[0].render(scale=2).to_pil().copy().rotate(-90, expand=True)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = TestClient(app)
        cls.pages = sample()["pages"]

    def test_static_files(self):
        for p in ["/", "/static/style.css", "/static/main.js", "/api/metrics"]:
            self.assertEqual(self.c.get(p).status_code, 200)

    def test_api_source(self):
        r = self.c.post("/api/ask", json={"question": Q, "pages": self.pages}).json()
        self.assertEqual(r["answer"]["page"], 3)
        self.assertIn("48 hours", r["answer"]["text"])
        self.assertIn(r["answer"]["text"], self.pages[2]["text"])

    def test_pdf(self):
        r = self.c.post("/api/read", files={"file": ("test.pdf", fixture(), "application/pdf")})
        self.assertEqual(r.status_code, 200)
        self.assertIn("48 hours", r.json()["pages"][0]["text"])

    def test_orientation(self):
        for i in range(4):
            img = scan().rotate(90 - 90*i, expand=True)
            self.assertEqual(correct(img)[1], 90*i)

    @unittest.skipUnless(tesseract(), "Tesseract not installed")
    def test_real_ocr(self):
        buf = io.BytesIO()
        scan().save(buf, format="PNG")
        result = read(buf.getvalue(), "test.png")[0]
        self.assertEqual(result["correction"], 90)
        self.assertIn("48 hours", result["text"])

    def test_unknown(self):
        self.assertIsNone(ask(self.pages, "What is the WiFi password?")["answer"])

    def test_bad_inputs(self):
        for f in ["a.zip", "x.pdf", "image.png"]:
            r = self.c.post("/api/read", files={"file": (f, b"unreadable")})
            self.assertEqual(r.status_code, 422)
        for msg in ["", "  ", "x"*401]:
            r = self.c.post("/api/ask", json={"question": msg, "pages": self.pages})
            self.assertEqual(r.status_code, 422)

    def test_mock_model_quote(self):
        with patch("pagetrace.search.local_answer", return_value={"source":0,"quote":"48 hours"}):
            data = ask(self.pages, Q, True)
            self.assertEqual(data["mode"], "local_llm")
            self.assertEqual(data["answer"]["text"], "48 hours")

    def test_mock_unsupported_outputs(self):
        for bad in [{"source": 0, "quote": "96 hours"}, {"source": 7,"quote":"48 hours"},
                    {"source": False, "quote":"48 hours"}, None]:
            with patch("pagetrace.search.local_answer", return_value=bad):
                data = ask(self.pages, Q, True)
                self.assertEqual(data["mode"], "search")
                self.assertTrue(data["note"])
                self.assertIn("48 hours", data["answer"]["text"])

    def test_mock_abstention(self):
        with patch("pagetrace.search.local_answer", return_value={"source":-1,"quote":""}):
            self.assertIsNone(ask(self.pages, Q, True)["answer"])

    def test_retrieval_reproduction(self):
        self.assertEqual(evaluate(), self.c.get("/api/metrics").json()["retrieval"])

