# PageTrace

Search an English PDF, text file or scan. PageTrace shows a matching passage and its page number so you can read the evidence in context.

The default mode runs locally with Python. A neural network detects page rotation before Tesseract OCR runs. A word and character TF-IDF index ranks passages. An optional Ollama integration asks a local large language model to select a verbatim quote.

## Quick start

On Windows, extract the project, install Python 3.11 or 3.12 and double-click **run_windows.bat**. Open [the workspace](http://127.0.0.1:8000) after the server starts. No API key or model download is needed for the sample.

On Linux or macOS, run these commands from the project directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn pagetrace.app:app --host 127.0.0.1 --port 8000
```

Use the sample handbook and ask **How long can I borrow a camera?** Page 3 says 48 hours. Click the citation to inspect it. Try **What is the WiFi password?** to see how the app handles a weak match.

Install Tesseract with English language data for image input. Set `TESSERACT_CMD` to the executable path if your system cannot find it. No OCR installation is required for text-based PDFs.

## Evaluation

The [retrieval benchmark](evaluation/retrieval_metrics.json) covers 24 answerable questions and 12 unsupported questions about a second fictional document. The correct passage ranked first for 23 of 24 answerable questions. After the similarity cutoff, 20 of 24 received the correct passage. The search withheld an answer for 8 of 12 unsupported questions.

The [rotation classifier](evaluation/rotation_metrics.json) trained on 1,200 synthetic images. The separate [stress test](evaluation/stress_metrics.json) contains 300 images from 75 new synthetic pages. These results measure document orientation and retrieval, not OCR accuracy or LLM factuality.

## Reproduce

```bash
python -m evaluation.train_rotation
python -m evaluation.stress
python -m evaluation.retrieval
```

The first command regenerates the neural network weights in `pagetrace/rotation.json`. The evaluation commands write the metric files shown in the app.

## Limits

This is an AI-assisted portfolio prototype for local use with trusted documents. It can miss answers, misread scans or show a related passage that does not answer the question. Check the original page. The optional model output must be copied from the cited passage or the application falls back to search.

