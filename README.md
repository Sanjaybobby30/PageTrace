# PageTrace

[Try PageTrace in your browser](https://sanjaybobby30.github.io/PageTrace/)

Select **Camera loans** in the sample to find the 48-hour loan limit on page 3, or choose **Open document** to read your own file. The browser edition loads PDF.js and Tesseract.js from this site. It runs search, English OCR and page orientation on the device. It does not send your document to a server. Use the local Python version for optional Ollama integration.

The browser implementation uses the trained orientation weights and the word and character TF-IDF scoring rules. The browser and Python versions can differ on real scans because they use different image resampling and text extraction libraries. For the browser edition, serve the docs folder over HTTP. The metrics below were measured with the Python implementation.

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

## How it works

1. **Read the file.** The FastAPI service uses PDFium for text PDFs. On pages without embedded text, it renders the page and runs the scan pipeline.
2. **Correct the orientation.** A small scikit-learn multilayer perceptron predicts 0°, 90°, 180° or 270° from horizontal and vertical ink profiles. The app averages scores for four rotated views and leaves uncertain scans unchanged. Tesseract then extracts English text.
3. **Search the evidence.** The index combines word and character TF-IDF cosine similarities and penalizes partial matches. Scores below 0.19 trigger a no-match message. A score measures lexical overlap, not probability.
4. **Verify the source.** Search returns a passage with its page number. In optional model mode, the service verifies that the returned quote is an exact substring of a retrieved passage. This check cannot establish whether the passage answers the question.

See [the model and evaluation notes](docs/evaluation.md) for failure cases and reproducibility details.

## Evaluation

The [retrieval benchmark](evaluation/retrieval_metrics.json) covers 24 answerable questions and 12 unsupported questions about a second fictional document. The correct passage ranked first for 23 of 24 answerable questions. After the similarity cutoff, 20 of 24 received the correct passage. The search withheld an answer for 8 of 12 unsupported questions.

The [rotation classifier](evaluation/rotation_metrics.json) trained on 1,200 synthetic images. The separate [stress test](evaluation/stress_metrics.json) contains 300 images from 75 new synthetic pages. These results measure document orientation and retrieval, not OCR accuracy or LLM factuality.

## Optional local model

If you already have [Ollama](https://ollama.com/) running with a downloaded local model, run `ollama list` and copy the exact model name. In PowerShell, set `$env:PAGETRACE_MODEL = "your-local-model-name"` before starting the server. Open **Settings** and enable local model selection. The server sends the question and up to three passages to the [local generation endpoint](https://docs.ollama.com/api/generate). The tests simulate LLM responses. Model quality has not been measured.

## API

The interactive [FastAPI docs](http://127.0.0.1:8000/docs) are available when the server is running.

| Route | Purpose |
| --- | --- |
| GET /api/sample | Load the four-page fictional handbook |
| POST /api/read | Upload a file as a multipart field named `file` |
| POST /api/ask | Submit JSON with `question`, `pages` and optional `use_llm` |
| GET /api/metrics | Read results from the saved evaluation runs |

```json
{
  "question": "When do download links expire?",
  "pages": [{"text": "Download links expire after seven days."}],
  "use_llm": false
}
```

## Reproduce

```bash
python -m unittest discover -v
python -m evaluation.train_rotation
python -m evaluation.stress
python -m evaluation.retrieval
```

The training command regenerates the neural network weights in `pagetrace/rotation.json`. The evaluation commands write the metric files shown in the app.

## Limits

This is an AI-assisted portfolio prototype for local use with trusted documents. It can miss answers, misread scans or show a related passage that does not answer the question. Check the original page. The optional model output must be copied from the cited passage or the application falls back to search.


Use English, single-column files up to 8 MB, 24 pages, six scanned pages and 100,000 extracted characters. Uploaded text is held in the browser and sent back to the local server on each query. The app does not keep a permanent document index. Keep the server on localhost and use non-sensitive documents. The prototype has no user accounts or production isolation.

