# What the tests measure

## Orientation classification

The task is to estimate clockwise page rotation before OCR. The model uses projection profiles of grayscale page images. It measures changes in ink density and the shape of text lines. The deployed weights are plain JSON and the inference code uses NumPy.

The generator renders fictional English paragraphs with random margins, fonts, line spacing and font sizes. It varies blur, skew and noise. A page and its three rotated copies always stay in the same split.

| Split | Different pages | Images | Role |
| --- | ---: | ---: | --- |
| Training | 300 | 1,200 | Fit the scaler and neural network |
| Validation | 60 | 240 | Compare one and two hidden layers |
| Test | 60 | 240 | Check performance on other fonts and vocabulary |
| Stress test | 75 | 300 | Apply extra blur, noise and skew |

The one-layer model tied the deeper candidate on validation, so the app uses the smaller model. A classifier that always predicts upright gets 25% accuracy on these balanced splits. The trained model classified 240/240 test rotations and 300/300 stress-test rotations correctly in this run. See the [test results](../evaluation/rotation_metrics.json) and [stress results](../evaluation/stress_metrics.json) for confusion matrices. Counts include four versions of each page. They are correlated observations.

All examples use the same synthetic page generator. This makes the benchmark easier than diverse phone scans. Multi-column documents, handwriting, receipts, tables, mixed text and photographs, and non-English pages still need separate evaluation. An orientation result says nothing about character recognition quality. The OCR integration test checks for one phrase on a rotated fixture.

## Passage retrieval

The demo uses the studio handbook. The benchmark uses a separate [fictional garden guide](../fixtures/garden.txt) with [36 labelled questions](../evaluation/questions.json). An answerable question counts as a hit only if the passage has the expected page and text fragment. The evaluation does not call a language model.

| Measure | Words alone | Words and characters |
| --- | ---: | ---: |
| Correct passage ranked first | 23/24 | 23/24 |
| Correct passage among first three | 24/24 | 24/24 |
| Correct passage returned after cutoff | 20/24 | 20/24 |
| Unsupported questions with no answer | 10/12 | 8/12 |

The hybrid method gave more false matches on unsupported questions. For example, asking who designed the greenhouse returned a passage about its water supply. A short heading can also outrank the sentence below it. The full [error log](../evaluation/retrieval_metrics.json) records these cases. The results do not support a general accuracy claim. The next experiment would use separate validation documents to tune the cutoff and test noisy OCR queries.

## Optional model checks

The model sees a numbered set of passages and a question. It must return a source index and a verbatim quote, or explicitly abstain. Tests use mocked responses for a valid quote, a bad source index, a fabricated quote and abstention. The system falls back to search on errors. An exact quote may still be incomplete or irrelevant. Test a real model separately before relying on generated responses.

## Run locally

From the repository root, run `python -m unittest discover -v`. Install Tesseract with English data to include the OCR test. The reference environment used Python 3.12 and Tesseract 5.5. Different PDF renderers, fonts and library versions can change the generated image features. See the [README](../README.md) for training and evaluation commands.

