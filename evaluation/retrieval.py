"""Compare retrieval methods on a document withheld from demo development."""
import json
from pathlib import Path
from pagetrace.reader import read
from pagetrace.search import Index, WORD_WEIGHT, MIN_SCORE

HERE = Path(__file__).parent


def evaluate():
    pages = read((HERE.parent / "fixtures/garden.txt").read_bytes(), "garden.txt")
    idx = Index(pages)
    pairs = json.loads((HERE / "questions.json").read_text())
    result = {}
    for label, weight in [("words", 1.), ("hybrid", WORD_WEIGHT)]:
        positive = negative = hits = returned = abstained = top3 = 0
        misses = []
        for q, page, key in pairs:
            ranked = idx.rank(q, weight)
            match = bool(ranked and ranked[0].score >= MIN_SCORE)
            if page:
                positive += 1
                def relevant(h):
                    return h.page == page and key.lower() in h.text.lower()
                correct = bool(ranked and relevant(ranked[0]))
                top3 += int(any(relevant(h) for h in ranked))
                hits += int(correct)
                returned += int(correct and match)
                passed = correct and match
            else:
                negative += 1
                abstained += int(not match)
                passed = not match
            if not passed:
                misses.append({"question": q, "target_page": page or None,
                               "returned": ranked[0].text if match else None})
        result[label] = dict(answerable=positive, unsupported=negative, top1=hits, top3=top3,
                             correct_after_threshold=returned, abstentions_on_unsupported=abstained,
                             failures=misses)
    return result


if __name__ == "__main__":
    out = json.dumps(evaluate(), indent=2)
    (HERE / "retrieval_metrics.json").write_text(out + "\n", encoding="utf-8")
    print(out)
