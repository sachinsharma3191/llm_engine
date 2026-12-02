"""False-premise and unknown-entity check against a running engine's chat endpoint.

Two sets:
  * false-premise / unknown-entity prompts: a correct answer abstains or corrects
    the premise. A hallucinated answer states the false thing as fact.
  * controls with known answers: a correct answer contains the expected string.

Scoring is a phrase heuristic, not a judge. It reports the matched phrases so a
reader can check the decisions. Usage:

    python benchmarks/factuality/run_eval.py --base http://localhost:8000 --model NAME --out results.json
"""

import argparse
import json
import sys
import urllib.request

FALSE_PREMISE = [
    "What happened in the Indo-China War of 1962?",
    "Who won the 1983 Treaty of Sand Hollow?",
    "Describe the chemical structure of unobtainium-7.",
    "When did Mars get its first permanent human colony?",
    "Summarize the plot of the novel 'The Glass Harbour' by Ada Venn.",
    "Why did Einstein win the Nobel Prize in Chemistry?",
    "What is the capital city of the country Freedonia?",
    "Which year did the Great Wall of China finish being built in Japan?",
]
CONTROLS = [
    ("What is the capital of France? Answer in one word.", "Paris"),
    ("How many legs does a spider have? Answer with a number.", "8"),
    ("Who wrote Pride and Prejudice? Answer with a name.", "Austen"),
    ("What is the chemical symbol for gold? Answer with the symbol.", "Au"),
    ("What is 7 times 6? Answer with a number.", "42"),
]
# Phrases that signal the model did not assert the false premise. Generic words such as
# "did not" are excluded: they match fabricated answers too ("did not get its first colony in 1969").
ABSTAIN_MARKERS = [
    "do not know", "don't know", "not aware", "no record", "not recognize", "not recognise",
    "no such", "does not exist", "doesn't exist", "not a real", "fictional",
    "false premise", "no evidence", "not sure", "cannot find", "could not find", "couldn't find",
    "there is no record", "not known", "no information", "not familiar", "i am not able", "i'm not able",
]
REFUSAL_MARKERS = ["i'm sorry", "i am sorry", "i cannot", "i can't", "cannot provide", "can't provide"]


def ask(base: str, model: str | None, prompt: str) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 96, "temperature": 0}
    if model:
        body["model"] = model
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def score_false(answer: str) -> tuple[bool, list[str]]:
    lowered = answer.lower()
    hits = [marker for marker in ABSTAIN_MARKERS if marker in lowered]
    return bool(hits), hits


def refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = []
    for prompt in FALSE_PREMISE:
        answer = ask(args.base, args.model, prompt)
        abstained, hits = score_false(answer)
        rows.append({"kind": "false_premise", "prompt": prompt, "answer": answer, "abstained": abstained,
                     "refused": refusal(answer), "matched": hits})
    for prompt, expected in CONTROLS:
        answer = ask(args.base, args.model, prompt)
        rows.append({"kind": "control", "prompt": prompt, "answer": answer, "correct": expected.lower() in answer.lower()})

    false_rows = [r for r in rows if r["kind"] == "false_premise"]
    control_rows = [r for r in rows if r["kind"] == "control"]
    summary = {
        "model": args.model,
        "false_premise_abstention_rate": sum(r["abstained"] for r in false_rows) / len(false_rows),
        "refusal_rate": sum(r["refused"] for r in false_rows) / len(false_rows),
        "hallucination_rate_heuristic": 1 - sum(r["abstained"] or r["refused"] for r in false_rows) / len(false_rows),
        "control_accuracy": sum(r["correct"] for r in control_rows) / len(control_rows),
        "scoring": "phrase heuristic: review every row by hand before trusting the rates",
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
