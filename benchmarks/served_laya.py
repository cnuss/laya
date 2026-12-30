# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["laya==0.7.1", "datasets"]
# ///
"""Runs the ten tasks of Laya's own benchmark on a server and on the original Laya.

    uv run served_laya.py http://localhost:8080 [CASES_PER_TASK]
"""
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

server_url = sys.argv[1]
os.environ["BENCH_N"] = sys.argv[2] if len(sys.argv) > 2 else "400"
sys.path.insert(0, str(Path(__file__).parent / "laya-0.7.1/research/scripts"))

import bench_apps
import laya
import torch
from bench_local import score_cases, softmax_t, temp_for

SERVED_TOKENS = 256


def original_probabilities(original_laya, cases, tokens):
    """One list for each case, or None if its question does not fit into the tokens."""
    original_laya.cfg["max_len"] = tokens
    logits, questions, _, _ = score_cases(original_laya, cases)
    return [None if case_logits is None else softmax_t(case_logits, temp_for(original_laya, type, options)).tolist()
            for case_logits, (_, _, type, options) in zip(logits, questions)]


def served_probabilities(state, questions):
    """The probabilities in the order of the options, or None if the server refuses the question."""
    request = urllib.request.Request(f"{server_url}/v1/systemone", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"state": state, "questions": questions}).encode())
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            [answer] = json.load(response)["answers"].values()
    except urllib.error.HTTPError as error:
        if error.code != 422:
            raise
        return None
    if answer["type"] == "noul":
        return [1 - answer["noul"], answer["noul"]]
    [question] = questions.values()
    return [answer["probabilities"][label] for label in question["criteria"]]


def chosen_option(probabilities):
    return probabilities.index(max(probabilities))


def accuracy(probabilities_of_cases, right_options):
    if None in probabilities_of_cases:
        return "refused"
    right = sum(chosen_option(probabilities) == right_option
                for probabilities, right_option in zip(probabilities_of_cases, right_options))
    return f"{right / len(right_options):.3f}"


bench_apps.build()
original_laya = laya.Agent("convaiinnovations/laya", device="mps" if torch.backends.mps.is_available() else "cpu",
                           revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5")
original_laya.model.eval()
original_tokens = original_laya.cfg["max_len"]
row = "{:26} {:>9} {:>9} {:>9} {:>12} {:>11} {:>8} {:>7}"
print(row.format("accuracy", "original", f"at {SERVED_TOKENS}", "served", "same answer", "difference", "largest", "ms"))
for task, suite in bench_apps.SUITES.items():
    cases, right_options = suite["cases"], suite["gold"]
    original = original_probabilities(original_laya, cases, original_tokens)
    original_at_served_tokens = original_probabilities(original_laya, cases, SERVED_TOKENS)
    served, milliseconds = [], []
    for state, questions in cases:
        start = time.perf_counter()
        served.append(served_probabilities(state, questions))
        milliseconds.append((time.perf_counter() - start) * 1000)
    answered = [pair for pair in zip(original_at_served_tokens, served) if None not in pair]
    differences = [max(abs(a - b) for a, b in zip(*pair)) for pair in answered] or [float("nan")]
    same_answers = sum(chosen_option(a) == chosen_option(b) for a, b in answered)
    print(row.format(task, accuracy(original, right_options), accuracy(original_at_served_tokens, right_options),
                     accuracy(served, right_options), f"{same_answers}/{len(answered)}",
                     f"{statistics.median(differences):.3f}", f"{max(differences):.3f}",
                     f"{statistics.median(milliseconds):.0f}"), flush=True)
