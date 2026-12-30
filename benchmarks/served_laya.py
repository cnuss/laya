# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["laya==0.7.1", "pyarrow"]
# ///
"""Scores a server on AG News and compares each answer with the original Laya's.

    uv run served_laya.py http://localhost:8080 [CASES]
"""
import json
import statistics
import sys
import time
import urllib.request

import laya
import torch

from community_decisions import ag_news

server_url = sys.argv[1]
cases = ag_news("test", int(sys.argv[2]) if len(sys.argv) > 2 else 400)
original_laya = laya.Agent("convaiinnovations/laya", device="mps" if torch.backends.mps.is_available() else "cpu",
                           revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5")


def served_result(case):
    request = urllib.request.Request(f"{server_url}/v1/systemone", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"state": case.state, "questions": case.questions}).encode())
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


same_choice, served_right, original_right, probability_differences, seconds = 0, 0, 0, [], []
for case in cases:
    original = original_laya.predict(case.state, case.questions)
    start = time.perf_counter()
    served = served_result(case)
    seconds.append(time.perf_counter() - start)
    if served["usage"]["input_tokens"] != original["usage"]["input_tokens"] and not served["usage"]["truncated"]:
        raise SystemExit(f"different prompts: {served['usage']} and {original['usage']}")
    original_answer, served_answer = original["answers"]["topic"], served["answers"]["topic"]
    probability_differences.append(max(abs(probability - served_answer["probabilities"][topic])
                                       for topic, probability in original_answer["probabilities"].items()))
    same_choice += original_answer["choice"] == served_answer["choice"]
    original_right += original_answer["choice"] == case.right_labels["topic"]
    served_right += served_answer["choice"] == case.right_labels["topic"]
print(f"AG News accuracy: served {served_right / len(cases):.3f}, original {original_right / len(cases):.3f}; "
      f"same choice {same_choice}/{len(cases)}")
print(f"probability difference: median {statistics.median(probability_differences):.3f}, "
      f"largest {max(probability_differences):.3f}; median time {statistics.median(seconds) * 1000:.0f} ms")
