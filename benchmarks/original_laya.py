# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["laya==0.7.1", "pyarrow"]
# ///
"""Scores the original Laya on the public decisions.

    uv run original_laya.py mps|cpu ag_news|typed_decisions
"""
import statistics
import sys
import time
from collections import Counter

import laya

from community_decisions import ag_news, chosen_label, typed_decisions

PUBLISHED_ACCURACY = {"ag_news": 0.950, "typed_decisions": 0.362}
device, benchmark = sys.argv[1:]
cases = ag_news("test", 400) if benchmark == "ag_news" else typed_decisions("test")
agent = laya.Agent("convaiinnovations/laya", device=device, revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5")
agent.predict(cases[0].state, cases[0].questions)  # warm-up, not timed
right, total, seconds = Counter(), Counter(), []
for case in cases:
    start = time.perf_counter()
    answers = agent.predict(case.state, case.questions)["answers"]
    seconds.append(time.perf_counter() - start)
    for id, answer in answers.items():
        total[answer["type"]] += 1
        right[answer["type"]] += chosen_label(answer) == case.right_labels[id]
print(f"{benchmark} on {device}: {right.total()}/{total.total()} right = {right.total() / total.total():.3f}, "
      f"published {PUBLISHED_ACCURACY[benchmark]:.3f}; "
      f"median {statistics.median(seconds) * 1000:.0f} ms for {total.total() // len(cases)} question(s)")
print({type: f"{right[type] / total[type]:.3f} of {total[type]}" for type in total})
