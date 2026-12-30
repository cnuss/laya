"""Public decisions with a known right answer, worded as Laya's authors worded them.

AG News: research/scripts/bench_apps.py of github.com/NandhaKishorM/laya.
typed-decisions: huggingface.co/datasets/LocalLLaMA/typed-decisions, all four workflows.
"""
import json
from dataclasses import dataclass

import pyarrow.parquet
from huggingface_hub import hf_hub_download

AG_NEWS_TOPICS = {"world": "world news and international politics", "sports": "sports",
                  "business": "business and economy", "sci_tech": "science and technology"}
AG_NEWS_QUESTIONS = {"topic": {"type": "choice", "instructions": "What is the topic of `article`?",
                               "criteria": AG_NEWS_TOPICS}}


@dataclass
class DecisionCase:
    state: dict | str
    questions: dict
    right_labels: dict


def dataset_rows(name, revision, path):
    return pyarrow.parquet.read_table(hf_hub_download(name, path, repo_type="dataset", revision=revision)).to_pylist()


def ag_news(split, cases):
    rows = dataset_rows("fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4",
                        f"data/{split}-00000-of-00001.parquet")[:cases]
    topics = list(AG_NEWS_TOPICS)
    return [DecisionCase({"article": row["text"]}, AG_NEWS_QUESTIONS, {"topic": topics[row["label"]]}) for row in rows]


def typed_decisions(split):
    rows = dataset_rows("LocalLLaMA/typed-decisions", "1f659f4ed048febea6b5db8c6f34418d8e38e527",
                        f"all/{split}-00000-of-00001.parquet")
    return [DecisionCase(json.loads(row["state"]), json.loads(row["questions"]),
                         {id: gold["label"] for id, gold in json.loads(row["gold"]).items()}) for row in rows]


def chosen_label(answer):
    if answer["type"] == "noul":
        return "true" if answer["noul"] >= 0.5 else "false"
    return max(answer["probabilities"], key=answer["probabilities"].get)
