# Laya's own benchmark

Unchanged files from [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) 0.7.1, commit
`ea0e4d3c9a319372534542f9f66cae4b3a1a23c9`, Apache-2.0 ([LICENSE](LICENSE)). Only this README is ours.

| File | What it is |
|---|---|
| `research/scripts/bench_apps.py` | Accuracy on ten public tasks: AG News, emotion, Banking77, support tickets, spam, phishing, jailbreaks, toxicity, passage relevance and model routing |
| `research/scripts/bench_local.py` | typed-decisions and the 51-language test; `bench_apps.py` imports its scoring |
| `research/results/app_benchmark_results.json` | Published results of `bench_apps.py`. `english` is `convaiinnovations/laya` |
| `research/results/t4_colab_benchmark.json` | Published results of typed-decisions and more. `laya` is `convaiinnovations/laya` |

To run it on the original:

```sh
mkdir -p ~/laya_models
uvx --from huggingface_hub hf download convaiinnovations/laya \
  --revision ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5 \
  --exclude "multilingual/*" --exclude "typed-decisions/*" --local-dir ~/laya_models/laya
uv run --no-project --python 3.12 --with laya==0.7.1 --with datasets --with pandas \
  python research/scripts/bench_apps.py
```

It writes `research/app_benchmark_results.json`, which git ignores. After the English model it
looks for two other checkpoints and stops with an error if they are missing; the English results are
saved by then.
