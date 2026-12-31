# laya

A server for [Laya](https://huggingface.co/convaiinnovations/laya), an open-source model that answers
multiple-choice and yes/no questions with a confidence score. It is one executable, and `--model`
decides where the model runs:

| `--model` | Runs on |
|---|---|
| The folder of [`cnuss/laya`](https://huggingface.co/cnuss/laya), the original weights | The GPU of a Mac with Apple silicon; on Linux, the CPU |
| The file of [`cnuss/laya-hailo10h`](https://huggingface.co/cnuss/laya-hailo10h), compiled | The Hailo-10H of a Raspberry Pi 5, all 30 layers |

## Serve

On a Mac, with the archive `laya-macos-arm64.tar.gz` of a release:

```sh
uvx --from huggingface_hub hf download cnuss/laya --local-dir model
laya/laya --model model --port 8080
```

On the Pi, with Debian 13 or newer and HailoRT 5.5.0:

```sh
image=ghcr.io/cnuss/laya:TAG
container=$(docker create --platform linux/arm64 $image)
docker cp $container:/usr/local/bin/laya .
docker rm $container
./laya --model laya-hailo10h.safetensors --port 8080
```

The Linux image also runs as a container. It does not have HailoRT, because that has to match the host's
driver: mount the host's `libhailort.so` where the loader finds it, and pass the Hailo device in.

The image also has a `darwin/arm64` platform, with the executable of the archive, for tools that take
Mac programs from a registry. Docker cannot run it.

Neither the archive nor the image holds a model. To build them here:

```sh
cargo build --release --manifest-path server/Cargo.toml
docker build --platform linux/arm64 -f server/Dockerfile -t laya .
```

The server answers `GET /health` and `POST /v1/systemone`, for questions of type `choice` and `noul`
(yes or no):

```sh
curl localhost:8080/v1/systemone -d '{
  "state": {"article": "The striker scored twice in the final."},
  "questions": {"topic": {
    "type": "choice",
    "instructions": "What is the topic of `article`?",
    "criteria": {"sports": "sports", "business": "business and economy"}}}}'
```

The original weights read 512 tokens, the length they were trained with. `--tokens` sets another limit, up to
8192. A long input takes much more memory, and text that has nothing to do with the question draws the answer
to itself, so keep the state short. The compiled model reads 256. Longer
states are cut, and a question whose options do not fit is refused.

The compiled network adds Laya's embedding for `choice` questions to every question. With it, the
original gives the same yes or no in 1,998 of 2,000 questions from its own benchmark, and
probabilities change by 0.14 at most.

## Label

`http://localhost:8080` shows the last requests, for you to give the right answers. The server keeps
500 of them, or as many as `--max-history` says, with 0 for none. When it is full, requests that you
have not answered go first.

They are also on disk, in `~/Library/Caches/laya` on a Mac and `~/.cache/laya` on Linux, or in
`--history-folder`. The server continues with them after a restart. Each day (UTC) has its own files.
The server only adds lines to them and never deletes one:

- `history-2026-12-30.jsonl` has every question of every request, and again after each label you give.
- `labeled-2026-12-30.jsonl` has the questions that you or an LLM label.

An answer goes into the files of the day you give it. `cat history-*.jsonl` puts all days in order.
You can move old files away while the server is stopped, but keep those since the last new request:
the next `id` follows from them.

If an `id` and `question_id` are there more than once, the last line of the newest file is the valid
one. A `label` of null means that you took the answer back. `label_history` has all answers that
the question was given, oldest first, each with its time and `labeled_by`, which is `person` or `llm`.
The files have everything that was sent to the server, as plain text.

A request can have a `link`, a web address where you can read more. The page shows it; the model does not
read it.

A download has a line of JSON for each question: its state, Laya's answer, your `label`, and
`option_states`, what the scorer read for each option. That is all it takes to train the scorer again.

There is no login, so the page only opens on the machine of the server. From another machine, use a
tunnel: `ssh -L 8080:localhost:8080 HOST`.

### Let an LLM label

The server has the page's functions as tools at `http://localhost:8080/mcp`, by the
[Model Context Protocol](https://modelcontextprotocol.io/specification/2026-07-28), version 2026-07-28.
Older clients cannot use it. For Claude Code:

```sh
claude mcp add --transport http laya \
  http://localhost:8080/mcp
```

- `get_labeled_requests` has earlier labels, as examples.
- `get_unlabeled_requests` has what is left to label, without Laya's answers, which an LLM would tend to
  repeat.
- `set_labels` adds labels. As on the page, each one is added to the files, and the newest one counts,
  whoever gave it.

The LLM reads what was sent to the server. If it does not run on your own machines, that goes to its
provider. Like the page, the tools only answer on the machine of the server, or through the tunnel.

## Memory

Laya itself remembers nothing. With `--memory 1`, the server looks for a similar request that has a
label and gives that label to the model, next to the new state. It works from the next request on,
without training. It is off by default.

- `--memory N` is how many past answers a question gets, at most. The most similar go first.
- `--memory-similarity 0.5` is how much of their words two states have to have in common, from 0 to 1.

The model largely repeats the answers that it is given, so a wrong one does harm. A past request only
counts if the model, without memory, also saw it in the same way as the new one. This keeps "the build
failed" and "the build succeeded" apart. Past answers that do not fit into the model's input are left
out. A question with past answers takes a second run of the model.

A request can have a `"partition"`, such as `"github"`, or several `"partitions"`, such as
`["github", "work"]`. You choose the names; the server does not interpret them. The request then only
gets past answers from requests that have at least one of these names. A request without any only gets
those from others without. The history has them in `partitions`.

An answer that had memory has a `memory` field with the `id`, `label` and `similarity` of each past
answer. A request can have its own `"memory": N`, for example 0 to compare. The history has both
answers, in `answer` and `answer_with_memory`; `option_states` are those without memory.

A request with `"history": false` is answered but not kept, for tests.

## Convert for the Hailo-10H

This makes the model file again, on any machine with Docker and
[uv](https://docs.astral.sh/uv/). It needs 48 GB of memory for Docker and took about 4.5 hours on an
Apple M5 Max, which has to emulate the compiler's processor; use an amd64 machine if you have one. The
compiler's wheel comes from Hailo's developer site; the image built from it must not be shared.

```sh
hailo10h/convert.sh ~/Downloads ~/laya-hailo10h
```

The first folder has the wheel, the second gets the result, `laya-hailo10h.safetensors`.

## Compare with the original

```sh
cd benchmarks
ssh -N -L 8080:127.0.0.1:8080 pi@raspberrypi.local &
uv run served_laya.py http://localhost:8080
```

This runs the ten tasks of Laya's own benchmark on both, 400 questions each.
Hailo's licence forbids publishing benchmarks, so the results are not here.

Laya's own benchmark, with its published results, is in
[`benchmarks/laya-0.7.1`](benchmarks/laya-0.7.1/README.md).

## If the compiled model does not load

- `HAILO_RESOURCE_EXHAUSTED`: the chip's contiguous memory is full. HailoRT 5.5.0 leaves
  weights over 512 MB where they are, so `package_model.py` pads them with zeros. Check
  this again after a HailoRT upgrade.
- `HAILO_OUT_OF_PHYSICAL_DEVICES`: another program has the chip. `hailo-ollama` takes it while
  a model is loaded. Killing it while it generated once left the chip claimed until a restart.

## Licence

[Apache-2.0](LICENSE), like Laya. The prompt and the scoring follow Laya's code. Hailo's compiler and
HailoRT have their own licences.
