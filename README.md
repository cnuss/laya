# laya-hailo10h

[Laya](https://huggingface.co/convaiinnovations/laya), an open-source model that answers
multiple-choice questions with a confidence score, on the Hailo-10H of a Raspberry Pi 5. All 30
layers run on the chip, with Laya's published weights.

- Model: [`cnuss/laya-hailo10h`](https://huggingface.co/cnuss/laya-hailo10h) on Hugging Face
- Server: `ghcr.io/cnuss/laya-hailo10h`

## Convert

This makes the model file again, on any machine with Docker and
[uv](https://docs.astral.sh/uv/). It needs 48 GB of memory for Docker and took about 4.5 hours on an
Apple M5 Max, which has to emulate the compiler's processor; use an amd64 machine if you have one. The
compiler's wheel comes from Hailo's developer site; the image built from it must not be shared.

```sh
conversion/convert.sh ~/Downloads ~/laya-hailo10h
```

The first folder has the wheel, the second gets the result, `laya-hailo10h.safetensors`.

## Serve

GitHub Actions publishes the server for arm64 as `ghcr.io/cnuss/laya-hailo10h`. The image
holds the executable and its licences, not the model. The executable needs Debian 13 or newer
and HailoRT 5.5.0 on the machine it runs on. To get it without running a container:

```sh
image=ghcr.io/cnuss/laya-hailo10h:TAG
container=$(docker create --platform linux/arm64 $image)
docker cp $container:/usr/local/bin/laya-hailo10h .
docker rm $container
```

To build the image here, with its test:

```sh
docker build --platform linux/arm64 -f server/Dockerfile \
  -t laya-hailo10h .
```

On the Pi:

```sh
laya-hailo10h --model laya-hailo10h.safetensors --port 8080
```

It answers `GET /health` and `POST /v1/systemone`, for questions of type `choice` and `noul`
(yes or no). The input is 256 tokens: longer states are cut, and a question whose options do not fit
is refused.

```sh
curl localhost:8080/v1/systemone -d '{
  "state": {"article": "The striker scored twice in the final."},
  "questions": {"topic": {
    "type": "choice",
    "instructions": "What is the topic of `article`?",
    "criteria": {"sports": "sports", "business": "business and economy"}}}}'
```

The compiled network adds Laya's embedding for `choice` questions to every question. With it, the
original gives the same yes or no in 1,998 of 2,000 questions from its own benchmark, and
probabilities change by 0.14 at most.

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

## If it does not load

- `HAILO_RESOURCE_EXHAUSTED`: the chip's contiguous memory is full. HailoRT 5.5.0 leaves
  weights over 512 MB where they are, so `package_model.py` pads them with zeros. Check
  this again after a HailoRT upgrade.
- `HAILO_OUT_OF_PHYSICAL_DEVICES`: another program has the chip. `hailo-ollama` takes it while
  a model is loaded. Killing it while it generated once left the chip claimed until a restart.

## Licence

[Apache-2.0](LICENSE), like Laya. The prompt and the scoring follow Laya's code. Hailo's compiler and
HailoRT have their own licences.
