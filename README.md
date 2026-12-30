# laya-hailo10h

[Laya](https://huggingface.co/convaiinnovations/laya), an open-source model that answers
multiple-choice questions with a confidence score, on the Hailo-10H of a Raspberry Pi 5. All 30
layers run on the chip, with Laya's published weights.

- Model: [`cnuss/laya-hailo10h`](https://huggingface.co/cnuss/laya-hailo10h) on Hugging Face
- Server: `ghcr.io/cnuss/laya-hailo10h`

## Convert

This makes the model file again. It needs 48 GB of memory for Docker and took about 4.5 hours on
an Apple M5 Max. The compiler's wheel comes from
Hailo's developer site; the image built from it must not be shared.

```sh
cd conversion
export LAYA_FOLDER=~/laya-hailo10h
uv run export_laya.py $LAYA_FOLDER

docker build --platform linux/amd64 -t hailo-dataflow-compiler:5.5.0 \
  -f Dockerfile ~/Downloads
for stage in parse quantize finish_quantizing compile; do
  docker run --rm --platform linux/amd64 --network none -w /tmp \
    -v $LAYA_FOLDER:/work -v $PWD:/conversion:ro \
    hailo-dataflow-compiler:5.5.0 \
    python /conversion/compile_encoder.py /work $stage || break
done

uv run package_model.py $LAYA_FOLDER $LAYA_FOLDER/encoder.hef \
  $LAYA_FOLDER/laya-hailo10h.safetensors
```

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

It answers `GET /health` and `POST /v1/systemone`, for questions of type `choice`. The input is
256 tokens; longer states are cut.

```sh
curl localhost:8080/v1/systemone -d '{
  "state": {"article": "The striker scored twice in the final."},
  "questions": {"topic": {
    "type": "choice",
    "instructions": "What is the topic of `article`?",
    "criteria": {"sports": "sports", "business": "business and economy"}}}}'
```

## Compare with the original

```sh
cd benchmarks
uv run original_laya.py mps ag_news
ssh -N -L 8080:127.0.0.1:8080 pi@raspberrypi.local &
uv run served_laya.py http://localhost:8080
```

This prints the accuracy of both on AG News. Hailo's licence forbids publishing benchmarks, so the
results are not here.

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
