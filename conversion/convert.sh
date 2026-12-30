#!/bin/sh
# Converts Laya into the file the server reads, on a machine with Docker and uv.
#
#     ./convert.sh FOLDER_WITH_COMPILER_WHEEL OUTPUT_FOLDER
#
# Docker needs 48 GB of memory. Run it again after a failure: it continues with the stage that failed.
set -eu
wheel_folder=$(cd "$1" && pwd)
mkdir -p "$2"
output_folder=$(cd "$2" && pwd)
cd "$(dirname "$0")"

compiler_image=hailo-dataflow-compiler:5.5.0
docker build --platform linux/amd64 -t $compiler_image -f Dockerfile "$wheel_folder"

gpu_option=
if docker info --format '{{json .Runtimes}}' | grep -q nvidia; then
  gpu_option="--gpus all"
fi

run_stage() {
  stage=$1
  shift
  if [ -e "$output_folder/$stage.done" ]; then
    echo "$stage: done before"
    return
  fi
  echo "$stage: started $(date +%T)"
  "$@"
  touch "$output_folder/$stage.done"
  echo "$stage: finished $(date +%T)"
}

run_stage export uv run export_laya.py "$output_folder"
for compiler_stage in parse quantize finish_quantizing compile; do
  # shellcheck disable=SC2086
  run_stage $compiler_stage docker run --rm --platform linux/amd64 --network none $gpu_option -w /tmp \
    -v "$output_folder:/work" -v "$PWD:/conversion:ro" \
    $compiler_image python /conversion/compile_encoder.py /work $compiler_stage
done
run_stage package uv run package_model.py "$output_folder" "$output_folder/encoder.hef" \
  "$output_folder/laya-hailo10h.safetensors"
echo "$output_folder/laya-hailo10h.safetensors"
