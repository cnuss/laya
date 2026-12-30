# The image contains Hailo's licensed compiler: do not push it to a registry.
FROM --platform=linux/amd64 python:3.12-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends graphviz libgraphviz-dev libgl1 && rm -rf /var/lib/apt/lists/*
COPY hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl /tmp/
RUN pip install --no-cache-dir /tmp/hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl && rm /tmp/*.whl
WORKDIR /work
