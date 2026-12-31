# HailoRT is only linked against. The host has to have the same version installed.
FROM rust:1-trixie AS hailort
RUN apt-get update && apt-get install -y --no-install-recommends cmake libudev-dev libusb-1.0-0-dev && rm -rf /var/lib/apt/lists/*
RUN git clone --quiet --depth 1 --branch v5.5.0 https://github.com/hailo-ai/hailort /hailort-source \
 && test "$(git -C /hailort-source rev-parse HEAD)" = e7727f7482477e448f4c93b33dc62f9e5a30c3e7
RUN cmake -S /hailort-source -B /hailort-build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /hailort-build --target libhailort --parallel "$(nproc)" \
 && mkdir -p /hailort/lib && cp -r /hailort-source/hailort/libhailort/include /hailort/include \
 && find /hailort-build -name 'libhailort.so*' -exec cp -P {} /hailort/lib/ \;

FROM hailort AS server
WORKDIR /server
COPY server .
ENV CXXFLAGS=-I/hailort/include LD_LIBRARY_PATH=/hailort/lib
ENV RUSTFLAGS="-L /hailort/lib -C link-arg=-Wl,--allow-shlib-undefined"
RUN cargo test --release --locked && cargo build --release --locked
# The executable contains these crates, and their licences require the notices.
RUN ./collect_licences.sh /licenses && cp /hailort-source/hailort/LICENSE /licenses/hailort

# The host's libhailort needs these libraries. It is not here because it has to match the host's driver.
FROM debian:trixie-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends libcap2 libgcc-s1 libstdc++6 libudev1 libusb-1.0-0 \
 && rm -rf /var/lib/apt/lists/*
# The prompt and the scoring follow Laya's code.
COPY benchmarks/laya-0.7.1/LICENSE /licenses/laya-0.7.1
COPY --from=server /server/target/release/laya /usr/local/bin/laya
COPY --from=server /licenses /licenses
ENTRYPOINT ["/usr/local/bin/laya"]
