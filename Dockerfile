FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS toolchain

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake g++ git ninja-build python3 python3-venv && rm -rf /var/lib/apt/lists/*

FROM toolchain AS upstream-server
WORKDIR /strata
RUN git init && \
    git sparse-checkout set terminal engine/include engine/src/nemochonk engine/src/quant \
        engine/src/spec engine/src/artifact engine/src/platform engine/src/image/vae \
        engine/third_party/zstd-dec engine/third_party/stb && \
    git fetch --depth 1 https://github.com/Niko1221/Strata.git 1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2 && \
    git checkout --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = 1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2
RUN python3 -m venv /opt/strata-python && \
    /opt/strata-python/bin/pip install --no-cache-dir -r terminal/requirements.txt jsonschema==4.26.0

FROM toolchain AS build

ARG BUILD_JOBS=1
WORKDIR /src
COPY patches/ /patches/
RUN git init && \
    git fetch --depth 1 https://github.com/alesha-pro/Strata.git 5876228bdf55d9b6a699731255db049396f0d8ea && \
    git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = 5876228bdf55d9b6a699731255db049396f0d8ea && \
    for patch in /patches/*.patch; do git apply --check "$patch" && git apply "$patch" || exit 1; done
COPY --from=upstream-server /strata/engine/src/nemochonk/nc_gguf.hpp /src/engine/src/nemochonk/nc_vision_gguf.hpp
COPY --from=upstream-server /strata/engine/src/nemochonk/nc_mmproj.hpp /src/engine/src/nemochonk/nc_mmproj.hpp
RUN sed -i 's/#include "nc_gguf.hpp"/#include "nc_vision_gguf.hpp"/' engine/src/nemochonk/nc_mmproj.hpp && \
    sed -i 's/namespace strata::nemochonk/namespace strata::nemochonk::vision/g' \
        engine/src/nemochonk/nc_mmproj.hpp engine/src/nemochonk/nc_vision_gguf.hpp
RUN cmake -G Ninja -S engine/src/nemochonk -B /build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 && \
    cmake --build /build --parallel "$BUILD_JOBS" --target strata-nemochonk nc_unit_test
COPY tests/lowbit.cu /tests/lowbit.cu
COPY tests/mmap_check.cpp /tests/mmap_check.cpp
RUN nvcc -std=c++17 -O3 -arch=sm_86 -Iengine/src/nemochonk -Iengine/include -Iengine \
    /tests/lowbit.cu /build/libnemochonk_core.a -lcublas -Xcompiler -pthread -o /build/lowbit_test && \
    g++ -std=c++20 -O2 -Iengine/src/nemochonk /tests/mmap_check.cpp -o /build/mmap_check

FROM toolchain AS build-ncx

ARG BUILD_JOBS=1
WORKDIR /ncx-src
COPY --from=upstream-server /strata/. /ncx-src/
COPY --from=build /src/engine/src/nemochonk/nc_dense_lowbit_sm86.cuh /ncx-src/engine/src/nemochonk/ncx/nc_dense_lowbit_sm86.cuh
COPY --from=build /src/engine/src/nemochonk/nc_q8_smallk_sm86.cuh /ncx-src/engine/src/nemochonk/ncx/nc_q8_smallk_sm86.cuh
COPY patches-ncx/ /patches-ncx/
RUN for patch in /patches-ncx/*.patch; do git apply --check "$patch" && git apply "$patch" || exit 1; done
RUN cmake -G Ninja -S engine/src/nemochonk -B /build-ncx \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DNCX_FLEET_RPATH=OFF && \
    cmake --build /build-ncx --parallel "$BUILD_JOBS" --target ncx

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl python3 && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/strata-nemochonk /build/nc_unit_test /build/lowbit_test /build/mmap_check /usr/local/bin/
COPY --from=build-ncx /build-ncx/ncx /usr/local/bin/strata-nemochonk-ncx
RUN ln -sf /usr/local/bin/strata-nemochonk-ncx /usr/local/bin/strata-ncx
COPY --from=upstream-server /opt/strata-python /opt/strata-python
COPY --from=upstream-server /strata/terminal /opt/strata/terminal
COPY --from=upstream-server /strata/LICENSE /opt/strata/LICENSE
COPY scripts/stage-compact-strata.sh scripts/stage-model.sh /opt/nemochonk/scripts/
COPY docker/stage.sh /opt/nemochonk/stage.sh
COPY docker/serve.py /opt/nemochonk/serve.py
RUN chmod +x /opt/nemochonk/stage.sh /opt/nemochonk/scripts/*.sh
ENTRYPOINT ["/opt/strata-python/bin/python", "/opt/nemochonk/serve.py"]
