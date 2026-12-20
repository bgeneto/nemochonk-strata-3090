FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake g++ git ninja-build && rm -rf /var/lib/apt/lists/*

ARG BUILD_JOBS=1
WORKDIR /src
COPY patches/ /patches/
RUN git init && \
    git fetch --depth 1 https://github.com/alesha-pro/Strata.git 5876228bdf55d9b6a699731255db049396f0d8ea && \
    git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = 5876228bdf55d9b6a699731255db049396f0d8ea && \
    for patch in /patches/*.patch; do git apply --check "$patch" && git apply "$patch" || exit 1; done
RUN cmake -G Ninja -S engine/src/nemochonk -B /build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 && \
    cmake --build /build --parallel "$BUILD_JOBS" --target strata-nemochonk nc_unit_test
COPY tests/lowbit.cu /tests/lowbit.cu
COPY tests/mmap_check.cpp /tests/mmap_check.cpp
RUN nvcc -std=c++17 -O3 -arch=sm_86 -Iengine/src/nemochonk -Iengine/include -Iengine \
    /tests/lowbit.cu /build/libnemochonk_core.a -lcublas -Xcompiler -pthread -o /build/lowbit_test && \
    g++ -std=c++20 -O2 -Iengine/src/nemochonk /tests/mmap_check.cpp -o /build/mmap_check

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66
COPY --from=build /build/strata-nemochonk /build/nc_unit_test /build/lowbit_test /build/mmap_check /usr/local/bin/
ENTRYPOINT ["strata-nemochonk"]
