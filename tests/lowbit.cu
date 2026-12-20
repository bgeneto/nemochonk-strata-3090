#include "nc_kernels.cuh"
#include "nc_dense_lowbit_sm86.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::nemochonk;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template <class T> class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* ptr = nullptr;
};

static float sign(int index, int basis) {
    return __builtin_parity(unsigned(index & basis)) ? -1.f : 1.f;
}

template <int Bits> static bool verify(cublasHandle_t handle, int width, int outputs = 32) {
    constexpr int max_rows = 5;
    const int weights_count = outputs * width;
    std::vector<__nv_bfloat16> weights(weights_count), input(max_rows * width);
    std::vector<float> expected(max_rows * outputs), got(max_rows * outputs);
    // A Walsh basis vector per group exercises the Q4 rotation with exact
    // representable coefficients. Different input bases exercise cancellation.
    for (int row = 0; row < outputs; ++row) {
        for (int k = 0; k < width; ++k) {
            weights[row * width + k] = __float2bfloat16(sign(k % 64, (row + k / 64) % 64) * .125f);
        }
    }
    for (int row = 0; row < max_rows; ++row) {
        for (int k = 0; k < width; ++k) {
            input[row * width + k] = __float2bfloat16(sign(k % 64, (row + k / 64) % 64) * .5f);
        }
        for (int out = 0; out < outputs; ++out) {
            for (int k = 0; k < width; ++k) {
                expected[row * outputs + out] += __bfloat162float(input[row * width + k]) *
                    __bfloat162float(weights[out * width + k]);
            }
        }
    }

    DeviceBuffer<__nv_bfloat16> weight_dev(weights_count), input_dev(input.size()), scratch(weights_count);
    DeviceBuffer<int8_t> payload(weights_count * Bits / 8), activations(4 * width * 9 / 8);
    DeviceBuffer<__half> scales(weights_count / 32);
    DeviceBuffer<float> result(expected.size());
    check(cudaMemcpy(weight_dev.ptr, weights.data(), weights.size() * sizeof(weights[0]), cudaMemcpyHostToDevice));
    check(cudaMemcpy(input_dev.ptr, input.data(), input.size() * sizeof(input[0]), cudaMemcpyHostToDevice));
    sm86::nc_dense_pack_sm86(weight_dev.ptr,
        sm86::dense::Packed<Bits>::from(payload.ptr, scales.ptr, weights_count), weights_count, 0);
    check(cudaGetLastError());

    NcLinearWeight linear{};
    linear.K = width;
    linear.N = outputs;
    linear.bits = Bits;
    linear.q8 = payload.ptr;
    linear.scale = scales.ptr;
    linear.act = activations.ptr;
    float max_error = 0.f;
    for (int rows = 1; rows <= max_rows; ++rows) {
        nc_linear_f32(handle, input_dev.ptr, linear, result.ptr, rows, scratch.ptr, 0);
        check(cudaGetLastError());
        check(cudaMemcpy(got.data(), result.ptr, rows * outputs * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows * outputs; ++i) {
            if (!std::isfinite(got[i])) return false;
            max_error = std::fmax(max_error, std::abs(got[i] - expected[i]));
        }
    }
    // Scales are rounded to FP16 during packing, even in this exact fixture.
    const bool ok = max_error <= width * .00005f;
    std::printf("%s Q%d K=%d M=1..5 max abs error %.6f\n", ok ? "PASS" : "FAIL", Bits, width, max_error);
    if ((outputs == 3072 || outputs == 49152) && ok) {
        constexpr int iterations = 200;
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        for (int rows : {1, 4, 5}) {
            for (int i = 0; i < 20; ++i) {
                nc_linear_f32(handle, input_dev.ptr, linear, result.ptr, rows, scratch.ptr, 0);
            }
            check(cudaEventRecord(start));
            for (int i = 0; i < iterations; ++i) {
                nc_linear_f32(handle, input_dev.ptr, linear, result.ptr, rows, scratch.ptr, 0);
            }
            check(cudaGetLastError());
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed, start, end));
            std::printf("Q%d N=%d K=%d M=%d %.2f us per linear\n", Bits, outputs, width, rows,
                        elapsed * 1000.f / iterations);
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
    }
    return ok;
}

int main() {
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return EXIT_FAILURE;
    bool ok = true;
    for (const int width : {384, 1536, 3072, 4096, 12288}) {
        ok &= verify<4>(handle, width);
        ok &= verify<6>(handle, width);
    }
    ok &= verify<4>(handle, 3072, 3072);
    ok &= verify<6>(handle, 3072, 3072);
    ok &= verify<4>(handle, 3072, 49152);
    cublasDestroy(handle);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
