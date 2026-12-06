// Throughput of mma.sync.m8n8k4 (FP32 accumulate) on Volta: independent accumulator chains per warp x warps per SM.
// Build: nvcc -O3 -arch=sm_70 --compiler-bindir=/usr/bin/g++-13 -o hmma hmma.cu     Run: ./hmma
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdint>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static __device__ __forceinline__ void mma(float (&D)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// NACC independent accumulators, each gets one mma per iteration
template <int NACC>
__global__ void bench(const uint32_t * in, float * out, const int iters) {
    float D[NACC][8] = {};
    uint32_t a0 = in[threadIdx.x], a1 = in[threadIdx.x + 32];
    uint32_t b[NACC][2];
#pragma unroll
    for (int c = 0; c < NACC; ++c) {
        b[c][0] = in[64 + threadIdx.x + c];
        b[c][1] = in[96 + threadIdx.x + c];
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < NACC; ++c) {
            mma(D[c], a0, a1, b[c][0], b[c][1]);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < NACC; ++c) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s += D[c][e];
        }
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = s;
    }
}

template <int NACC>
static void run(const uint32_t * in, float * out, const int warps_per_sm, const int blocks_per_sm) {
    const int nsm = 80;
    const int total = 1 << 24; // mma per warp
    const int iters = total / NACC;
    const int threads = 32*warps_per_sm/blocks_per_sm;
    for (int rep = 0; rep < 2; ++rep) {
        cudaDeviceSynchronize();
        const double t0 = now();
        bench<NACC><<<nsm*blocks_per_sm, threads>>>(in, out, iters);
        cudaDeviceSynchronize();
        const double t = now() - t0;
        if (rep == 1) {
            const double n = double(iters)*NACC*warps_per_sm*nsm; // mma instructions
            printf("chains %d, warps/SM %2d (%d blocks): %.3f s, %.1f G mma/s = %.1f T MAC/s, %.2f mma per SM-cycle at 1.38 GHz\n",
                NACC, warps_per_sm, blocks_per_sm, t, n/t/1e9, n*1024/t/1e12, n/t/nsm/1.38e9);
        }
    }
}

int main() {
    uint32_t * in; float * out;
    cudaMalloc(&in, 256*4); cudaMalloc(&out, 80*64*4);
    cudaMemset(in, 0x3c, 256*4); // halves 0x3c3c: about 1.06
    for (int w : {1, 2, 4, 8, 16, 32}) {
        run<1>(in, out, w, 1);
        run<2>(in, out, w, 1);
        run<4>(in, out, w, 1);
        run<8>(in, out, w, 1);
    }
    return 0;
}
