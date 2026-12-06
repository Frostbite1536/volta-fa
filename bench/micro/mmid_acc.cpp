// Accuracy of MUL_MAT_ID with Q8_0 experts on a backend against a double-precision reference computed on the host
// from the dequantized weights and the FP32 activations.
// Build: g++ -O2 -fopenmp -I $LLAMA/ggml/include -o mmid_acc mmid_acc.cpp -L $LLAMA/build/bin -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin
// Run:   ./mmid_acc <N rows> <K> <tokens> <broadcast 0|1> <act kind 0|1|2> [backend=CUDA0]
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage\n"); return 1; }
    const int N = atoi(argv[1]), K = atoi(argv[2]), T = atoi(argv[3]), bc = atoi(argv[4]), kind = atoi(argv[5]);
    const char * bname = argc > 6 ? argv[6] : "CUDA0";
    const int E = 256, U = 8;

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name(bname, nullptr);
    if (!backend) { fprintf(stderr, "no backend %s\n", bname); return 1; }

    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, K, N, E);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, bc ? 1 : U, T);
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 1; }

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    // weights: normal with a per-row scale, quantized to Q8_0; wf = what the quantized weights mean
    const size_t nw = size_t(K)*N*E;
    std::vector<float> w(nw);
    for (int64_t r = 0; r < int64_t(N)*E; ++r) {
        const float s = 0.02f*std::exp(nd(rng)*0.5f);
        for (int k = 0; k < K; ++k) w[r*K + k] = s*nd(rng);
    }
    std::vector<char> wq(ggml_nbytes(as));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, w.data(), wq.data(), 0, int64_t(N)*E, K, nullptr);
    std::vector<float> wf(nw);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(wq.data(), wf.data(), nw);
    ggml_backend_tensor_set(as, wq.data(), 0, wq.size());

    // activations: 0 normal, 1 heavy tails (a few values per column 30x larger), 2 normal with a per-column scale of 1e-3..1e3
    const int nc = bc ? 1 : U;
    std::vector<float> x(size_t(K)*nc*T);
    for (int64_t c = 0; c < int64_t(nc)*T; ++c) {
        const float cs = kind == 2 ? std::pow(10.0f, 6.0f*ud(rng) - 3.0f) : 1.0f;
        for (int k = 0; k < K; ++k) {
            float v = nd(rng);
            if (kind == 1 && ud(rng) < 0.005f) v *= 30.0f;
            x[c*K + k] = cs*v;
        }
    }
    ggml_backend_tensor_set(b, x.data(), 0, x.size()*sizeof(float));

    // ids: 8 distinct experts per token, skewed (some experts get many tokens)
    std::vector<int32_t> id(size_t(U)*T);
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < U; ++u) {
            int e;
            bool dup;
            do {
                const float r = ud(rng);
                e = std::min(E - 1, int(E*r*r*r));
                dup = false;
                for (int v = 0; v < u; ++v) dup |= id[t*U + v] == e;
            } while (dup);
            id[t*U + u] = e;
        }
    }
    ggml_backend_tensor_set(ids, id.data(), 0, id.size()*sizeof(int32_t));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }
    std::vector<float> y(size_t(N)*U*T);
    ggml_backend_tensor_get(out, y.data(), 0, y.size()*sizeof(float));

    double se = 0.0, sr = 0.0, worst = 0.0;
    #pragma omp parallel for reduction(+:se,sr) reduction(max:worst)
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < U; ++u) {
            const float * xc = x.data() + (int64_t(t)*nc + (bc ? 0 : u))*K;
            const float * we = wf.data() + int64_t(id[t*U + u])*N*K;
            double cse = 0.0, csr = 0.0;
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(we[int64_t(r)*K + k])*double(xc[k]);
                const double d = double(y[(int64_t(t)*U + u)*N + r]) - acc;
                cse += d*d; csr += acc*acc;
            }
            se += cse; sr += csr;
            worst = std::max(worst, cse/csr);
        }
    }
    printf("%s N=%d K=%d tokens=%d broadcast=%d acts=%d: NMSE %.3e, worst column NMSE %.3e\n", bname, N, K, T, bc, kind, se/sr, worst);
    return 0;
}
