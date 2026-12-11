// Núcleo del códec: convolución 1D como GEMM implícito (sin im2col), f32.
//
//   y[b, co, o] = bias[co] + res[b, co, o] + Σ_j Σ_ci W[fase][j][ci][co] · snake(x[b, ci, n + j·dil − pad])
//   con o = n·ostride + fase + ooff.
//
// Convolución normal: una fase, ostride 1, ooff 0. Convolución transpuesta (stride s, núcleo 2s): s fases; la fase r
// escribe las salidas o ≡ r − pad_t (mód s) y cada una suma solo 2 tomas (entradas n−1 y n), así que es una convolución
// de 2 tomas con sus propios pesos (los prepara codec.rs). Snake (x + sin²(αx)/α, por canal de entrada) se aplica al
// cargar la entrada; sesgo y residual, al escribir. Pesos en [fase][K][Cin][Cout]: la carga es contigua en co.
//
// Tiles: BM canales de salida × BN posiciones, BK canales de entrada por vuelta, 256 hilos (16 × 16), cada hilo
// TM × TN resultados en posiciones intercaladas (sin conflictos de banco en la memoria compartida).

#define NT 256

template <int BM, int BN, int BK>
__device__ __forceinline__ void conv_gemm(const float* __restrict__ x, const float* __restrict__ wt,
                                          const float* __restrict__ bias, const float* __restrict__ res,
                                          float* __restrict__ y, const float* __restrict__ alfa,
                                          const float* __restrict__ inv, int P, int Cin, int Lin, int Cout, int Nout,
                                          int K, int dil, int pad, int Lout, int ostride, int ooff, long long wps,
                                          int S, float* __restrict__ part, int B) {
    constexpr int TM = BM / 16, TN = BN / 16;
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];
    // z = (bb · P + fase) · S + parte: con S > 1 (split-K) cada parte suma un tramo de (toma, canal) y escribe en `part`
    const int sp = blockIdx.z % S, fase = (blockIdx.z / S) % P, bb = blockIdx.z / S / P;
    const int nci = (Cin + BK - 1) / BK, total = K * nci, por = (total + S - 1) / S;
    const int it0 = sp * por, it1 = min(total, it0 + por);
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const float* xb = x + (size_t)bb * Cin * Lin;
    const float* w = wt + (size_t)fase * wps;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

    for (int it = it0; it < it1; it++) {
        const int j = it / nci, c0 = (it % nci) * BK;
        const int desp = j * dil - pad;
        {
            for (int i = threadIdx.x; i < BK * BM; i += NT) {
                int kk = i / BM, mm = i % BM, co = m0 + mm, ci = c0 + kk;
                As[kk][mm] = (co < Cout && ci < Cin) ? w[((size_t)j * Cin + ci) * Cout + co] : 0.f;
            }
            for (int i = threadIdx.x; i < BK * BN; i += NT) {
                int kk = i / BN, nn = i % BN, ci = c0 + kk, n = n0 + nn, q = n + desp;
                float v = 0.f;
                if (ci < Cin && n < Nout && q >= 0 && q < Lin) {
                    v = xb[(size_t)ci * Lin + q];
                    if (alfa) {
                        float s = sinf(alfa[ci] * v);
                        v += s * s * inv[ci];
                    }
                }
                Bs[kk][nn] = v;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < BK; kk++) {
                float a[TM], b[TN];
#pragma unroll
                for (int i = 0; i < TM; i++) a[i] = As[kk][ty + 16 * i];
#pragma unroll
                for (int jj = 0; jj < TN; jj++) b[jj] = Bs[kk][tx + 16 * jj];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int jj = 0; jj < TN; jj++) acc[i][jj] = fmaf(a[i], b[jj], acc[i][jj]);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; i++) {
        int co = m0 + ty + 16 * i;
        if (co >= Cout) continue;
        float bi = bias ? bias[co] : 0.f;
#pragma unroll
        for (int jj = 0; jj < TN; jj++) {
            int n = n0 + tx + 16 * jj;
            if (n >= Nout) continue;
            int o = n * ostride + fase + ooff;
            if (o < 0 || o >= Lout) continue;
            size_t idx = ((size_t)bb * Cout + co) * Lout + o;
            if (S > 1) {  // parcial: sesgo y residual los pone la reducción
                part[(size_t)sp * B * Cout * Lout + idx] = acc[i][jj];
                continue;
            }
            float v = acc[i][jj] + bi;
            if (res) v += res[idx];
            y[idx] = v;
        }
    }
}

#define FIRMA                                                                                                         \
    (const float* x, const float* wt, const float* bias, const float* res, float* y, const float* alfa,               \
     const float* inv, int P, int Cin, int Lin, int Cout, int Nout, int K, int dil, int pad, int Lout, int ostride,   \
     int ooff, long long wps, int S, float* part, int B)
#define ARGS x, wt, bias, res, y, alfa, inv, P, Cin, Lin, Cout, Nout, K, dil, pad, Lout, ostride, ooff, wps, S, part, B

// muchos canales de salida, pocas posiciones / pocos canales, muchas posiciones
extern "C" __global__ void __launch_bounds__(NT) conv_64x64 FIRMA { conv_gemm<64, 64, 16>(ARGS); }
extern "C" __global__ void __launch_bounds__(NT) conv_32x128 FIRMA { conv_gemm<32, 128, 16>(ARGS); }

// Suma de las partes del split-K en orden fijo (determinista) + sesgo + residual.
extern "C" __global__ void reducir(const float* part, const float* bias, const float* res, float* y, int S, int n,
                                   int Cout, int Lout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bias ? bias[(i / Lout) % Cout] : 0.f;
    for (int s = 0; s < S; s++) v += part[(size_t)s * n + i];
    if (res) v += res[i];
    y[i] = v;
}
