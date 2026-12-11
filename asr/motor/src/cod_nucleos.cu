// Kernels del camino rápido del codificador (bloques Conformer). Se compilan a PTX al compilar el motor (build.rs).
// Las multiplicaciones van por cuBLAS; aquí va todo lo demás, fundido: RMSNorm con el sesgo pendiente del residual,
// SwiGLU con sesgos, cabezas Q/K/V (norma + RoPE + reordenar), softmax con máscara, GLU + máscara, depthwise +
// BatchNorm + SiLU. Los redondeos a bf16 están donde los pone candle (y transformers); el residual va en f32.
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;
typedef __nv_bfloat16 bf16;
typedef unsigned int u32;

#define H 1280      // oculto
#define NH 8        // cabezas
#define DC 160      // dimensión por cabeza
#define KC 9        // núcleo de la depthwise

__device__ __forceinline__ float f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return f(b(x)); }

__device__ float suma_bloque(float v) {
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    if (w == 0) {
        v = (l < nw) ? s[l] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (l == 0) s[0] = v;
    }
    __syncthreads();
    v = s[0];
    __syncthreads();
    return v;
}

__device__ float max_bloque(float v) {
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) s[w] = v;
    __syncthreads();
    if (w == 0) {
        v = (l < nw) ? s[l] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (l == 0) s[0] = v;
    }
    __syncthreads();
    v = s[0];
    __syncthreads();
    return v;
}

extern "C" {

// Una fila por bloque (320 hilos × 4): x += c·sesgo (si hay sesgo pendiente) y out = bf16(x·inv·w).
// Con out == nullptr solo suma el sesgo.
__global__ void rms_res(float* x, const bf16* sesgo, float c, const bf16* w, bf16* out, float eps) {
    float* r = x + (size_t)blockIdx.x * H;
    float v[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int j = threadIdx.x + i * 320;
        v[i] = r[j];
        if (sesgo) {
            v[i] = v[i] + c * f(sesgo[j]);
            r[j] = v[i];
        }
        ss += v[i] * v[i];
    }
    if (!out) return;
    float inv = rsqrtf(suma_bloque(ss) / H + eps);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int j = threadIdx.x + i * 320;
        out[(size_t)blockIdx.x * H + j] = b(v[i] * inv * f(w[j]));
    }
}

// SwiGLU con sesgo: gu (n, 2I) = [gate | up] sin sesgo → out (n, I) = silu(gate + bg) · (up + bu), como candle en bf16.
__global__ void swiglu(const bf16* gu, const bf16* bg, const bf16* bu, bf16* out, int I, size_t total) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
        size_t n = e / I;
        int i = e % I;
        float g = rb(f(gu[n * 2 * I + i]) + f(bg[i]));
        float u = rb(f(gu[n * 2 * I + I + i]) + f(bu[i]));
        float s = rb(g / (1.f + expf(-g)));
        out[e] = b(s * u);
    }
}

// qkv (n, 3·1280) → q, k (b, 8, T, 160) bf16 con RMSNorm por cabeza y RoPE (mitades, como candle en bf16);
// v (b, 8, T, 160) en f32. Rejilla (n, 24): parte = y / 8 (0 q, 1 k, 2 v), cabeza = y % 8. 160 hilos.
__global__ void cabezas(const bf16* qkv, const bf16* qn, const bf16* kn, const bf16* cosb, const bf16* sinb,
                        bf16* q, bf16* k, float* v, int T, int Tp, float eps) {
    __shared__ float y[DC];
    size_t n = blockIdx.x;
    int parte = blockIdx.y / NH, h = blockIdx.y % NH, i = threadIdx.x;
    int bt = n / T, t = n % T;
    float val = f(qkv[n * 3 * H + parte * H + h * DC + i]);
    size_t dst = (((size_t)bt * NH + h) * Tp + t) * DC + i;
    if (parte == 2) {
        v[dst] = val;
        return;
    }
    const bf16* w = parte == 0 ? qn : kn;
    float inv = rsqrtf(suma_bloque(val * val) / DC + eps);
    y[i] = rb(val * inv * f(w[i]));
    __syncthreads();
    int m = i % (DC / 2);
    float c = f(cosb[t * (DC / 2) + m]), s = f(sinb[t * (DC / 2) + m]);
    float o = i < DC / 2 ? rb(rb(y[i] * c) - rb(y[i + DC / 2] * s)) : rb(rb(y[i] * c) + rb(y[i - DC / 2] * s));
    (parte == 0 ? q : k)[dst] = b(o);
}

// Softmax en f32 sobre cada fila de S (b, 8, T, T), con las claves de relleno (≥ largos[b]) en cero. Rejilla (T, 8, b).
__global__ void softmax_mascara(float* S, const u32* largos, int T) {
    int tq = blockIdx.x, h = blockIdx.y, bt = blockIdx.z;
    float* r = S + (((size_t)bt * NH + h) * T + tq) * T;
    int L = largos[bt];
    float m = -INFINITY;
    for (int j = threadIdx.x; j < L; j += blockDim.x) m = fmaxf(m, r[j]);
    m = max_bloque(m);
    float z = 0.f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) z += expf(r[j] - m);
    z = suma_bloque(z);
    float iz = 1.f / z;
    for (int j = threadIdx.x; j < T; j += blockDim.x) r[j] = j < L ? expf(r[j] - m) * iz : 0.f;
}

__global__ void a_bf16(const float* x, bf16* y, size_t total) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x)
        y[e] = b(x[e]);
}

// GLU: y (n, 2560) sin sesgo → out (n, 1280) = (a + ba)·sigmoid(g + bg), en cero en los marcos de relleno.
__global__ void glu(const bf16* y, const bf16* b1, const u32* largos, int T, bf16* out, size_t total) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
        size_t n = e / H;
        int c = e % H;
        int bt = n / T, t = n % T;
        float a = rb(f(y[n * 2 * H + c]) + f(b1[c]));
        float g = rb(f(y[n * 2 * H + H + c]) + f(b1[H + c]));
        float sg = rb(1.f / (1.f + expf(-g)));
        float v = rb(a * sg);
        out[e] = b(t < (int)largos[bt] ? v : 0.f);
    }
}

// Depthwise k = 9 a lo largo del tiempo (relleno «same» con ceros) en la disposición (b, T, 1280), + sesgo → bf16,
// BatchNorm plegada (x·escala + corr) → bf16, SiLU → bf16. Suma en f32 en el mismo orden que el camino de candle.
__global__ void depthwise(const bf16* y, const float* w, const float* sesgo, const float* escala, const float* corr,
                          int T, bf16* out, size_t total) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
        size_t n = e / H;
        int c = e % H;
        int t = n % T;
        size_t base = n - t;  // primera fila de este audio
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < KC; j++) {
            int s = t + j - KC / 2;
            float xv = (s >= 0 && s < T) ? f(y[(base + s) * H + c]) : 0.f;
            float p = __fmul_rn(xv, w[c * KC + j]);
            acc = j == 0 ? p : __fadd_rn(acc, p);
        }
        float v = rb(__fadd_rn(acc, sesgo[c]));
        v = rb(__fadd_rn(__fmul_rn(v, escala[c]), corr[c]));
        out[e] = b(v / (1.f + expf(-v)));
    }
}

// Atención flash del codificador: sin escribir S. Bloque = 64 consultas (4 warps × 16) de una (fila, cabeza); recorre
// las claves de a 32. S = Q·Kᵀ con núcleos tensoriales bf16 (acumula en f32), softmax «en línea» en f32, O += P·V con
// núcleos tensoriales TF32 (P con 10 bits de mantisa; V viene de bf16, exacto). Q, K (b, 8, Tp, 160) bf16 y V f32,
// con Tp múltiplo de 64 y relleno en cero. Salida bf16 en (b, T, 8·160). Rejilla (Tp/64, 8, b), 128 hilos.
#define QB 64
#define KB 32
__global__ void __launch_bounds__(128) atencion_flash(const bf16* Q, const bf16* K, const float* V, const u32* largos,
                                                      int T, int Tp, float escala, bf16* out) {
    __shared__ __align__(32) bf16 ks[KB * DC];
    __shared__ __align__(32) float vs[KB * DC];
    __shared__ __align__(32) float sp[4][16 * KB];
    __shared__ __align__(32) float tmp[4][256];
    int h = blockIdx.y, bt = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    int L = largos[bt];
    size_t slab = ((size_t)bt * NH + h) * Tp * DC;
    int q0 = blockIdx.x * QB + w * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> qf[DC / 16];
#pragma unroll
    for (int c = 0; c < DC / 16; c++) wmma::load_matrix_sync(qf[c], Q + slab + (size_t)q0 * DC + c * 16, DC);
    float o[DC / 2];
#pragma unroll
    for (int i = 0; i < DC / 2; i++) o[i] = 0.f;
    float m = -INFINITY, lsum = 0.f;
    int fila = l >> 1, mitad = l & 1;
    for (int k0 = 0; k0 < L; k0 += KB) {
        __syncthreads();
        const uint4* kg = reinterpret_cast<const uint4*>(K + slab + (size_t)k0 * DC);
        for (int i = threadIdx.x; i < KB * DC / 8; i += 128) reinterpret_cast<uint4*>(ks)[i] = kg[i];
        const float4* vg = reinterpret_cast<const float4*>(V + slab + (size_t)k0 * DC);
        for (int i = threadIdx.x; i < KB * DC / 4; i += 128) reinterpret_cast<float4*>(vs)[i] = vg[i];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < KB / 16; j++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
#pragma unroll
            for (int c = 0; c < DC / 16; c++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> kf;
                wmma::load_matrix_sync(kf, ks + j * 16 * DC + c * 16, DC);
                wmma::mma_sync(sf, qf[c], kf, sf);
            }
            wmma::store_matrix_sync(sp[w] + j * 16, sf, KB, wmma::mem_row_major);
        }
        __syncwarp();
        float* r = sp[w] + fila * KB + mitad * 16;
        float mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 16; c++) {
            float v = (k0 + mitad * 16 + c < L) ? r[c] * escala : -INFINITY;
            r[c] = v;
            mx = fmaxf(mx, v);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float mn = fmaxf(m, mx), alfa = expf(m - mn), ss = 0.f;
#pragma unroll
        for (int c = 0; c < 16; c++) {
            float p = expf(r[c] - mn);
            r[c] = p;
            ss += p;
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        lsum = lsum * alfa + ss;
        m = mn;
#pragma unroll
        for (int i = 0; i < DC / 2; i++) o[i] *= alfa;
        __syncwarp();
#pragma unroll
        for (int c = 0; c < DC / 16; c++) {
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> of;
            wmma::fill_fragment(of, 0.f);
#pragma unroll
            for (int kk = 0; kk < KB / 8; kk++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> pf;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> vf;
                wmma::load_matrix_sync(pf, sp[w] + kk * 8, KB);
                wmma::load_matrix_sync(vf, vs + kk * 8 * DC + c * 16, DC);
#pragma unroll
                for (int e = 0; e < pf.num_elements; e++) pf.x[e] = wmma::__float_to_tf32(pf.x[e]);
#pragma unroll
                for (int e = 0; e < vf.num_elements; e++) vf.x[e] = wmma::__float_to_tf32(vf.x[e]);
                wmma::mma_sync(of, pf, vf, of);
            }
            wmma::store_matrix_sync(tmp[w], of, 16, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; i++) o[c * 8 + i] += tmp[w][fila * 16 + mitad * 8 + i];
            __syncwarp();
        }
    }
    int q = q0 + fila;
    if (q < T) {
        float iz = 1.f / lsum;
        bf16* dst = out + ((size_t)bt * T + q) * NH * DC + h * DC;
#pragma unroll
        for (int c = 0; c < DC / 16; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) dst[c * 16 + mitad * 8 + i] = b(o[c * 8 + i] * iz);
    }
}

// ---------- submuestreo ×8 (disposición «canales al final»: (b, tiempo, frecuencia, 256)) ----------
#define CS 256

// conv0 (1→256, 3×3, paso 2) + sesgo + máscara + SiLU, evaluada al vuelo, y encima la depthwise 3×3 paso 2 + sesgo
// + máscara: así el tensor de resolución completa (b·256·T/2·64) nunca se escribe. Un bloque por (b, y2, x2),
// un hilo por canal; el parche de mel de 7×7 que se necesita va a memoria compartida.
// mel (b, T0, 128) bf16; L: largos [4][b] (T0, T1, T2, T3 válidos); salida (b, T2, 32, 256) bf16.
__global__ void sub_conv01(const bf16* mel, const bf16* w0, const bf16* b0, const bf16* w1, const bf16* b1,
                           const u32* L, int nb, int T0, int T1, int T2, bf16* out) {
    __shared__ float p[7][7];
    int x2 = blockIdx.x, y2 = blockIdx.y, bt = blockIdx.z, c = threadIdx.x;
    int L0 = L[bt], L1 = L[nb + bt], L2 = L[2 * nb + bt];
    if (c < 49) {
        int r = 4 * y2 - 3 + c / 7, q = 4 * x2 - 3 + c % 7;
        p[c / 7][c % 7] = (r >= 0 && r < L0 && r < T0 && q >= 0 && q < 128) ? f(mel[((size_t)bt * T0 + r) * 128 + q]) : 0.f;
    }
    __syncthreads();
    float wc0[9], wc1[9];
#pragma unroll
    for (int i = 0; i < 9; i++) { wc0[i] = f(w0[c * 9 + i]); wc1[i] = f(w1[c * 9 + i]); }
    float bc0 = f(b0[c]);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            int y1 = 2 * y2 + i - 1, x1 = 2 * x2 + j - 1;
            float v = 0.f;
            if (y1 >= 0 && y1 < T1 && x1 >= 0 && x1 < 64 && y1 < L1) {
                // conv0 en (y1, x1): filas de mel 2·y1 − 1 .. 2·y1 + 1 → en el parche, 2·i + i' (y lo mismo en columnas)
                float s = 0.f;
#pragma unroll
                for (int a = 0; a < 3; a++)
#pragma unroll
                    for (int d = 0; d < 3; d++) s += p[2 * i + a][2 * j + d] * wc0[a * 3 + d];
                v = rb(rb(s) + bc0);
                v = rb(v / (1.f + expf(-v)));
            }
            float t = __fmul_rn(v, wc1[i * 3 + j]);
            acc = (i == 0 && j == 0) ? t : __fadd_rn(acc, t);
        }
    }
    float r = rb(__fadd_rn(acc, f(b1[c])));
    out[(((size_t)bt * T2 + y2) * 32 + x2) * CS + c] = b(y2 < L2 ? r : 0.f);
}

// Depthwise 3×3 paso 2 + sesgo + máscara sobre (b, Ti, Wi, 256) → (b, To, Wi/2, 256). Lt = largos de la salida.
__global__ void sub_dw(const bf16* x, const bf16* w, const bf16* bs, const u32* Lt, int Ti, int Wi, int To, bf16* out) {
    int xo = blockIdx.x, yo = blockIdx.y, bt = blockIdx.z, c = threadIdx.x, Wo = Wi / 2;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            int yi = 2 * yo + i - 1, xi = 2 * xo + j - 1;
            float v = (yi >= 0 && yi < Ti && xi >= 0 && xi < Wi) ? f(x[(((size_t)bt * Ti + yi) * Wi + xi) * CS + c]) : 0.f;
            float t = __fmul_rn(v, f(w[c * 9 + i * 3 + j]));
            acc = (i == 0 && j == 0) ? t : __fadd_rn(acc, t);
        }
    }
    float r = rb(__fadd_rn(acc, f(bs[c])));
    out[(((size_t)bt * To + yo) * Wo + xo) * CS + c] = b(yo < (int)Lt[bt] ? r : 0.f);
}

// Tras una pointwise (sin sesgo): y = SiLU(máscara(y + sesgo)) en (b, T, W, 256), en el lugar.
__global__ void sub_pw_fin(bf16* y, const bf16* bs, const u32* Lt, int T, int W, size_t total) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
        int c = e % CS;
        size_t fila = e / CS;
        int t = (fila / W) % T, bt = fila / ((size_t)W * T);
        float v = rb(f(y[e]) + f(bs[c]));
        v = t < (int)Lt[bt] ? v : 0.f;
        y[e] = b(v / (1.f + expf(-v)));
    }
}

// y (n, 1280) bf16 + sesgo → x (n, 1280) f32 (el residual de entrada a los bloques) y h bf16 (la salida «sub»).
__global__ void sesgo_a_residual(const bf16* y, const bf16* bs, float* x, bf16* h, size_t total) {
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < total; e += (size_t)gridDim.x * blockDim.x) {
        float v = rb(f(y[e]) + f(bs[e % H]));
        x[e] = v;
        h[e] = b(v);
    }
}

}  // extern "C"
