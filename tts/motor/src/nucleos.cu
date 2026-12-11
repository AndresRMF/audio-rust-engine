// Kernels del paso de Higgs (Qwen3-4B + audio de 8 codebooks), lote pequeño, un cuadro por fila. Se compilan a PTX
// (build.rs → nvcc) y el paso entero (columna + muestreo + patrón de retardo) se graba como un CUDA graph.
// Cada fila lleva su propia posición: las filas pueden ir a distintas alturas (base de los lotes continuos).
#include <cuda_bf16.h>
#include <curand_kernel.h>
typedef __nv_bfloat16 bf16;
typedef unsigned int u32;

#define D 128           // dimensión por cabeza
#define NQ 32           // cabezas de Q
#define NKV 8           // cabezas de K/V
#define QKV 6144        // (32 + 8 + 8) · 128
#define CB 8            // codebooks
#define VA 1026         // vocabulario de audio por codebook
#define BOC 1024u
#define EOC 1025u
#define S_ATN 32        // tramos de la atención partida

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

__device__ __forceinline__ void cuatro(const bf16* p, float* o) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 a = __bfloat1622float2(h[0]), c = __bfloat1622float2(h[1]);
    o[0] = a.x; o[1] = a.y; o[2] = c.x; o[3] = c.y;
}

extern "C" {

// x[fila] (f32, residual) = bf16(Σ_c audio[c·1026 + codigos[fila][c]]). Rejilla (b), 256 hilos.
__global__ void incrustar_audio(const bf16* emb, const u32* codigos, float* x, int h) {
    int fila = blockIdx.x;
    const u32* c = codigos + fila * CB;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < CB; k++) s += f(emb[(size_t)(k * VA + c[k]) * h + i]);
        x[(size_t)fila * h + i] = rb(s);
    }
}

// y = bf16(x · rsqrt(media(x²) + eps) · w), x en f32. Rejilla (b), 256 hilos.
__global__ void rmsnorm(const float* x, const bf16* w, bf16* y, int h, float eps) {
    const float* r = x + (size_t)blockIdx.x * h;
    float ss = 0.f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) ss += r[i] * r[i];
    float inv = rsqrtf(suma_bloque(ss) / h + eps);
    for (int i = threadIdx.x; i < h; i += blockDim.x) y[(size_t)blockIdx.x * h + i] = b(rb(r[i] * inv) * f(w[i]));
}

// RMSNorm por cabeza (Q y K) + RoPE en pos[fila]; K y V a la caché de la fila. qkv: (b, 6144).
// Rejilla (40, b): cabezas 0–31 = Q, 32–39 = K (y su V). 128 hilos.
__global__ void qk_rope(const bf16* qkv, const bf16* qn, const bf16* kn, const bf16* cosv, const bf16* sinv,
                        const u32* pos, bf16* q, bf16* kc, bf16* vc, int maxpos, float eps) {
    __shared__ float n[D];
    int h = blockIdx.x, fila = blockIdx.y, d = threadIdx.x;
    u32 p = pos[fila];
    const bf16* fuente = qkv + (size_t)fila * QKV;
    bool esq = h < NQ;
    int kv = h - NQ;
    const bf16* in = esq ? fuente + h * D : fuente + NQ * D + kv * D;
    float x = f(in[d]);
    float inv = rsqrtf(suma_bloque(x * x) / D + eps);
    n[d] = rb(rb(x * inv) * f((esq ? qn : kn)[d]));
    __syncthreads();
    float c = f(cosv[p * 64 + (d & 63)]), s = f(sinv[p * 64 + (d & 63)]);
    float r = d < 64 ? rb(n[d] * c) - rb(n[d + 64] * s) : rb(n[d] * c) + rb(n[d - 64] * s);
    if (esq) {
        q[(size_t)fila * NQ * D + h * D + d] = b(r);
    } else {
        size_t o = (((size_t)fila * NKV + kv) * maxpos + p) * D + d;
        kc[o] = b(r);
        vc[o] = fuente[(NQ + NKV) * D + kv * D + d];
    }
}

// Atención partida (flash-decoding) con GQA: rejilla (8 grupos K/V, b, S_ATN tramos), 128 hilos = 4 warps, un warp
// por cabeza de Q del grupo (las 4 leen las mismas K/V). Largo de la fila = pos[fila] + 1. Cada bloque deja máximo,
// suma y acumulado sin normalizar en parte[fila][cabeza][tramo][2 + 128]; `combinar` los junta.
#define TRAMO_MAX 160
__global__ void atencion_parcial(const bf16* q, const bf16* K, const bf16* V, float* parte, const u32* pos, int maxpos,
                                 float escala) {
    __shared__ float sc[4][TRAMO_MAX];
    int g = blockIdx.x, fila = blockIdx.y, z = blockIdx.z, t = threadIdx.x, w = t >> 5, l = t & 31;
    int L = (int)pos[fila] + 1;
    int tramo = (L + S_ATN - 1) / S_ATN, s0 = z * tramo, n = max(0, min(L, s0 + tramo) - s0);
    int h = g * 4 + w;
    size_t base = ((size_t)fila * NKV + g) * maxpos * D;
    float q4[4], k4[4], v4[4];
    cuatro(q + (size_t)fila * NQ * D + h * D + l * 4, q4);
    float m = -INFINITY;
    for (int i = 0; i < n; i++) {
        cuatro(K + base + (size_t)(s0 + i) * D + l * 4, k4);
        float a = q4[0] * k4[0] + q4[1] * k4[1] + q4[2] * k4[2] + q4[3] * k4[3];
        for (int r = 16; r > 0; r >>= 1) a += __shfl_xor_sync(0xffffffffu, a, r);
        a *= escala;
        if (l == 0) sc[w][i] = a;
        m = fmaxf(m, a);
    }
    __syncwarp();
    float zs = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < n; i++) {
        float e = __expf(sc[w][i] - m);
        zs += e;
        cuatro(V + base + (size_t)(s0 + i) * D + l * 4, v4);
        for (int k = 0; k < 4; k++) acc[k] += e * v4[k];
    }
    float* o = parte + (((size_t)fila * NQ + h) * S_ATN + z) * (2 + D);
    if (l == 0) { o[0] = m; o[1] = zs; }
    for (int k = 0; k < 4; k++) o[2 + l * 4 + k] = acc[k];
}

// Rejilla (32, b), 128 hilos.
__global__ void combinar(const float* parte, bf16* out) {
    int h = blockIdx.x, fila = blockIdx.y, t = threadIdx.x;
    const float* p = parte + ((size_t)fila * NQ + h) * S_ATN * (2 + D);
    float M = -INFINITY;
    for (int i = 0; i < S_ATN; i++) M = fmaxf(M, p[i * (2 + D)]);
    float Z = 0.f, acc = 0.f;
    for (int i = 0; i < S_ATN; i++) {
        float mi = p[i * (2 + D)];
        if (mi == -INFINITY) continue;
        float e = __expf(mi - M);
        Z += p[i * (2 + D) + 1] * e;
        acc += p[i * (2 + D) + 2 + t] * e;
    }
    out[(size_t)fila * NQ * D + h * D + t] = b(acc / Z);
}

// SwiGLU: gu = (b, 2n) [gate | up] → bf16(bf16(silu(g)) · u)
__global__ void silu_mul(const bf16* gu, bf16* out, int n, int filas) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * filas) return;
    int fila = i / n, j = i % n;
    float g = f(gu[(size_t)fila * 2 * n + j]), u = f(gu[(size_t)fila * 2 * n + n + j]);
    out[i] = b(rb(g / (1.f + __expf(-g))) * u);
}

// Muestreo como `_sample` de la plataforma: temperatura → top-k → top-p → multinomial, cada codebook por su cuenta.
// Rejilla (8 codebooks, b), 1024 hilos: los 1026 logits se ordenan (bitónico de 2048, empates por índice menor).
// Azar: Philox (curand) con la semilla de la fila, subsecuencia = codebook y desplazamiento = paso de la fila: la
// toma depende SOLO de la semilla (no de en qué fila del lote cayó el pedido), así se repite aunque haya otros a la vez.
__global__ void muestrear(const float* logits, const float* temp, const float* top_p, const u32* top_k,
                          const u32* semilla, const u32* paso, u32* codigos, int fila_ini) {
    __shared__ float v[2048];
    __shared__ int ix[2048];
    int c = blockIdx.x, fila = blockIdx.y + fila_ini, t = threadIdx.x;
    const float* lo = logits + (size_t)fila * CB * VA + c * VA;
    for (int i = t; i < 2048; i += blockDim.x) {
        v[i] = i < VA ? lo[i] : -INFINITY;
        ix[i] = i;
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < 2048; i += blockDim.x) {
                int p = i ^ j;
                if (p > i) {
                    // orden descendente por valor, ascendente por índice
                    bool antes = v[i] > v[p] || (v[i] == v[p] && ix[i] < ix[p]);
                    bool sube = (i & k) == 0;
                    if (sube != antes) {
                        float tv = v[i]; v[i] = v[p]; v[p] = tv;
                        int ti = ix[i]; ix[i] = ix[p]; ix[p] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (t != 0) return;
    float T = temp[fila];
    u32 elegido;
    if (T <= 1e-5f) {
        elegido = (u32)ix[0];
    } else {
        int k = (int)top_k[fila];
        if (k <= 0 || k > VA) k = VA;
        float kth = v[k - 1];
        int n = k;
        while (n < VA && v[n] == kth) n++;                // empates con el k-ésimo se quedan (como masked_fill(<kth))
        float pp = top_p[fila], z = 0.f;
        for (int i = 0; i < n; i++) z += __expf((v[i] - v[0]) / T);
        int m = n;
        if (pp > 0.f && pp < 1.f) {                        // se quita i si la acumulada ANTES de i ya pasó top_p
            float acum = 0.f;
            for (int i = 0; i < n; i++) {
                if (i > 0 && acum > pp) { m = i; break; }
                acum += __expf((v[i] - v[0]) / T) / z;
            }
        }
        float z2 = 0.f;
        for (int i = 0; i < m; i++) z2 += __expf((v[i] - v[0]) / T);
        curandStatePhilox4_32_10_t st;
        curand_init(semilla[fila], (unsigned long long)c, (unsigned long long)paso[fila] * 4ull, &st);
        float u = curand_uniform(&st) * z2, a = 0.f;
        elegido = (u32)ix[m - 1];
        for (int i = 0; i < m; i++) {
            a += __expf((v[i] - v[0]) / T);
            if (u <= a) { elegido = (u32)ix[i]; break; }
        }
    }
    codigos[fila * CB + c] = elegido;
}

// Patrón de retardo y parada, por fila (como `_State` de la plataforma). estado[fila] = {arranque, cuenta (-1 = no),
// hecho, n}. Anota el cuadro (el que cierra también) en salida[fila][n]; las filas hechas no avanzan.
// Rejilla (1), b hilos.
__global__ void avanzar(u32* codigos, int* estado, u32* salida, u32* pos, u32* paso, int maxgen, int maxpos, int fila_ini) {
    int fila = threadIdx.x + fila_ini;
    int* e = estado + fila * 4;
    if (e[2]) return;
    u32* c = codigos + fila * CB;
    if (e[0] < CB) {
        for (int k = e[0] + 1; k < CB; k++) c[k] = BOC;
        e[0] += 1;
    } else if (e[1] >= 0) {
        e[1] -= 1;
        if (e[1] <= 0) e[2] = 1;
    } else if (c[0] == EOC) {
        e[1] = CB - 2;
        if (CB <= 2) e[2] = 1;
    }
    for (int k = 0; k < CB; k++) salida[((size_t)fila * maxgen + e[3]) * CB + k] = c[k];
    e[3] += 1;
    if (e[3] >= maxgen || pos[fila] + 2 >= (u32)maxpos) e[2] = 1;
    paso[fila] += 1;
    if (!e[2]) pos[fila] += 1;
}

// K/V de un prefill (1, 8, T, 128) a la caché de una fila (b, 8, maxpos, 128), desde la posición `desde`.
__global__ void copiar_kv(const bf16* src, bf16* dst, int t_len, int maxpos, int fila, int total, int desde) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int d = i % D, t = (i / D) % t_len, h = i / (D * t_len);
    dst[(((size_t)fila * NKV + h) * maxpos + desde + t) * D + d] = src[i];
}

}  // extern "C"

// GEMV de lote pequeño: y[f][o] = Σ_k W[o][k]·x[f][k] (+ y[f][o] si suma, en f32). W (O, K) bf16 por filas, x (B, K)
// bf16, K múltiplo de 256. Un warp por fila de W: lee la fila una sola vez para las B filas de x, con cargas de 16 B
// (4 en vuelo por hilo). Acumula en f32. Rejilla O/8 bloques de 256 hilos.
#ifndef UNR
#define UNR 4
#endif
template <int B>
__device__ void gemv_t(const bf16* __restrict__ W, const bf16* __restrict__ x, void* y, int O, int K, int y_f32, int suma) {
    int o = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (o >= O) return;
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t)o * K);
    float acc[B];
#pragma unroll
    for (int f = 0; f < B; f++) acc[f] = 0.f;
    int n = K / 8;  // bloques de 8 bf16
    for (int i0 = l; i0 < n; i0 += 32 * UNR) {
        uint4 wv[UNR];
#pragma unroll
        for (int u = 0; u < UNR; u++) {
            int i = i0 + u * 32;
            wv[u] = i < n ? __ldg(w + i) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < UNR; u++) {
            int i = i0 + u * 32;
            if (i >= n) break;
            const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv[u]);
            float2 w0 = __bfloat1622float2(wh[0]), w1 = __bfloat1622float2(wh[1]);
            float2 w2 = __bfloat1622float2(wh[2]), w3 = __bfloat1622float2(wh[3]);
#pragma unroll
            for (int f = 0; f < B; f++) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)f * K) + i);
                const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(xh[0]), x1 = __bfloat1622float2(xh[1]);
                float2 x2 = __bfloat1622float2(xh[2]), x3 = __bfloat1622float2(xh[3]);
                acc[f] += w0.x * x0.x + w0.y * x0.y + w1.x * x1.x + w1.y * x1.y
                        + w2.x * x2.x + w2.y * x2.y + w3.x * x3.x + w3.y * x3.y;
            }
        }
    }
#pragma unroll
    for (int f = 0; f < B; f++) {
        float a = acc[f];
        for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
        if (l == 0) {
            size_t j = (size_t)f * O + o;
            if (y_f32) {
                float* yf = reinterpret_cast<float*>(y);
                yf[j] = suma ? yf[j] + a : a;
            } else {
                reinterpret_cast<bf16*>(y)[j] = b(a);
            }
        }
    }
}

extern "C" {
#define GEMV(B) __global__ void gemv##B(const bf16* W, const bf16* x, void* y, int O, int K, int y_f32, int suma) \
    { gemv_t<B>(W, x, y, O, K, y_f32, suma); }
GEMV(1) GEMV(2) GEMV(3) GEMV(4) GEMV(5) GEMV(6) GEMV(7) GEMV(8)
}  // extern "C"

// ---- Pesos int8 por fila (cuantización sin entrenar, solo pesos): W[o, k] ≈ escala[o] · q[o, k], q en [-127, 127]
// guardado como byte con +128 (candle no tiene i8). Activaciones en bf16, acumula en f32. 16 pesos por carga.
template <int B>
__device__ void gemv_q8_t(const unsigned char* __restrict__ W, const float* __restrict__ escala,
                          const bf16* __restrict__ x, void* y, int O, int K, int y_f32, int suma) {
    int o = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (o >= O) return;
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t)o * K);
    float acc[B];
#pragma unroll
    for (int f = 0; f < B; f++) acc[f] = 0.f;
    int n = K / 16;  // bloques de 16 pesos
    for (int i0 = l; i0 < n; i0 += 32 * 2) {
        uint4 wv[2];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = i0 + u * 32;
            wv[u] = i < n ? __ldg(w + i) : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = i0 + u * 32;
            if (i >= n) break;
            float wf[16];
            const unsigned int* p = reinterpret_cast<const unsigned int*>(&wv[u]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                unsigned int v = p[q] ^ 0x80808080u;  // byte − 128 como entero con signo
                const signed char* c = reinterpret_cast<const signed char*>(&v);
                wf[4 * q] = c[0]; wf[4 * q + 1] = c[1]; wf[4 * q + 2] = c[2]; wf[4 * q + 3] = c[3];
            }
#pragma unroll
            for (int f = 0; f < B; f++) {
                const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)f * K) + 2 * i;
                uint4 xa = __ldg(xp), xb = __ldg(xp + 1);
                const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&xa);
                const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&xb);
                float s = 0.f;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float2 a = __bfloat1622float2(ha[q]), c2 = __bfloat1622float2(hb[q]);
                    s += wf[2 * q] * a.x + wf[2 * q + 1] * a.y + wf[8 + 2 * q] * c2.x + wf[8 + 2 * q + 1] * c2.y;
                }
                acc[f] += s;
            }
        }
    }
    float e = escala[o];
#pragma unroll
    for (int f = 0; f < B; f++) {
        float a = acc[f];
        for (int s = 16; s > 0; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
        if (l == 0) {
            a *= e;
            size_t j = (size_t)f * O + o;
            if (y_f32) {
                float* yf = reinterpret_cast<float*>(y);
                yf[j] = suma ? yf[j] + a : a;
            } else {
                reinterpret_cast<bf16*>(y)[j] = b(a);
            }
        }
    }
}

extern "C" {
#define GEMVQ(B) __global__ void gemv_q8_##B(const unsigned char* W, const float* e, const bf16* x, void* y, int O, \
                                             int K, int y_f32, int suma) { gemv_q8_t<B>(W, e, x, y, O, K, y_f32, suma); }
GEMVQ(1) GEMVQ(2) GEMVQ(3) GEMVQ(4) GEMVQ(5) GEMVQ(6) GEMVQ(7) GEMVQ(8)
GEMVQ(9) GEMVQ(10) GEMVQ(11) GEMVQ(12) GEMVQ(13) GEMVQ(14) GEMVQ(15) GEMVQ(16)
}  // extern "C"

// int8 por fila → bf16 (para el prefill de muchas posiciones: luego va por cuBLAS con núcleos tensoriales).
extern "C" __global__ void deq_q8(const unsigned char* q, const float* e, bf16* w, int K, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = b((float)((int)q[i] - 128) * e[i / K]);
}

// ---- Prefill con pesos int8 y núcleos tensoriales (W8A16): Y[t, o] = esc[o] · Σ_k X[t, k] · (q[o, k] − 128).
// Cada bloque: BM posiciones × 64 salidas; por vuelta, 64 de K. Los pesos int8 se desempacan a bf16 EN LA MEMORIA
// COMPARTIDA (enteros ±127: exactos en bf16) y WMMA 16×16×16 multiplica con acumulación f32; la escala va al final.
// 4 warps en 2 × 2; cada warp, (BM/2) × 32. Requiere K y O múltiplos de 64 (Qwen3-4B: 2560, 4096, 9728 / 6144, 2560,
// 19456).
#include <mma.h>
using namespace nvcuda;

template <int BM>
__device__ void w8a16_t(const bf16* __restrict__ X, const unsigned char* __restrict__ Q, const float* __restrict__ esc,
                        bf16* __restrict__ Y, int T, int O, int K, int S, float* __restrict__ part) {
    constexpr int BN = 64, BK = 64, LD = BK + 8, FM = BM / 32, NX = BM / 16;
    __shared__ __align__(32) bf16 Xs[BM][LD];
    __shared__ __align__(32) bf16 Ws[BN][LD];
    __shared__ __align__(32) float Cs[BM][BN + 4];
    const int o0 = blockIdx.x * BN, t0 = blockIdx.y * BM, sp = blockIdx.z;
    const int w = threadIdx.x >> 5, wm = w >> 1, wn = w & 1;
    // split-K: esta parte suma las vueltas [it0, it1) de 64 en K
    const int nit = K / BK, por = (nit + S - 1) / S, it0 = sp * por, it1 = min(nit, it0 + por);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][2];
#pragma unroll
    for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);

    // precarga en registros: la vuelta siguiente viaja desde la memoria mientras se multiplica la actual
    uint4 xv[NX], wv[2];
    auto cargar = [&](int it) {
        int k0 = it * BK;
#pragma unroll
        for (int u = 0; u < NX; u++) {
            int i = threadIdx.x + u * 128, r = i >> 3, c = (i & 7) * 8, t = t0 + r;
            xv[u] = t < T ? *reinterpret_cast<const uint4*>(X + (size_t)t * K + k0 + c) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = threadIdx.x + u * 128, r = i >> 2, c = (i & 3) * 16;
            wv[u] = __ldg(reinterpret_cast<const uint4*>(Q + (size_t)(o0 + r) * K + k0 + c));
        }
    };
    if (it0 < it1) cargar(it0);
    for (int it = it0; it < it1; it++) {
#pragma unroll
        for (int u = 0; u < NX; u++) {
            int i = threadIdx.x + u * 128, r = i >> 3, c = (i & 7) * 8;
            *reinterpret_cast<uint4*>(&Xs[r][c]) = xv[u];
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int i = threadIdx.x + u * 128, r = i >> 2, c = (i & 3) * 16;
            const unsigned char* b8 = reinterpret_cast<const unsigned char*>(&wv[u]);
            __align__(16) bf16 h[16];
#pragma unroll
            for (int j = 0; j < 16; j++) h[j] = __int2bfloat16_rn((int)b8[j] - 128);
            *reinterpret_cast<uint4*>(&Ws[r][c]) = *reinterpret_cast<uint4*>(&h[0]);
            *reinterpret_cast<uint4*>(&Ws[r][c + 8]) = *reinterpret_cast<uint4*>(&h[8]);
        }
        __syncthreads();
        if (it + 1 < it1) cargar(it + 1);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bb[2];
#pragma unroll
            for (int i = 0; i < FM; i++) wmma::load_matrix_sync(a[i], &Xs[wm * (BM / 2) + i * 16][kk], LD);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(bb[j], &Ws[wn * 32 + j * 16][kk], LD);
#pragma unroll
            for (int i = 0; i < FM; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], bb[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(&Cs[wm * (BM / 2) + i * 16][wn * 32 + j * 16], acc[i][j], BN + 4, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < BM * BN; i += 128) {
        int r = i / BN, c = i % BN, t = t0 + r, o = o0 + c;
        if (t >= T) continue;
        if (S > 1) part[((size_t)sp * T + t) * O + o] = Cs[r][c];   // la escala la pone la reducción
        else Y[(size_t)t * O + o] = b(Cs[r][c] * esc[o]);
    }
}

extern "C" __global__ void __launch_bounds__(128) w8a16_32(const bf16* X, const unsigned char* Q, const float* e,
        bf16* Y, int T, int O, int K, int S, float* part) { w8a16_t<32>(X, Q, e, Y, T, O, K, S, part); }
extern "C" __global__ void __launch_bounds__(128) w8a16_64(const bf16* X, const unsigned char* Q, const float* e,
        bf16* Y, int T, int O, int K, int S, float* part) { w8a16_t<64>(X, Q, e, Y, T, O, K, S, part); }

// suma de las partes en orden fijo (determinista) · escala → bf16
extern "C" __global__ void w8a16_reducir(const float* part, const float* esc, bf16* Y, int S, int T, int O) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * O) return;
    float v = 0.f;
    for (int s = 0; s < S; s++) v += part[(size_t)s * T * O + i];
    Y[i] = b(v * esc[i % O]);
}
