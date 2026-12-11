// Kernels del paso del decodificador (lote pequeño, un token por fila). Se compilan a PTX al compilar el motor
// (build.rs → nvcc -arch=sm_89) y el paso entero se graba como un CUDA graph.
// Los redondeos a bf16 están donde los pone el camino con candle (y transformers), para dar los mismos tokens.
#include <cuda_bf16.h>
typedef __nv_bfloat16 bf16;
typedef unsigned int u32;

#define D 128          // dimensión por cabeza
#define FIN 3u
#define RELLENO 2u

__device__ __forceinline__ float f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float rb(float x) { return f(b(x)); }  // redondear a bf16 y volver

// suma de todo el bloque (blockDim múltiplo de 32, ≤ 1024); todos reciben el resultado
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

// x[b] (f32, residual) = embedding del token ids[b]. Bloque por fila.
__global__ void incrustar(const bf16* emb, const u32* ids, float* x, int h) {
    const bf16* e = emb + (size_t)ids[blockIdx.x] * h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) x[blockIdx.x * h + i] = f(e[i]);
}

// y = bf16(x · rsqrt(media(x²) + eps) · w), x en f32. Bloque por fila.
__global__ void rmsnorm(const float* x, const bf16* w, bf16* y, int h, float eps) {
    const float* r = x + blockIdx.x * h;
    float ss = 0.f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) ss += r[i] * r[i];
    float inv = rsqrtf(suma_bloque(ss) / h + eps);
    for (int i = threadIdx.x; i < h; i += blockDim.x) y[blockIdx.x * h + i] = b(r[i] * inv * f(w[i]));
}

// Autoatención, antes del producto: RMSNorm por cabeza (Q y K) + RoPE en la posición *pos; K y V a la caché.
// qkv: (b, 8·128 + 4·128 + 4·128). Rejilla (12, b): cabezas 0–7 = Q, 8–11 = K (y su V). Bloque de 128 hilos.
__global__ void qk_rope(const bf16* qkv, const bf16* qn, const bf16* kn, const bf16* cosv, const bf16* sinv,
                        const u32* pos, bf16* q, bf16* kc, bf16* vc, int maxpos, float eps) {
    __shared__ float n[D];
    int h = blockIdx.x, fila = blockIdx.y, d = threadIdx.x;
    u32 p = *pos;
    const bf16* fuente = qkv + fila * 2048;
    bool esq = h < 8;
    int kv = h - 8;
    const bf16* in = esq ? fuente + h * D : fuente + 1024 + kv * D;
    float x = f(in[d]);
    float inv = rsqrtf(suma_bloque(x * x) / D + eps);
    n[d] = rb(x * inv * f((esq ? qn : kn)[d]));
    __syncthreads();
    float c = f(cosv[p * 64 + (d & 63)]), s = f(sinv[p * 64 + (d & 63)]);
    float r = d < 64 ? n[d] * c - n[d + 64] * s : n[d] * c + n[d - 64] * s;
    if (esq) {
        q[fila * 1024 + h * D + d] = b(r);
    } else {
        size_t o = (((size_t)fila * 4 + kv) * maxpos + p) * D + d;
        kc[o] = b(r);
        vc[o] = fuente[1536 + kv * D + d];
    }
}

// RMSNorm por cabeza sin RoPE (Q de la atención cruzada). Rejilla (8, b), 128 hilos.
__global__ void norma_cabezas(const bf16* in, const bf16* w, bf16* out, float eps) {
    int o = blockIdx.y * 1024 + blockIdx.x * D + threadIdx.x;
    float x = f(in[o]);
    float inv = rsqrtf(suma_bloque(x * x) / D + eps);
    out[o] = b(x * inv * f(w[threadIdx.x]));
}

// Atención de un paso: q (b, nh·128) contra K/V (b, nkv, tmax, 128), largo = largos[b o 0] + extra.
// Puntajes y softmax en f32. Rejilla (nh, b), 512 hilos = 16 warps: cada warp toma posiciones salteadas, cada
// hilo 4 dimensiones (lecturas de 8 bytes); el producto con V se suma entre warps al final. largo ≤ 512.
#define WARPS 16
__device__ __forceinline__ void cuatro(const bf16* p, float* o) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 a = __bfloat1622float2(h[0]), c = __bfloat1622float2(h[1]);
    o[0] = a.x; o[1] = a.y; o[2] = c.x; o[3] = c.y;
}
__global__ void atencion(const bf16* q, const bf16* K, const bf16* V, bf16* out, int nh, int nkv, int tmax,
                         const u32* largos, int por_fila, int extra, float escala) {
    __shared__ float sc[512];
    __shared__ float parcial[WARPS][D];
    int h = blockIdx.x, fila = blockIdx.y, t = threadIdx.x, w = t >> 5, l = t & 31;
    int L = (int)largos[por_fila ? fila : 0] + extra;
    int kvh = h / (nh / nkv);
    size_t base = ((size_t)fila * nkv + kvh) * tmax * D;
    float q4[4], k4[4];
    cuatro(q + fila * nh * D + h * D + l * 4, q4);
    for (int s = w; s < L; s += WARPS) {
        cuatro(K + base + (size_t)s * D + l * 4, k4);
        float a = q4[0] * k4[0] + q4[1] * k4[1] + q4[2] * k4[2] + q4[3] * k4[3];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (l == 0) sc[s] = a * escala;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int s = t; s < L; s += blockDim.x) m = fmaxf(m, sc[s]);
    m = max_bloque(m);
    float z = 0.f;
    for (int s = t; s < L; s += blockDim.x) {
        float e = __expf(sc[s] - m);
        sc[s] = e;
        z += e;
    }
    z = suma_bloque(z);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, v4[4];
    for (int s = w; s < L; s += WARPS) {
        cuatro(V + base + (size_t)s * D + l * 4, v4);
        float p = sc[s];
        for (int i = 0; i < 4; i++) acc[i] += p * v4[i];
    }
    for (int i = 0; i < 4; i++) parcial[w][l * 4 + i] = acc[i];
    __syncthreads();
    if (t < D) {
        float r = 0.f;
        for (int i = 0; i < WARPS; i++) r += parcial[i][t];
        out[fila * nh * D + h * D + t] = b(r / z);
    }
}

// Atención partida (flash-decoding): la rejilla (nh, b, S) reparte las posiciones en S tramos; cada bloque deja
// su máximo, su suma y su acumulado sin normalizar en `parte` ([b][nh][S][2 + 128], f32) y `combinar` los junta.
// Con lote 1 hay 8·S bloques en vez de 8. Tramo ≤ 64 posiciones (largo ≤ 512, S = 8). 128 hilos.
__global__ void atencion_parcial(const bf16* q, const bf16* K, const bf16* V, float* parte, int nh, int nkv, int tmax,
                                 const u32* largos, int por_fila, int extra, float escala) {
    __shared__ float sc[64];
    int h = blockIdx.x, fila = blockIdx.y, z = blockIdx.z, S = gridDim.z, t = threadIdx.x, w = t >> 5, l = t & 31;
    int L = (int)largos[por_fila ? fila : 0] + extra;
    int tramo = (L + S - 1) / S, s0 = z * tramo, s1 = min(L, s0 + tramo), n = max(0, s1 - s0);
    int kvh = h / (nh / nkv);
    size_t base = ((size_t)fila * nkv + kvh) * tmax * D;
    float* o = parte + (((size_t)fila * nh + h) * S + z) * (2 + D);
    float q4[4], k4[4];
    cuatro(q + fila * nh * D + h * D + l * 4, q4);
    for (int i = w; i < n; i += 4) {
        cuatro(K + base + (size_t)(s0 + i) * D + l * 4, k4);
        float a = q4[0] * k4[0] + q4[1] * k4[1] + q4[2] * k4[2] + q4[3] * k4[3];
        for (int r = 16; r > 0; r >>= 1) a += __shfl_xor_sync(0xffffffffu, a, r);
        if (l == 0) sc[i] = a * escala;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = 0; i < n; i++) m = fmaxf(m, sc[i]);
    float zs = 0.f, acc = 0.f;
    const bf16* v = V + base + (size_t)s0 * D + t;
    for (int i = 0; i < n; i++) {
        float e = __expf(sc[i] - m);
        zs += e;
        acc += e * f(v[(size_t)i * D]);
    }
    if (t == 0) { o[0] = m; o[1] = zs; }
    o[2 + t] = acc;
}

__global__ void combinar(const float* parte, bf16* out, int nh, int S) {
    int h = blockIdx.x, fila = blockIdx.y, t = threadIdx.x;
    const float* p = parte + ((size_t)fila * nh + h) * S * (2 + D);
    float M = -INFINITY;
    for (int i = 0; i < S; i++) M = fmaxf(M, p[i * (2 + D)]);
    float Z = 0.f, acc = 0.f;
    for (int i = 0; i < S; i++) {
        float mi = p[i * (2 + D)];
        if (mi == -INFINITY) continue;
        float e = __expf(mi - M);
        Z += p[i * (2 + D) + 1] * e;
        acc += p[i * (2 + D) + 2 + t] * e;
    }
    out[fila * nh * D + h * D + t] = b(acc / Z);
}

// SwiGLU: gu = (b, 2n) [gate | up] → bf16(bf16(silu(g)) · u)
__global__ void silu_mul(const bf16* gu, bf16* out, int n, int filas) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * filas) return;
    int fila = i / n, j = i % n;
    float g = f(gu[fila * 2 * n + j]), u = f(gu[fila * 2 * n + n + j]);
    out[i] = b(rb(g / (1.f + __expf(-g))) * u);
}

// Token siguiente = argmax de los logits (el primero si hay empate). Desde la posición inicio−1 lo anota en
// salida[fila][pos] y marca la fila terminada al ver el fin; una fila terminada sigue dando relleno.
__global__ void argmax(const float* logits, int vocab, u32* ids, u32* salida, u32* hecho, const u32* pos,
                       const u32* inicio, int maxpos) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int fila = blockIdx.x, t = threadIdx.x;
    const float* lo = logits + (size_t)fila * vocab;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = t; i < vocab; i += blockDim.x) {
        float v = lo[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[t] = bv; si[t] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (t < o) {
            float v2 = sv[t + o]; int i2 = si[t + o];
            if (v2 > sv[t] || (v2 == sv[t] && i2 < si[t])) { sv[t] = v2; si[t] = i2; }
        }
        __syncthreads();
    }
    if (t == 0) {
        u32 p = *pos, tok = (u32)si[0];
        if (p + 1 >= *inicio) {
            if (hecho[fila]) tok = RELLENO;
            salida[fila * maxpos + p] = tok;
            if (tok == FIN) hecho[fila] = 1u;
        }
        ids[fila] = tok;
    }
}

__global__ void avanzar(u32* pos) { *pos += 1u; }

}  // extern "C"

// GEMV de lote pequeño: y[f][o] = Σ_k W[o][k]·x[f][k] (+ y[f][o] si suma, en f32). W (O, K) bf16 por filas, x (B, K)
// bf16, K múltiplo de 256. Un warp por fila de W: lee la fila una sola vez para las B filas de x, con cargas de 16 B
// (4 en vuelo por hilo). Acumula en f32. Rejilla O/8 bloques de 256 hilos.
template <int B>
__device__ void gemv_t(const bf16* __restrict__ W, const bf16* __restrict__ x, void* y, int O, int K, int y_f32, int suma) {
    int o = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (o >= O) return;
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t)o * K);
    float acc[B];
#pragma unroll
    for (int f = 0; f < B; f++) acc[f] = 0.f;
    int n = K / 8;  // bloques de 8 bf16
    for (int i0 = l; i0 < n; i0 += 32 * 4) {
        uint4 wv[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = i0 + u * 32;
            wv[u] = i < n ? __ldg(w + i) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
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

// K/V del audio (b, 8, T, 128) → buffer fijo (b, 8, tmax, 128)
__global__ void copiar_cruzada(const bf16* src, bf16* dst, int t_len, int tmax, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int d = i % D, t = (i / D) % t_len, bh = i / (D * t_len);
    dst[((size_t)bh * tmax + t) * D + d] = src[i];
}

}  // extern "C"
