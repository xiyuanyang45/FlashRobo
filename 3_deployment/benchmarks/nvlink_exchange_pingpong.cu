// nvlink_exchange_pingpong.cu: latency of one TP2 FIN-boundary exchange between two GPUs over NVLink (one process,
// peer access). Each GPU runs CTAS CTAs; per round each CTA stores WORDS tagged u64 words {round << 32 | value} into
// the PEER's receive slot (st.relaxed.sys), then polls its OWN slot until all WORDS carry this round's tag
// (ld.relaxed.sys), the same protocol as the megakernel's tp2_exchange (../megakernel_tp2/DESIGN.md). Time per round
// = one boundary (write the partial to the peer + wait for the peer's partial). Rounds 1..WARM absorb launch skew.
//   nvcc -O3 -arch=sm_103a nvlink_exchange_pingpong.cu -o pingpong && ./pingpong     (needs 2 GPUs with peer access)
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void pp(uint64_t* peer, uint64_t* mine, int words, int rounds, int warm, uint64_t* t_out) {
  size_t half = (size_t)gridDim.x * words; uint64_t* dst0 = peer + (size_t)blockIdx.x * words; uint64_t* src0 = mine + (size_t)blockIdx.x * words;
  uint64_t t0 = 0;
  for (int r = 1; r <= rounds; ++r) {
    if (r == warm + 1) t0 = gtime();
    uint64_t* dst = dst0 + (r & 1) * half; uint64_t* src = src0 + (r & 1) * half;  // parity slots: the peer is at most one round ahead
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
      uint64_t v = ((uint64_t)r << 32) | (uint32_t)(i * 7 + blockIdx.x);
      asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dst + i), "l"(v) : "memory");
    }
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
      uint64_t v;
      do { asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(src + i) : "memory"); } while ((v >> 32) != (uint64_t)r);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) t_out[blockIdx.x] = gtime() - t0;
}
int main() {
  int can01, can10; CK(cudaDeviceCanAccessPeer(&can01, 0, 1)); CK(cudaDeviceCanAccessPeer(&can10, 1, 0)); printf("peer access %d %d\n", can01, can10);
  const size_t MAXW = 2 * 152 * 2048; uint64_t *buf[2], *tim[2]; cudaStream_t s[2];
  for (int g = 0; g < 2; ++g) { CK(cudaSetDevice(g)); CK(cudaDeviceEnablePeerAccess(1 - g, 0)); CK(cudaMalloc(&buf[g], MAXW * 8)); CK(cudaMalloc(&tim[g], 152 * 8)); CK(cudaStreamCreate(&s[g])); }
  int cfg[][2] = {{1, 1}, {1, 256}, {40, 256}, {40, 1024}, {76, 512}, {152, 256}};
  for (auto& c : cfg) {
    int ctas = c[0], words = c[1], rounds = 128 + 16, warm = 16;
    for (int g = 0; g < 2; ++g) { CK(cudaSetDevice(g)); CK(cudaMemset(buf[g], 0, MAXW * 8)); CK(cudaDeviceSynchronize()); }
    for (int g = 0; g < 2; ++g) { CK(cudaSetDevice(g)); pp<<<ctas, 256, 0, s[g]>>>(buf[1 - g], buf[g], words, rounds, warm, tim[g]); }
    for (int g = 0; g < 2; ++g) { CK(cudaSetDevice(g)); CK(cudaStreamSynchronize(s[g])); }
    uint64_t h[152]; double mx = 0;
    for (int g = 0; g < 2; ++g) { CK(cudaSetDevice(g)); CK(cudaMemcpy(h, tim[g], ctas * 8, cudaMemcpyDeviceToHost)); for (int i = 0; i < ctas; ++i) mx = h[i] > mx ? h[i] : mx; }
    printf("ctas %3d x %5d words (%7.1f KB per direction): %.2f us per boundary round (128 rounds -> %.3f ms per step)\n",
           ctas, words, ctas * words * 8 / 1024.0, mx / 1e3 / 128, mx / 1e6);
  }
  return 0;
}
