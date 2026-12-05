#include <cuda_runtime.h>
#include <stdio.h>
#include <time.h>

#define CHUNK_BYTES 64
#define DIGEST_BYTES 16

// device rotate
__device__ __forceinline__ uint32_t rotl32(uint32_t x, int r)
{
    return (x << r) | (x >> (32 - r));
}

// MD5 logical functions
__device__ __forceinline__ uint32_t F(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | (~x & z); }
__device__ __forceinline__ uint32_t G(uint32_t x, uint32_t y, uint32_t z) { return (x & z) | (y & ~z); }
__device__ __forceinline__ uint32_t H(uint32_t x, uint32_t y, uint32_t z) { return x ^ y ^ z; }
__device__ __forceinline__ uint32_t I(uint32_t x, uint32_t y, uint32_t z) { return y ^ (x | ~z); }

// MD5 constants in constant memory (fast)
__constant__ uint32_t K_dev[64] = {
    0xd76aa478U, 0xe8c7b756U, 0x242070dbU, 0xc1bdceeeU, 0xf57c0fafU, 0x4787c62aU, 0xa8304613U, 0xfd469501U,
    0x698098d8U, 0x8b44f7afU, 0xffff5bb1U, 0x895cd7beU, 0x6b901122U, 0xfd987193U, 0xa679438eU, 0x49b40821U,
    0xf61e2562U, 0xc040b340U, 0x265e5a51U, 0xe9b6c7aaU, 0xd62f105dU, 0x02441453U, 0xd8a1e681U, 0xe7d3fbc8U,
    0x21e1cde6U, 0xc33707d6U, 0xf4d50d87U, 0x455a14edU, 0xa9e3e905U, 0xfcefa3f8U, 0x676f02d9U, 0x8d2a4c8aU,
    0xfffa3942U, 0x8771f681U, 0x6d9d6122U, 0xfde5380cU, 0xa4beea44U, 0x4bdecfa9U, 0xf6bb4b60U, 0xbebfbc70U,
    0x289b7ec6U, 0xeaa127faU, 0xd4ef3085U, 0x04881d05U, 0xd9d4d039U, 0xe6db99e5U, 0x1fa27cf8U, 0xc4ac5665U,
    0xf4292244U, 0x432aff97U, 0xab9423a7U, 0xfc93a039U, 0x655b59c3U, 0x8f0ccc92U, 0xffeff47dU, 0x85845dd1U,
    0x6fa87e4fU, 0xfe2ce6e0U, 0xa3014314U, 0x4e0811a1U, 0xf7537e82U, 0xbd3af235U, 0x2ad7d2bbU, 0xeb86d391U};

__constant__ uint32_t S_dev[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};

__device__ __forceinline__ void md5_compress_block(const uint8_t block[CHUNK_BYTES], uint32_t state[4])
{

    uint32_t M[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        int j = i * 4;
        M[i] = (uint32_t)block[j + 0] | ((uint32_t)block[j + 1] << 8) | ((uint32_t)block[j + 2] << 16) | ((uint32_t)block[j + 3] << 24);
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];

#pragma unroll 64
    for (int i = 0; i < 64; ++i)
    {
        uint32_t f;
        int g;
        if (i < 16)
        {
            f = F(b, c, d);
            g = i;
        }
        else if (i < 32)
        {
            f = G(b, c, d);
            g = (5 * i + 1) & 15;
        }
        else if (i < 48)
        {
            f = H(b, c, d);
            g = (3 * i + 5) & 15;
        }
        else
        {
            f = I(b, c, d);
            g = (7 * i) & 15;
        }

        uint32_t tmp = a + f + K_dev[i] + M[g];
        uint32_t rotated = rotl32(tmp, S_dev[i]);
        a = d;
        d = c;
        c = b;
        b = b + rotated;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
}

extern "C" __global__ void md5_kernel(const uint8_t *__restrict__ msgs,
                                      uint8_t *__restrict__ digests,
                                      size_t count)
{

    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count)
        return;
    const uint8_t *block = msgs + tid * CHUNK_BYTES; 
    uint32_t state[4] = {
        0x67452301u,
        0xefcdab89u,
        0x98badcfeu,
        0x10325476u};
    md5_compress_block(block, state);
    uint32_t *out = (uint32_t *)(digests + tid * DIGEST_BYTES);
    out[0] = state[0];
    out[1] = state[1];
    out[2] = state[2];
    out[3] = state[3];
}

// Host-facing launcher: launches kernel on given stream
extern "C" int md5_kernel_launch(const uint8_t *d_msgs,
                                 uint8_t *d_digests,
                                 size_t count,
                                 int threads_per_block,
                                 cudaStream_t stream)
{
    if (threads_per_block <= 0)
        return (int)cudaErrorInvalidValue;
    int blocks = (int)((count + (size_t)threads_per_block - 1) / (size_t)threads_per_block);
    if (blocks <= 0)
        blocks = 0;
    dim3 grid(blocks);
    dim3 block(threads_per_block);
    md5_kernel<<<grid, block, 0, stream>>>(d_msgs, d_digests, count);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        fprintf(stderr, "kernel launch failed: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return (int)err;
}




