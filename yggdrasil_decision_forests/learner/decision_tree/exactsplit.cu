#include <iostream>
#include <vector>
#include <cstdlib>   // for rand()
#include <ctime>     // for time()
#include <random>
#include <cmath>
#include <cfloat>
#include <numeric>
#include <algorithm>
#include <iomanip>
#include <vector>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cublas_v2.h>
#include <cstdint>
#include <chrono>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include <cub/cub.cuh>

//warm-up kernel
__global__ void warmupExact() {}

__device__ __forceinline__
float atomicMaxFloat(float* addr, float v)
{
#if __CUDA_ARCH__ >= 700
    return atomicMax(addr, v);
#else
    int* ai = reinterpret_cast<int*>(addr);
    int  old = *ai, assumed;
    int  nv  = __float_as_int(v);
    do {
        assumed = old;
        if (__int_as_float(old) >= v) break;
        old = atomicCAS(ai, assumed, nv);
    } while (assumed != old);
    return __int_as_float(old);
#endif
}

__device__ float entropy(const int pos, const int neg) {
    int total = pos + neg;
    if (total == 0) return 0.0f;
    float p_pos = float(pos) / total;
    float p_neg = float(neg) / total;
    float e = 0.0f;
    if (p_pos > 0) e -= p_pos * logf(p_pos); // changed from log2f to logf
    if (p_neg > 0) e -= p_neg * logf(p_neg); // changed from log2f to logf
    return e;
}

__device__ float gini(const int pos, const int neg) {
    int total = pos + neg;
    if (total == 0) return 0.0f;
    float p = float(pos) / total;
    float n = float(neg) / total;
    return 1.0f - p * p - n * n;
}


__global__ void ComputeLabelTotals(
    const unsigned int* __restrict__ d_sorted_indices,  // [num_proj * proj_size]
    const unsigned int* __restrict__ d_labels,          // [num_proj * proj_size]
    int* d_total_pos,                          // [num_proj]
    int* d_total_neg,                          // [num_proj]
    const int proj_size)
{
    int proj_id = blockIdx.y;
    int local_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_row >= proj_size) return;

    int base = proj_id * proj_size;
    int label = d_labels[d_sorted_indices[base + local_row]];

    if (label == 1)
        atomicAdd(&d_total_pos[proj_id], 1);
    else
        atomicAdd(&d_total_neg[proj_id], 1);
}

template<int STRIDE>
__global__ void ComputePrefixSums(
    const unsigned int* __restrict__ d_sorted_indices,  // [num_proj * proj_size]
    const unsigned int* __restrict__ d_labels,          // [num_rows]
    int* d_prefix_pos,                         // [num_proj * proj_size]
    int* d_prefix_neg,
    const int logical_rows,                         // [num_proj * proj_size]
    const int proj_size)
{
    int logical_row = threadIdx.x + blockIdx.x * blockDim.x;
    int row = logical_row * STRIDE;
    //Upper bound check
    if (row >= proj_size) return;
    int proj_id = blockIdx.y;
    int base = proj_id * proj_size;
    int base_out = proj_id * logical_rows;

    // Inclusive scan (serial for simplicity — parallel version recommended)
    int pos = 0, neg = 0;
    for (int i = 0; i < min(row + STRIDE, proj_size); ++i) {
        int idx = d_sorted_indices[base + i];
        if (d_labels[idx] == 1) pos++;
        else neg++;
    }

    d_prefix_pos[base_out + logical_row] = pos;
    d_prefix_neg[base_out + logical_row] = neg;
}

template<int STRIDE>
__global__ void GiniGainKernel(
    const int* __restrict__ d_prefix_pos,      // [num_proj * proj_size / STRIDE]
    const int* __restrict__ d_prefix_neg,      // [num_proj * proj_size / STRIDE]
    const int* __restrict__ d_total_pos,       // [num_proj]
    const int* __restrict__ d_total_neg,       // [num_proj]
    int* d_block_best_split,                   // [num_proj * num_blocks]
    float* d_block_best_gain,                  // [num_proj * num_blocks]
    const int proj_size, const int logical_rows)
{
    extern __shared__ float s_gain[];           // float  [blockDim.x]
    int* s_split = reinterpret_cast<int*>(&s_gain[blockDim.x]);

    int tid = threadIdx.x;
    int block_id = blockIdx.x;
    int proj_id = blockIdx.y;
    int base = proj_id * logical_rows;

    int total_pos = d_total_pos[proj_id];
    int total_neg = d_total_neg[proj_id];
    
    int logical_rows_per_block = (logical_rows + gridDim.x - 1 ) / gridDim.x;
    int logical_start = block_id * logical_rows_per_block;
    int logical_end   = min(logical_start + logical_rows_per_block, logical_rows);
    int logical_row   = logical_start + tid;              // 0..logical_end-1 per block
    if (logical_start >= logical_rows) return;
    bool in_range     = (logical_row < logical_end);
    float gain = -INFINITY;
    int split = -1;
    if (in_range) {
        int left_pos = d_prefix_pos[base + logical_row];
        int left_neg = d_prefix_neg[base + logical_row];
        int right_pos = total_pos - left_pos;
        int right_neg = total_neg - left_neg;

        float left_g = gini(left_pos, left_neg);
        float right_g = gini(right_pos, right_neg);
        float parent_g = gini(total_pos, total_neg);

        float left_weight = float(left_pos + left_neg) / float(total_pos + total_neg);
        float right_weight = float(right_pos + right_neg) / float(total_pos + total_neg);

        gain = parent_g - (left_weight * left_g + right_weight * right_g);
        split = min((logical_row + 1) * STRIDE, proj_size) - 1;
    }

    s_gain[tid] = gain;
    s_split[tid] = split;
    __syncthreads();

    if (tid == 0) {
        float bestGain  = -INFINITY;
        int   bestSplit = -1;
        for (int i = 0; i < logical_end - logical_start; ++i){
            if (s_gain[i] > bestGain) {
                bestGain  = s_gain[i];
                bestSplit = s_split[i];
            }
        }
        int out_idx = proj_id * gridDim.x + block_id;
        d_block_best_gain [out_idx] = bestGain;
        d_block_best_split[out_idx] = bestSplit;
    }
}

template<int STRIDE>
__global__ void EntropyGainKernel(
    const int* __restrict__ d_prefix_pos,      // [num_proj * proj_size / STRIDE]
    const int* __restrict__ d_prefix_neg,      // [num_proj * proj_size / STRIDE]
    const int* __restrict__ d_total_pos,       // [num_proj]
    const int* __restrict__ d_total_neg,       // [num_proj]
    int* d_block_best_split,                   // [num_proj * num_blocks]
    float* d_block_best_gain,                  // [num_proj * num_blocks]
    const int proj_size, const int logical_rows)
{
    extern __shared__ float s_gain[];           // float  [blockDim.x]
    int* s_split = reinterpret_cast<int*>(&s_gain[blockDim.x]);

    int tid = threadIdx.x;
    int block_id = blockIdx.x;
    int proj_id = blockIdx.y;
    int base = proj_id * logical_rows;

    int total_pos = d_total_pos[proj_id];
    int total_neg = d_total_neg[proj_id];
    
    int logical_rows_per_block = (logical_rows + gridDim.x - 1 ) / gridDim.x;
    int logical_start = block_id * logical_rows_per_block;
    int logical_end   = min(logical_start + logical_rows_per_block, logical_rows);
    int logical_row   = logical_start + tid;              // 0..logical_end-1 per block
    if (logical_start >= logical_rows) return;
    bool in_range     = (logical_row < logical_end);
    float gain = -INFINITY;
    int split = -1;
    if (in_range) {
        int left_pos = d_prefix_pos[base + logical_row];
        int left_neg = d_prefix_neg[base + logical_row];
        int right_pos = total_pos - left_pos;
        int right_neg = total_neg - left_neg;
        float left_e = entropy(left_pos, left_neg);
        float right_e = entropy(right_pos, right_neg);
        float parent = entropy(total_pos, total_neg);

        gain = parent - ((left_pos + left_neg) * left_e + (right_pos + right_neg) * right_e) / float(proj_size);
        split = min((logical_row + 1) * STRIDE, proj_size) - 1;
    }

    s_gain[tid] = gain;
    s_split[tid] = split;
    __syncthreads();

    if (tid == 0) {
        float bestGain  = -INFINITY;
        int   bestSplit = -1;
        for (int i = 0; i < logical_end - logical_start; ++i){
            if (s_gain[i] > bestGain) {
                bestGain  = s_gain[i];
                bestSplit = s_split[i];
            }
        }
        int out_idx = proj_id * gridDim.x + block_id;
        d_block_best_gain [out_idx] = bestGain;
        d_block_best_split[out_idx] = bestSplit;
    }
}

__global__ void FinalBestSplitReduction(
    const float* __restrict__ d_block_best_gain,   // [num_proj * num_blocks]
    const int* __restrict__ d_block_best_split,    // [num_proj * num_blocks]
    int* d_best_split,                             // [num_proj]
    float* d_best_gain,
    float* d_best_threshold,                       // [num_proj]
    const int num_blocks,
    const unsigned int* __restrict__ d_sorted_indices,  // [num_proj * proj_size]
    const float* __restrict__ d_col_add_projected,
    const int logical_rows  // [num_proj * proj_size]
)
{
    int proj_id = blockIdx.y;
    int block_idx = blockIdx.x; 

    if (threadIdx.x == 0) {
        int idx = proj_id * num_blocks + block_idx;   // element produced by this block
        float gain  = d_block_best_gain [idx];
        int   split = d_block_best_split[idx];

        float threshold = 0.5f * (d_col_add_projected[proj_id * logical_rows + split] + 
                           d_col_add_projected[proj_id * logical_rows + split + 1]);

        float old = atomicMaxFloat(&d_best_gain[proj_id], gain);
        if (gain > old && gain > 0.f) {              // we set the new max
            atomicExch(&d_best_split[proj_id], split);
            atomicExch(&d_best_threshold[proj_id], threshold);
        } else if (gain == 0.f && old == 0.f) {
            atomicExch(&d_best_threshold[proj_id], 0.0f);       // tie-breaking: choose lower threshold
        }
    }
}

void ExactSplit(
    unsigned int* d_sorted_indices,  // [num_proj * num_rows]
    const unsigned int* d_labels,          // [num_proj * num_rows]
    float* best_gain_out, // [num_proj], initial best gain values
    int* best_split_out, // [num_proj], initial best split values
    float* best_threshold_out,
    int* best_proj,
    const int num_rows,
    const int num_proj,
    float* d_col_add_projected,  // [num_proj * num_rows]
    const int comp_method
    )
{
    auto startWarmup = std::chrono::high_resolution_clock::now();
    warmupExact<<<1, 1>>>();
    cudaDeviceSynchronize();
    auto endWarmup = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> warmup_duration = endWarmup - startWarmup;
    printf("GPU Warmup Exact Split Time taken: %f ms\n", warmup_duration.count());

    constexpr int STRIDE = 1; // You can adjust STRIDE for # of elements for split computation
    const int blockSize = 256;

    // First compute total pos/neg for each projection
    int* d_total_pos;
    int* d_total_neg;
    cudaMalloc(&d_total_pos, sizeof(int) * num_proj);
    cudaMalloc(&d_total_neg, sizeof(int) * num_proj);
    // Initialize to zero
    cudaMemset(d_total_pos, 0, sizeof(int) * num_proj);
    cudaMemset(d_total_neg, 0, sizeof(int) * num_proj);

    const int logical_rows = (num_rows + STRIDE - 1) / STRIDE;
    int total_rows = num_proj * logical_rows;
    int* d_prefix_pos;
    int* d_prefix_neg;
    cudaMalloc(&d_prefix_pos, (total_rows * sizeof(int) ));
    cudaMalloc(&d_prefix_neg, (total_rows * sizeof(int) ));
    cudaMemset(d_prefix_pos, 0, total_rows * sizeof(int));
    cudaMemset(d_prefix_neg, 0, total_rows * sizeof(int));

    int dimX = (logical_rows + blockSize - 1) / blockSize;
    size_t shared_mem = sizeof(float) * blockSize + sizeof(int) * blockSize;
    int total_blocks = num_proj * dimX;
    int* d_block_best_split;
    float* d_block_best_gain;
    cudaMalloc(&d_block_best_split, total_blocks * sizeof(int));
    cudaMalloc(&d_block_best_gain, total_blocks * sizeof(float));
    cudaMemset(d_block_best_split, -1, total_blocks * sizeof(int));
    cudaMemset(d_block_best_gain, -1, total_blocks * sizeof(float));
    

    // Launch kernel
    
    const int gridX = (num_rows + blockSize - 1) / blockSize;
    const int gridY = num_proj;
    dim3 block(blockSize);
    dim3 grid(gridX, gridY);
    auto startA = std::chrono::high_resolution_clock::now();
    ComputeLabelTotals<<<grid, block>>>(
        d_sorted_indices,
        d_labels,
        d_total_pos,
        d_total_neg,
        num_rows
    );
    cudaDeviceSynchronize();
    auto endA = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsedA = endA - startA;
    printf("ComputeLabelTotals Exact elapsed time: %f ms\n", elapsedA.count());

    auto startB = std::chrono::high_resolution_clock::now();
    dim3 gridDim(dimX, num_proj);
    ComputePrefixSums<STRIDE><<<gridDim, block>>>(
    d_sorted_indices, d_labels, d_prefix_pos, d_prefix_neg, logical_rows, num_rows);
    cudaDeviceSynchronize();
    auto endB = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsedB = endB - startB;
    printf("ComputePrefixSums Exact elapsed time: %f ms\n", elapsedB.count());

    auto startC = std::chrono::high_resolution_clock::now();
    cudaError_t err;
    if (comp_method == 0) {
        EntropyGainKernel<STRIDE><<<gridDim, block, shared_mem>>>(
        d_prefix_pos, d_prefix_neg, d_total_pos, d_total_neg,
        d_block_best_split, d_block_best_gain, num_rows, logical_rows);
        err = cudaGetLastError();
        cudaDeviceSynchronize();
    } else {    
        GiniGainKernel<STRIDE><<<gridDim, block, shared_mem>>>(
        d_prefix_pos, d_prefix_neg, d_total_pos, d_total_neg,
        d_block_best_split, d_block_best_gain, num_rows, logical_rows);
        err = cudaGetLastError();
        cudaDeviceSynchronize();
    }
    auto endC = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsedC = endC - startC;
    //printf("GPU Exact Split Kernel elapsed time: %f ms\n", elapsedC.count());
    
    if (err != cudaSuccess)
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    
    err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("Post-sync CUDA error: %s\n", cudaGetErrorString(err));

 //Allocate device memory

    float* d_best_gain_out;
    int* d_best_split_out;
    float* d_best_threshold_out;
    cudaMalloc(&d_best_gain_out, num_proj * sizeof(float));
    cudaMalloc(&d_best_split_out, num_proj * sizeof(int));
    cudaMalloc(&d_best_threshold_out, num_proj * sizeof(float));
    cudaMemset(d_best_gain_out, -1, num_proj * sizeof(float));
    cudaMemset(d_best_split_out, -1, num_proj * sizeof(int));
    cudaMemset(d_best_threshold_out, -INFINITY, num_proj * sizeof(float));

    auto startD = std::chrono::high_resolution_clock::now();
    FinalBestSplitReduction<<<gridDim, block>>>(
    d_block_best_gain, d_block_best_split,
    d_best_split_out, d_best_gain_out, d_best_threshold_out, dimX, d_sorted_indices, d_col_add_projected, logical_rows);
    cudaDeviceSynchronize();
    auto endD = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsedD = endD - startD;
    //printf("FinalBestSplitReduction Exact elapsed time: %f ms\n", elapsedD.count());
    //printf("Total Exact elapsed time for exact split: %f ms\n", (elapsedA + elapsedB + elapsedC + elapsedD).count());
    

    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    //auto startCUB = std::chrono::high_resolution_clock::now();
    cub::KeyValuePair<int, float>* d_out;

    // Allocate output
    cudaMalloc(&d_out, sizeof(cub::KeyValuePair<int, float>));
    // Step 1: Get temp storage size
    cub::DeviceReduce::ArgMax(
        d_temp_storage, temp_storage_bytes,
        d_best_gain_out, d_out, num_proj
    );
    // Step 2: Allocate temp storage
    cudaMalloc(&d_temp_storage, temp_storage_bytes);
    // Step 3: Run ArgMax
    cub::DeviceReduce::ArgMax(
        d_temp_storage, temp_storage_bytes,
        d_best_gain_out, d_out, num_proj
    );

    cub::KeyValuePair<int, float> h_out;
    cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    *best_proj = h_out.key;
    *best_gain_out = h_out.value;
    cudaMemcpy(best_split_out, d_best_split_out + *best_proj, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(best_threshold_out, d_best_threshold_out + *best_proj, sizeof(float), cudaMemcpyDeviceToHost);
  
    cudaFree(d_out);
    cudaFree(d_temp_storage);


    // Cleanup
    cudaFree(d_total_pos);
    cudaFree(d_total_neg);
    cudaFree(d_best_split_out);
    cudaFree(d_best_gain_out);
    cudaFree(d_best_threshold_out);
    cudaFree(d_prefix_pos);
    cudaFree(d_prefix_neg);
    cudaFree(d_block_best_split);
    cudaFree(d_block_best_gain);
    cudaFree(d_col_add_projected);
    cudaFree(d_sorted_indices);
}