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


__global__ void warmupEW() {}

__global__ void ComputeMinMaxKernel(
    const float* __restrict__ d_col_add_projected,
    float* __restrict__ d_block_min,
    float* __restrict__ d_block_max,
    const int num_rows,
    const int num_proj
){
    extern __shared__ float shared[];
    float* shared_min = shared;
    float* shared_max = shared + blockDim.x;

    int proj_id = blockIdx.y;
    int tid     = threadIdx.x;
    if (proj_id >= num_proj) return;

    int base_idx = proj_id * num_rows;

    float local_min = FLT_MAX;
    float local_max = -FLT_MAX;

    // strided loop over rows
    for (int i = blockIdx.x * blockDim.x + tid; i < num_rows; i += gridDim.x * blockDim.x) {
        float val = d_col_add_projected[base_idx + i];
        local_min = fminf(local_min, val);
        local_max = fmaxf(local_max, val);
    }

    // store per-thread local min/max in shared
    shared_min[tid] = local_min;
    shared_max[tid] = local_max;
    __syncthreads();

    // block-wide reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_min[tid] = fminf(shared_min[tid], shared_min[tid + stride]);
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + stride]);
        }
        __syncthreads();
    }

    // write block result
    if (tid == 0) {
        int idx = proj_id * gridDim.x + blockIdx.x;
        d_block_min[idx] = shared_min[0];
        d_block_max[idx] = shared_max[0];
    }
}

__global__ void FinalMinMaxKernel(
    const float* __restrict__ d_block_min,
    const float* __restrict__ d_block_max,
    float* __restrict__ d_min_vals,
    float* __restrict__ d_max_vals,
    float* __restrict__ d_bin_widths,
    const int num_blocks,
    const int num_proj,
    const int num_bins
) {
    int proj_id = blockIdx.x;
    if (proj_id >= num_proj) return;

    float min_val = FLT_MAX;
    float max_val = -FLT_MAX;

    // sequential reduction across all blocks of this projection
    for (int i = 0; i < num_blocks; ++i) {
        int idx = proj_id * num_blocks + i;
        min_val = fminf(min_val, d_block_min[idx]);
        max_val = fmaxf(max_val, d_block_max[idx]);
    }

    d_min_vals[proj_id] = min_val;
    d_max_vals[proj_id] = max_val;
    d_bin_widths[proj_id] = (max_val > min_val)
                            ? (max_val - min_val) / (float)num_bins
                            : 1.0f;
}


__global__ void BuildHistogramEqualWidthKernel(
    const float* __restrict__ d_attributes, //attributes
    const unsigned int*__restrict__ d_row_indices, //selected examples
    const unsigned int* __restrict__ d_labels,
    int* d_hist_class0,          // [num_samples], values 0 or 1
    int* d_hist_class1,           // [NUM_BINS], count of
    int* d_hist_class2, 
    const float* d_min_vals,
    const float* d_max_vals,
    const float* d_bin_widths,
    const int num_rows,
    const int num_proj,
    const int num_bins //candidate_splits
)
{
    extern __shared__ int shared_mem[];
    int proj_id = blockIdx.y;
    if (proj_id >= num_proj) return;
  
    // 1. Put zeroes in shared histogram
    for (int i = threadIdx.x; i < 3 * (num_bins + 1); i += blockDim.x)
        shared_mem[i] = 0;
    __syncthreads();

    float min_val = d_min_vals[proj_id];
    float max_val = d_max_vals[proj_id];
    float bin_width = d_bin_widths[proj_id];

    const std::size_t col_offset = std::size_t(proj_id) * num_rows;
    const int stride = blockDim.x * gridDim.x;
    const int tid    = threadIdx.x + blockIdx.x * blockDim.x;

    for (int i = tid; i < num_rows; i += stride) {
        float val   = d_attributes[col_offset + i];      
        unsigned int   label = d_labels[d_row_indices[i]];  
     
        int bin = (val >= max_val - 0.5 * bin_width) //splitting at the last threshold
                  ? (num_bins)
                  : round((val - min_val) / bin_width);//have total num_bins + 1

        if (label == 1) {
            atomicAdd(&shared_mem[num_bins + 1 + bin], 1); 
        } 
        else if (label == 2) {
            atomicAdd(&shared_mem[2 * (num_bins + 1) + bin], 1);
        }
        else {
            atomicAdd(&shared_mem[bin], 1);
        }
    }
    __syncthreads();
  
    int offset =  proj_id * (num_bins + 1);
    for (int i = threadIdx.x; i <= num_bins; i += blockDim.x) {
        atomicAdd(&d_hist_class1[offset + i], shared_mem[num_bins + 1 + i]);
        atomicAdd(&d_hist_class2[offset + i], shared_mem[2 * (num_bins + 1) + i ]);
        atomicAdd(&d_hist_class0[offset + i], shared_mem[i]);
    } 
}

void EqualWidthHistogram (const float* __restrict__ d_col_add_projected, //attributes
                          const unsigned int* __restrict__ d_selected_examples, //selected examples
                          const unsigned int* __restrict__ d_global_labels_data,
                          float** d_min_vals_out,
                          float** d_max_vals_out,
                          float** d_bin_widths_out,
                          int** d_hist_class0_out,
                          int** d_hist_class1_out,
                          int** d_hist_class2_out,
                          const int num_rows, //selected_examples.size()
                          const int num_bins,
                          const int num_proj
                          )
    {
    auto startWarmup = std::chrono::high_resolution_clock::now();    
    warmupEW<<<1, 1>>>(); // Warmup kernel
    cudaDeviceSynchronize();
    auto endWarmup = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> durationWarmup = endWarmup - startWarmup;
    printf("GPU Warmup Equal Width Histogram Time taken: %f ms\n", durationWarmup.count());

    const int BLOCK = 256;
    int grid_x = (num_rows + BLOCK - 1) / BLOCK;
    const int total_blocks = num_proj * grid_x;

    //////////////////////////Allocate Device Memory/////////////////////////////////////////
    auto startAlloc = std::chrono::high_resolution_clock::now();
    float* d_min_vals;
    float* d_max_vals;          
    float* d_bin_widths;
    cudaMalloc(&d_min_vals, num_proj * sizeof(float));
    cudaMalloc(&d_max_vals, num_proj * sizeof(float));
    cudaMalloc(&d_bin_widths, num_proj * sizeof(float));
    *d_min_vals_out = d_min_vals;
    *d_max_vals_out = d_max_vals;
    *d_bin_widths_out = d_bin_widths;

    float* d_block_min;
    float* d_block_max;
    cudaMalloc(&d_block_min, total_blocks * sizeof(float));  // Allocate intermediate buffers
    cudaMalloc(&d_block_max, total_blocks * sizeof(float));  // Allocate intermediate buffers

    int* d_hist_class0;
    int* d_hist_class1;
    int* d_hist_class2;
    cudaMalloc(&d_hist_class0, num_proj * (num_bins + 1) * sizeof(int));
    cudaMalloc(&d_hist_class1, num_proj * (num_bins + 1) * sizeof(int));
    cudaMalloc(&d_hist_class2, num_proj * (num_bins + 1) * sizeof(int));
    cudaMemset(d_hist_class0, 0, num_proj * (num_bins + 1) * sizeof(int));
    cudaMemset(d_hist_class1, 0, num_proj * (num_bins + 1) * sizeof(int));
    cudaMemset(d_hist_class2, 0, num_proj * (num_bins + 1) * sizeof(int));
    *d_hist_class0_out = d_hist_class0;
    *d_hist_class1_out = d_hist_class1;
    *d_hist_class2_out = d_hist_class2;
    auto endAlloc = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> durationAlloc = endAlloc - startAlloc;
    printf("Elapsed time for device memory allocation Equal Width Histogram binning: %f ms\n", durationAlloc.count());
    //////////////////////////Allocate Device Memory done/////////////////////////////////////////

    //////////////////////////ComputeMinMax///////////////////////////////////////////////////////
    auto startFindMinMax = std::chrono::high_resolution_clock::now();
    int grid_y = num_proj;
    dim3 grid(grid_x, grid_y);
    size_t shmem = 2 * BLOCK * sizeof(float);
    // auto startA = std::chrono::high_resolution_clock::now();
    // Launch Pass 1: Find min/max per block per projection
    ComputeMinMaxKernel<<<grid, BLOCK, shmem>>>(d_col_add_projected,
                                                d_block_min,
                                                d_block_max,
                                                num_rows,
                                                num_proj);
    cudaError_t err0 = cudaGetLastError();
    cudaDeviceSynchronize();
    // auto endA = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<double, std::milli> durationA = endA - startA;
    // printf("Elapsed time for ComputeMinMaxKernel: %f ms\n", durationA.count());
    if (err0 != cudaSuccess) {
        printf("Kernel launch failed min/max Equal Width: %s\n", cudaGetErrorString(err0));
    };
    std::vector<float> h_min_vals(num_proj);
    std::vector<float> h_max_vals(num_proj);
    std::vector<float> h_bin_widths(num_proj);

    ////ComputeMinMaxKernel done//////////////////////////////////////////////////////////////
    // Launch Pass 2: final reduction per projection
    //auto startB = std::chrono::high_resolution_clock::now();
    FinalMinMaxKernel<<<num_proj, 1>>>(
        d_block_min,
        d_block_max,
        d_min_vals,
        d_max_vals,
        d_bin_widths,
        grid_x,
        num_proj,
        num_bins
    );
    cudaError_t err1 = cudaGetLastError();
    cudaDeviceSynchronize();
    // auto endB = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<double, std::milli> durationB = endB - startB;
    // printf("Elapsed time for finding min/max: %f ms\n", durationB.count());
    auto endFindMinMax = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> durationFindMinMax = endFindMinMax - startFindMinMax;
    printf("Elapsed time for FindMinMaxKernel Equal Width: %f ms\n", durationFindMinMax.count());

    if (err1 != cudaSuccess) {
        printf("Kernel launch failed min/max Equal Width: %s\n", cudaGetErrorString(err1));
    }

    ///////////////////////BuildHistogramEqualWidthKernel/////////////////////////////////////////
 
    auto startHist = std::chrono::high_resolution_clock::now();
    int threads_per_block_hist = num_bins + 1;
    //printf("threads_per_block_hist: %d\n", threads_per_block_hist);
    int num_elements_per_thread = 1;
    int blocks_per_grid_hist = (num_rows/num_elements_per_thread + threads_per_block_hist - 1) / threads_per_block_hist;
    //printf("blocks_per_grid_hist: %d\n", blocks_per_grid_hist);
    dim3 grid_hist(blocks_per_grid_hist, num_proj); //single dimension grid/projection
    //printf("grid_hist: (%d, %d)\n", grid_hist.x, grid_hist.y);
    int sharedMemSize = 3 * (num_bins + 1) * sizeof(int); // For Hist 0, Hist 1, and Hist 2
    BuildHistogramEqualWidthKernel<<<grid_hist, threads_per_block_hist, sharedMemSize>>>(d_col_add_projected, d_selected_examples, d_global_labels_data,
                                                                             d_hist_class0, d_hist_class1, d_hist_class2,
                                                                             d_min_vals, d_max_vals, d_bin_widths,
                                                                             num_rows, num_proj, num_bins);
    cudaError_t err2 = cudaGetLastError();
    cudaDeviceSynchronize();
    auto endHist = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> durationHist = endHist - startHist;
    printf("Elapsed time for BuildHistogramEqualWidthKernel: %f ms\n", durationHist.count());

    if (err2 != cudaSuccess) {
        printf("Kernel launch failed histogram binning Equal Width: %s\n", cudaGetErrorString(err2));
    }

    // Cleanup
    cudaFree(d_block_min);
    cudaFree(d_block_max);
    cudaFree(d_max_vals);
    cudaFree((void *)d_selected_examples);
    cudaFree((void *)d_col_add_projected);
}
    ///////////////////////BuildHistogramEqualWidthKernel done/////////////////////////////////////////


__global__ void FindBestGiniSplitKernel(
    const int* hist_class0,
    const int* hist_class1,
    const float* min_vals,
    const float* bin_widths,
    const int num_proj,
    const int num_bins,
    float* gini_out_per_bin_per_proj,
    int* best_bin_out, // per proj
    float* best_gini_gain_out, // per proj
    float* best_threshold_out,
    int* num_pos_examples_out)  // per proj
{
    int proj_id = blockIdx.y;   
    int bin_id  = threadIdx.x + blockIdx.x * blockDim.x;

    // Only evaluate splits between bins, not after the last bin
    if (proj_id >= num_proj) return;
    if (bin_id >= num_bins - 1) return;

    int base_idx = proj_id * num_bins;

    // Compute total class counts (redundantly across threads)
    // Total class is same for all projections
    int total_class0 = 0;
    int total_class1 = 0;
    for (int i = 0; i < num_bins; ++i) {
        total_class0 += hist_class0[i];
        total_class1 += hist_class1[i];
    }

    // Compute left class counts for this split point
    int left_class0 = 0;
    int left_class1 = 0;
    for (int i = 0; i <= bin_id; ++i) {
        left_class0 += hist_class0[base_idx + i];
        left_class1 += hist_class1[base_idx + i];
    }

    int right_class0 = total_class0 - left_class0;
    int right_class1 = total_class1 - left_class1;

    int left_total  = left_class0 + left_class1;
    int right_total = right_class0 + right_class1;

    float gini_left = 1.0f - powf((float)left_class0 / max(left_total, 1), 2.0f)
                           - powf((float)left_class1 / max(left_total, 1), 2.0f);
    float gini_right = 1.0f - powf((float)right_class0 / max(right_total, 1), 2.0f)
                            - powf((float)right_class1 / max(right_total, 1), 2.0f);

    float total = total_class0 + total_class1;
    float p0 = (float)total_class0 / max(total, 1.0f);
    float p1 = (float)total_class1 / max(total, 1.0f);
    float gini_before = 1.0f - p0 * p0 - p1 * p1;

    float weighted_gini = (left_total * gini_left + right_total * gini_right) / max(total, 1.0f);
    float gini_gain = gini_before - weighted_gini;

    // Store per-thread result in global memory
    // just index it right so it can store the result for each bin per projection
    gini_out_per_bin_per_proj[base_idx + bin_id] = gini_gain;

    __syncthreads();

    // Thread 0 finds best split for this projection
    // TO DO : Optimize this reduction, potentially use parallel reduction
    if (bin_id == 0) {
        float best_gain = -1.0f;
        int best_bin = -1;
        for (int i = 0; i < num_bins - 1; ++i) {
            float gain = gini_out_per_bin_per_proj[base_idx + i];
            // if (gain > best_gain) {
            //     best_gain = gain;
            //     best_bin = i; // Change here to match ydf convention
            // }
            if (gain > best_gain + 1e-9f) {          // 1e-9f = ε  (choose a tolerance)
                best_gain = gain;
                best_bin  = i;
            } else if (fabs(gain - best_gain) <= 1e-9f) {
                // gains are equal within ε : choose a fixed rule,
                // e.g. take the RIGHTMOST split (or the LEFTMOST)
                best_bin = max(best_bin, i);         // rightmost
                // best_bin = min(best_bin, i);      // leftmost
            }
        }
        best_bin_out[proj_id] = best_bin;
        best_gini_gain_out[proj_id] = best_gain;
        best_threshold_out[proj_id] = (best_bin + 0.5) * bin_widths[proj_id] + min_vals[proj_id]; // If needed, change here to match ydf convention
    }
    __syncthreads();

    if (bin_id == best_bin_out[proj_id]) {
        num_pos_examples_out[proj_id] = total_class0 + total_class1 - left_total;
    }
}

__global__ void FindBestEntropySplitKernel(
    const int* hist_class0,
    const int* hist_class1,
    const float* min_vals,
    const float* bin_widths,
    const int num_proj,
    const int num_bins,
    float* entropy_out_per_bin_per_proj,
    int* best_bin_out, // per proj
    float* best_entropy_gain_out, // per proj
    float* best_threshold_out,
    int* num_pos_examples_out)  // per proj
{
    int proj_id = blockIdx.y;   
    int bin_id  = threadIdx.x + blockIdx.x * blockDim.x;

    // Only evaluate splits between bins, not after the last bin
    if (proj_id >= num_proj) return;
    if (bin_id >= num_bins) return;

    int base_idx = proj_id * num_bins;

    // Compute total class counts (redundantly across threads)
    // Total class is same for all projections
    int total_class0 = 0;
    int total_class1 = 0;
    for (int i = 0; i < num_bins; ++i) {
        total_class0 += hist_class0[i];
        total_class1 += hist_class1[i];
    }

    // Compute left class counts for this split point
    int left_class0 = 0;
    int left_class1 = 0;
    for (int i = 0; i <= bin_id; ++i) {
        left_class0 += hist_class0[base_idx + i];
        left_class1 += hist_class1[base_idx + i];
    }

    int right_class0 = total_class0 - left_class0;
    int right_class1 = total_class1 - left_class1;

    int left_total  = left_class0 + left_class1;
    int right_total = right_class0 + right_class1;
    float total = total_class0 + total_class1;

    // Entropy helper
    auto entropy = [](float c0, float c1) {
        float total = c0 + c1;
        if (total == 0.0f) return 0.0f;
        float p0 = c0 / total;
        float p1 = c1 / total;
        float e0 = (p0 > 0.0f) ? -p0 * logf(p0) : 0.0f;
        float e1 = (p1 > 0.0f) ? -p1 * logf(p1) : 0.0f;
        return e0 + e1;
    };

    float entropy_left = entropy((float)left_class0, (float)left_class1);
    float entropy_right = entropy((float)right_class0, (float)right_class1);
    float entropy_before = entropy((float)total_class0, (float)total_class1);

    float weighted_entropy = (left_total * entropy_left + right_total * entropy_right) / max(total, 1.0f);
    float entropy_gain = entropy_before - weighted_entropy;


    // Store per-thread result in global memory
    // just index it right so it can store the result for each bin per projection
    entropy_out_per_bin_per_proj[base_idx + bin_id] = entropy_gain;

    __syncthreads();

    // Thread 0 finds best split for this projection
    // TO DO : Optimize this reduction, potentially use parallel reduction
    if (bin_id == 0) {
        float best_gain = -1.0f;
        int best_bin = -1;
        for (int i = 0; i < num_bins - 1; ++i) {
            float gain = entropy_out_per_bin_per_proj[base_idx + i];
            // if (gain > best_gain) {
            //     best_gain = gain;
            //     best_bin = i; // Change here to match ydf convention
            // }
            if (gain > best_gain + 1e-9f) {          // 1e-9f = ε  (choose a tolerance)
                best_gain = gain;
                best_bin  = i;
            } else if (fabs(gain - best_gain) <= 1e-9f) {
                // gains are equal within ε : choose a fixed rule,
                // e.g. take the RIGHTMOST split (or the LEFTMOST)
                best_bin = max(best_bin, i);         // rightmost
                // best_bin = min(best_bin, i);      // leftmost
            }
        }
       
        best_bin_out[proj_id] = best_bin;
        best_entropy_gain_out[proj_id] = best_gain;
        best_threshold_out[proj_id] = (best_bin + 0.5) * bin_widths[proj_id] + min_vals[proj_id]; // If needed, change here to match ydf convention
    }
    __syncthreads();

    if (bin_id == best_bin_out[proj_id]) {
        num_pos_examples_out[proj_id] = total_class0 + total_class1 - left_total;
    }
}

void EqualWidthSplit (const int* d_hist_class0,
                      const int* d_hist_class1,
                      const int* d_hist_class2,
                      const float* d_min_vals,
                      const float* d_bin_widths,
                      const int num_proj,
                      const int num_bins, //total_bins
                      const int num_rows,
                      int* best_proj,
                      int* best_bin_out,
                      float* best_gain_out,
                      float* best_threshold_out,
                      int* num_pos_examples_out,
                      double& elapsed_ms,
                      const bool verbose,
                      const int comp_method //0: entropy, 1: gini
                    )
{
    auto startMalloc = std::chrono::high_resolution_clock::now();
    int* d_best_bin_out;
    float* d_best_gain_out;
    float* d_best_threshold_out;
    float* d_out_per_bin_per_proj;
    int* d_num_pos_examples_out;
    cudaMalloc(&d_best_bin_out, num_proj * sizeof(int));
    cudaMalloc(&d_best_gain_out, num_proj * sizeof(float));
    cudaMalloc(&d_best_threshold_out, num_proj * sizeof(float));
    cudaMalloc(&d_out_per_bin_per_proj, num_proj * (num_bins) * sizeof(float)); // Store Entropy gain for each bin (except last)
    cudaMalloc(&d_num_pos_examples_out, num_proj * sizeof(int));
    auto endMalloc = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> durationMalloc = endMalloc - startMalloc;
    printf("Elapsed time for device memory allocation Equal Width: %f ms\n", durationMalloc.count());

    int threads_per_block_split = 256;
    int blocks_per_grid_split = (num_bins + threads_per_block_split - 1) / threads_per_block_split; // +1 to ensure we have enough blocks to cover all bins
    printf("blocks_per_grid_split: %d\n", blocks_per_grid_split);
    dim3 grid_split(blocks_per_grid_split, num_proj);
    dim3 block_split(threads_per_block_split);

    auto start = std::chrono::high_resolution_clock::now();
    cudaError_t err3;
    if (comp_method == 0) {       
        FindBestEntropySplitKernel<<<grid_split, block_split>>>(
            d_hist_class0, d_hist_class1, d_min_vals, d_bin_widths, num_proj, num_bins,
            d_out_per_bin_per_proj,
            d_best_bin_out, d_best_gain_out,
            d_best_threshold_out, d_num_pos_examples_out);
        err3 = cudaGetLastError();
        cudaDeviceSynchronize();
    }
    else {
        FindBestGiniSplitKernel<<<grid_split, block_split>>>(
            d_hist_class0, d_hist_class1, d_min_vals, d_bin_widths, num_proj, num_bins,
            d_out_per_bin_per_proj,
            d_best_bin_out, d_best_gain_out,
            d_best_threshold_out, d_num_pos_examples_out);
        err3 = cudaGetLastError();
        cudaDeviceSynchronize();
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    elapsed_ms += duration.count();
    printf("Elapsed time for Equal Width Kernel: %f ms\n", duration.count());

    if (err3 != cudaSuccess) {
    printf("Kernel launch failed Equal Width Split: %s\n", cudaGetErrorString(err3));
    }
    auto startFindBestEntropy = std::chrono::high_resolution_clock::now();  
    // Copy results from device to host
    cudaMemcpy(best_bin_out, d_best_bin_out, num_proj * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(best_threshold_out, d_best_threshold_out, num_proj * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(best_gain_out, d_best_gain_out, num_proj * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(num_pos_examples_out, d_num_pos_examples_out, num_proj * sizeof(int), cudaMemcpyDeviceToHost);           

    float best_gain = -FLT_MAX;
    for (int i = 0; i < num_proj; ++i) {
        //printf("Gain[%d] = %f\n", i, best_gain_out[i]);
        if (best_gain_out[i] > best_gain) {
            best_gain = best_gain_out[i];
            *best_proj = i;
        }
    }
    cudaFree((void *)d_hist_class0);
    cudaFree((void *)d_hist_class1);
    cudaFree((void *)d_hist_class2);
    cudaFree((void *)d_min_vals);
    cudaFree((void *)d_bin_widths);
    cudaFree(d_best_bin_out);
    cudaFree(d_best_gain_out);
    cudaFree(d_best_threshold_out);
    cudaFree(d_out_per_bin_per_proj);
    cudaFree(d_num_pos_examples_out);
    auto endFindBestEntropy = std::chrono::high_resolution_clock::now();  
    std::chrono::duration<double, std::milli> durationFindBestEntropy = endFindBestEntropy - startFindBestEntropy;
    printf("Elapsed time for copying best Equal Width split results to host + 10 cudaFree: %f ms\n", durationFindBestEntropy.count());
}