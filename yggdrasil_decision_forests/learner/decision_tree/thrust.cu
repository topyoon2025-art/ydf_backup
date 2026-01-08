#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <iostream>
#include <cuda_runtime.h>
#include <chrono>
#include "thrust.hpp"

__global__ void warmupThrust() {}

void ThrustSortIndicesOnly(float* d_proj_values, unsigned int* d_row_ids, int num_rows, int num_proj) {
    auto startWarmup = std::chrono::high_resolution_clock::now();
    warmupThrust<<<1, 1>>>();
    cudaDeviceSynchronize();
    auto endWarmup = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsedWarmup = endWarmup - startWarmup;
    printf("GPU Warmup Thrust Sort Time taken: %f ms\n", elapsedWarmup.count());

    auto start = std::chrono::high_resolution_clock::now();
    for (int k = 0; k < num_proj; ++k)
    {
        const int offset = k * num_rows;
        // keys  : projection values
        thrust::device_ptr<float>        keys_begin (d_proj_values + offset);
        // values: the row indices we want to permute with the keys
        thrust::device_ptr<unsigned int> vals_begin (d_row_ids + offset);

        // stable_sort the keys; move the indices with them
        thrust::stable_sort_by_key(thrust::device, keys_begin,
                                   keys_begin + num_rows,
                                   vals_begin);
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;
    //printf("ThrustSortIndicesOnly elapsed time: %f ms\n", elapsed.count());  

    // Free device memory
    // cudaFree(d_proj_values);
    // cudaFree(d_row_ids);
     
}
