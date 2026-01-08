#include "gpu_init.hpp"

#include <cuda_runtime.h>
#include <iostream>

// Optional libraries ------------------------------------------------
#include <cublas_v2.h>
//#include <cudnn.h>
// other GPU libs (cuFFT, NCCL, …) can be included the same way
// -------------------------------------------------------------------

void Check(cudaError_t s, const char* what) {
  if (s != cudaSuccess) {
    std::cerr << "CUDA error in " << what << ": "
              << cudaGetErrorString(s) << '\n';
    std::exit(EXIT_FAILURE);
  }
}

// template <typename T>
// void CheckLib(T status, const char* what);

// template <>
// void CheckLib<cublasStatus_t>(cublasStatus_t s, const char* what) {
//   if (s != CUBLAS_STATUS_SUCCESS) {
//     std::cerr << "cuBLAS error in " << what << ": " << s << '\n';
//     std::exit(EXIT_FAILURE);
//   }
// }

// template <>
// void CheckLib<cudnnStatus_t>(cudnnStatus_t s, const char* what) {
//   if (s != CUDNN_STATUS_SUCCESS) {
//     std::cerr << "cuDNN error in " << what << ": "
//               << cudnnGetErrorString(s) << '\n';
//     std::exit(EXIT_FAILURE);
//   }
// }

void GpuInit(int device_id) {
  // 1. Pick device (will implicitly create the primary context).
  Check(cudaSetDevice(device_id), "cudaSetDevice");

  // 2. The canonical trick to make the runtime bring up the context.
  Check(cudaFree(0), "cudaFree(0)");   // no-op but forces init

  // // 3. Optionally, initialise libraries you will later use.
  // cublasHandle_t cublas;
  // CheckLib(cublasCreate(&cublas), "cublasCreate");
  // // do a tiny op to force JIT of kernels / constants
  // float dummy;
  // CheckLib(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST),
  //          "cublasSetPointerMode");
  // cublasDestroy(cublas);

  // cudnnHandle_t cudnn;
  // CheckLib(cudnnCreate(&cudnn), "cudnnCreate");
  // cudnnDestroy(cudnn);

  // 4. Final synchronise so that when the function returns, the GPU is
  //    ready and there is no pending work.
  Check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::cout << "GPU initialisation done on device " << device_id << ".\n";
}

