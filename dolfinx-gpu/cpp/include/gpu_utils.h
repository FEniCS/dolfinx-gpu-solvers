// Copyright (C) 2023-2026 Igor A. Baratta, Chris N. Richardson, Joseph P. Dean,
// Garth N. Wells
// SPDX-License-Identifier:    MIT
//
// Vendor-agnostic CUDA/HIP helpers shared by the DOLFINx-GPU demos.
//
// Each demo previously carried its own small copy of the CUDA/HIP branching
// (elasticity/util.h, dg_convect/dg1_gpu.h, hypre_gpu.hpp,
// mat_assembly/main.cpp). This header centralises that so all demos share a
// single implementation:
//
//   gpuError_t               the platform error type (cudaError_t / hipError_t)
//   gpu_success              the platform "no error" value
//   gpu_error_string(err)    human-readable message for a platform error
//   device_synchronize()     synchronise the device; returns the platform error
//   check_device_last_error() most recent asynchronous device error
//   err_check(expr)          run a runtime call; print and abort on failure
//   deviceMemcpyToSymbol()   host -> __device__ symbol copy
//
// Must be included from a CUDA (nvcc) or HIP (hipcc) translation unit.

#pragma once

#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
using gpuError_t = cudaError_t;
constexpr gpuError_t gpu_success = cudaSuccess;
#define _gpu_device_synchronize() cudaDeviceSynchronize()
#define _gpu_last_error() cudaGetLastError()
#define _gpu_error_string(err) cudaGetErrorString(err)
#define _gpu_memcpy_to_symbol(sym, host, n)                                    \
  cudaMemcpyToSymbol((sym), (host), (n))
#elif defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
using gpuError_t = hipError_t;
constexpr gpuError_t gpu_success = hipSuccess;
#define _gpu_device_synchronize() hipDeviceSynchronize()
#define _gpu_last_error() hipGetLastError()
#define _gpu_error_string(err) hipGetErrorString(err)
#define _gpu_memcpy_to_symbol(sym, host, n)                                    \
  hipMemcpyToSymbol((sym), (host), (n))
#else
#error                                                                         \
    "gpu_utils.h must be included from a CUDA (__CUDACC__) or HIP (__HIPCC__) translation unit"
#endif

/// @brief Evaluate a CUDA/HIP runtime call; print the error and abort if it did
///        not succeed.
#define err_check(cmd)                                                         \
  do                                                                           \
  {                                                                            \
    gpuError_t _gpu_err_check = (cmd);                                         \
    if (_gpu_err_check != gpu_success)                                         \
    {                                                                          \
      printf("(%s:%d) GPU error: %s\n", __FILE__, __LINE__,                    \
             _gpu_error_string(_gpu_err_check));                               \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

/// @brief Synchronise the device. Returns the platform error code.
inline gpuError_t device_synchronize() { return _gpu_device_synchronize(); }

/// @brief Return the most recent asynchronous device error.
inline gpuError_t check_device_last_error() { return _gpu_last_error(); }

/// @brief Human-readable message for a platform error code.
inline const char* gpu_error_string(gpuError_t err)
{
  return _gpu_error_string(err);
}

/// @brief Copy `count` bytes from host `addr` into a `__device__` symbol.
#define deviceMemcpyToSymbol(symbol, addr, count)                              \
  _gpu_memcpy_to_symbol((symbol), (addr), (count))
