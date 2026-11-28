// Copyright(C) 2023-2026 Igor A. Baratta, Chris N. Richardson, Joseph P. Dean,
// Garth N. Wells, Arwa Fathy
// SPDX-License-Identifier:    MIT
//
// Elasticity-demo thrust scatter/gather helpers (formerly in util.h). The
// vendor-agnostic CUDA/HIP runtime + error helpers these used to define now
// live in the shared include/gpu_utils.h.
//
// Must be included from a CUDA (nvcc) or HIP (hipcc) translation unit
// (scatter_add_kernel uses device built-ins + atomicAdd).

#pragma once

#include <cstddef>
#include <cstdint>

#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/memory.h>
#include <thrust/scatter.h>

#include "../../include/gpu_utils.h"

struct device_pack
{
  template <typename IndexIt, typename InputIt, typename OutputIt>
  void operator()(IndexIt idx_first, IndexIt idx_last, InputIt in_first,
                  OutputIt out_first)
  {
    thrust::gather(thrust::device, idx_first, idx_last, in_first, out_first);
  }
};

struct device_unpack
{
  template <typename IndexIt, typename InputIt, typename OutputIt>
  void operator()(IndexIt idx_first, IndexIt idx_last, InputIt in_first,
                  OutputIt out_first)
  {
    const std::size_t n = idx_last - idx_first;
    thrust::scatter(thrust::device, in_first, in_first + n, idx_first,
                    out_first);
  }
};

struct device_get_ptr
{
  template <typename Container>
  auto operator()(Container& x) const
  {
    return thrust::raw_pointer_cast(x.data());
  }
};

template <typename T>
__global__ void scatter_add_kernel(T* output, const T* input,
                                   const std::int32_t* indices, std::size_t n)
{
  const std::size_t i
      = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (i < n)
  {
    const std::int32_t idx = indices[i];
    atomicAdd(&output[idx], input[i]);
  }
};

struct device_unpack_add
{
  template <typename IndexIt, typename InputIt, typename OutputIt>
  void operator()(IndexIt idx_first, IndexIt idx_last, InputIt in_first,
                  OutputIt out_first) const
  {
    const std::size_t n = idx_last - idx_first;

    if (n == 0)
      return;

    const auto* indicies = thrust::raw_pointer_cast(&*idx_first);
    const auto* input = thrust::raw_pointer_cast(&*in_first);
    auto* output = thrust::raw_pointer_cast(&*out_first);

    constexpr int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    scatter_add_kernel<<<num_blocks, block_size>>>(output, input, indicies, n);
  }
};

template <typename Vector>
void scatter_fwd(Vector& x)
{
  x.scatter_fwd_begin(device_pack{}, device_get_ptr{});
  x.scatter_fwd_end(device_unpack{});
}

template <typename Vector>
void scatter_rev_add(Vector& x)
{
  x.scatter_rev_begin(device_pack{}, device_get_ptr{});
  x.scatter_rev_end(device_unpack_add{});
}
