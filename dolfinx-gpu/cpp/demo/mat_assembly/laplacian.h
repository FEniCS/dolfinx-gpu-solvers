// Copyright (C) 2025 Chris Richardson
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#pragma once

#include <assert.h>
#include <cstdint>
#include <cstdio>
#include <dolfinx/la/MatrixCSR.h>

namespace detail
{
/// @brief Assemble element matrix for Laplacian operator into global CSR.
///
/// 3-D thread block: (x, y, z) = (row dof, col dof, cell slot).
/// A block of (4, 4, 16) = 256 threads covers 16 cells of P1 tet.
/// For the final (possibly partial) block, threads with
/// threadIdx.z beyond the valid cells exit before any memory access.
///
/// @tparam T Scalar type
/// @tparam CELLS_PER_BLOCK Number of cell slots in the z-dimension
template <typename T, int CELLS_PER_BLOCK = 16>
__global__ void laplacian_matinsert(
    T* __restrict__ Avals, const std::int32_t* __restrict__ Acols,
    const std::int32_t* __restrict__ Arowptr, const T* __restrict__ phi_data,
    const T* __restrict__ G_entity, const std::int32_t* __restrict__ cell_dofs,
    const int* __restrict__ cells, int ncells, int nq, int ndofs)
{
  const int tx = threadIdx.x;  // row dof i
  const int ty = threadIdx.y;  // col dof j

  // Final block: threads for cells beyond ncells exit immediately.
  const int global_cell = blockIdx.x * CELLS_PER_BLOCK + threadIdx.z;
  if (global_cell >= ncells)
    return;

  const int cell_id = cells[global_cell];

  const T* dphix = phi_data + nq * ndofs;
  const T* dphiy = phi_data + 2 * nq * ndofs;
  const T* dphiz = phi_data + 3 * nq * ndofs;

  T Atmp = 0.0;
  for (int iq = 0; iq < nq; ++iq)
  {
    const int g_offset = cell_id * nq * 6 + iq;
    const T G0 = G_entity[g_offset + 0 * nq];
    const T G1 = G_entity[g_offset + 1 * nq];
    const T G2 = G_entity[g_offset + 2 * nq];
    const T G3 = G_entity[g_offset + 3 * nq];
    const T G4 = G_entity[g_offset + 4 * nq];
    const T G5 = G_entity[g_offset + 5 * nq];

    const int i = iq * ndofs + tx;
    const int j = iq * ndofs + ty;

    Atmp += dphix[i] * dphix[j] * G0 + dphix[i] * dphiy[j] * G1
            + dphix[i] * dphiz[j] * G2;
    Atmp += dphiy[i] * dphix[j] * G1 + dphiy[i] * dphiy[j] * G3
            + dphiy[i] * dphiz[j] * G4;
    Atmp += dphiz[i] * dphix[j] * G2 + dphiz[i] * dphiy[j] * G4
            + dphiz[i] * dphiz[j] * G5;
  }

  // Scatter into CSR
  const int row = cell_dofs[cell_id * ndofs + tx];
  const int col = cell_dofs[cell_id * ndofs + ty];

  // Binary search in sorted row
  int lo = Arowptr[row], hi = Arowptr[row + 1];
  while (lo < hi)
  {
    const int mid = lo + (hi - lo) / 2;
    if (Acols[mid] < col)
      lo = mid + 1;
    else
      hi = mid;
  }
  // Acols[lo] == col (guaranteed by sparsity pattern)
  atomicAdd(&Avals[lo], Atmp);
}
} // namespace detail

/// @brief Assemble Laplacian into a CSR matrix (multi-cell per block).
///
/// Launch configuration: block = (ndofs, ndofs, CELLS_PER_BLOCK),
/// grid = ceil(ncells / CELLS_PER_BLOCK).
/// For P1 tet (ndofs=4, CELLS_PER_BLOCK=16): 4×4×16 = 256 threads/block.
///
/// @tparam T Scalar type
/// @tparam CELLS_PER_BLOCK Cells per block (default 16)
template <typename T, typename ContainerT, typename ContainerI,
          int CELLS_PER_BLOCK = 16>
void assemble(dolfinx::la::MatrixCSR<T, ContainerT, ContainerI, ContainerI>& A,
              const ContainerT& phi_data, const ContainerT& G,
              const ContainerI& cell_dofs, const ContainerI& cells, int nq,
              int ndofs)
{
  const int ncells = static_cast<int>(cells.size());
  const int nblocks = (ncells + CELLS_PER_BLOCK - 1) / CELLS_PER_BLOCK;

  dim3 block(ndofs, ndofs, CELLS_PER_BLOCK);
  dim3 grid(nblocks);

  detail::laplacian_matinsert<T, CELLS_PER_BLOCK><<<grid, block>>>(
      A.values().data().get(), A.cols().data().get(), A.row_ptr().data().get(),
      phi_data.data().get(), G.data().get(), cell_dofs.data().get(),
      cells.data().get(), ncells, nq, ndofs);
}
