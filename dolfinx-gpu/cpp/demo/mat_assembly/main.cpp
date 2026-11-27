// Copyright (C) 2025 Chris Richardson
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#include <basix/finite-element.h>
#include <cmath>
#include <dolfinx.h>
#include <dolfinx/fem/Constant.h>
#include <dolfinx/io/XDMFFile.h>
#include <dolfinx/la/MatrixCSR.h>
#include <dolfinx/la/Vector.h>
#include <utility>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/inner_product.h>
#include <thrust/transform.h>

#include "../../include/gpu_geometry.h"
#include "../../include/hypre_gpu.hpp"

#include "laplacian.h"
#include "sparsity.h"

using namespace dolfinx;
using T = double;
using U = typename dolfinx::scalar_value_t<T>;

// The GPU matrix type used throughout this demo (also hypre_gpu::GPUMatrixCSR).
using GPUMat
    = dolfinx::la::MatrixCSR<T, thrust::device_vector<T>,
                             thrust::device_vector<std::int32_t>,
                             thrust::device_vector<std::int32_t>>;

// Add `shift` to the diagonal of every owned row (device). The bare Laplacian
// on a closed domain has a constant nullspace (singular), so a small positive
// shift makes it SPD/invertible and PCG + BoomerAMG well-posed. Columns within
// a row are sorted, so the diagonal (column == row) is found by binary search.
template <typename TT>
__global__ void shift_diagonal_kernel(
    TT* __restrict__ Avals, const std::int32_t* __restrict__ Acols,
    const std::int32_t* __restrict__ Arowptr, std::int32_t nrows, TT shift)
{
  std::int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= nrows)
    return;
  std::int32_t a = Arowptr[row], b = Arowptr[row + 1];
  while (a < b)
  {
    std::int32_t mid = a + (b - a) / 2;
    if (Acols[mid] < row)
      a = mid + 1;
    else
      b = mid;
  }
  if (a < Arowptr[row + 1] && Acols[a] == row)
    atomicAdd(&Avals[a], shift);
}

/// @brief Add a scalar to the diagonal of the owned rows of `A`.
template <typename TT>
void shift_diagonal(GPUMat& A, TT shift)
{
  std::int32_t nrows = A.num_owned_rows();
  const int block = 256;
  const int grid = (nrows + block - 1) / block;
  shift_diagonal_kernel<TT><<<grid, block>>>(
      A.values().data().get(), A.cols().data().get(),
      A.row_ptr().data().get(), nrows, shift);
  // Ensure the shift is visible before HYPRE reads the matrix.
#if defined(__HIPCC__)
  hipStreamSynchronize(0);
#else
  cudaDeviceSynchronize();
#endif
}

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  dolfinx::init_logging(argc, argv);

  {
    // Create mesh and function space
    auto mesh = std::make_shared<mesh::Mesh<U>>(mesh::create_box<U>(
        MPI_COMM_WORLD, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {50, 50, 50},
        mesh::CellType::tetrahedron, graph::partition_graph,
        mesh::GhostMode::shared_facet));

    int degree = 1;
    auto element = basix::create_element<U>(
        basix::element::family::P, basix::cell::type::tetrahedron, degree,
        basix::element::lagrange_variant::unset,
        basix::element::dpc_variant::unset, false);

    auto V
        = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(
            mesh, std::make_shared<fem::FiniteElement<U>>(element, 3)));

    // Create matrix data structure
    GPUDofMap<thrust::device_vector<std::int32_t>> gpu_dofmap(*(V->dofmap()));
    GPUSparsityPattern gpu_sparsity = create_sparsity(gpu_dofmap);
    auto A = dolfinx::la::MatrixCSR<T, thrust::device_vector<T>,
                                    thrust::device_vector<std::int32_t>,
                                    thrust::device_vector<std::int32_t>>(
        gpu_sparsity);

    // Copy mesh geometry to device, and select quadrature
    int qdegree = 1;
    GPUGeometry<thrust::device_vector<U>, thrust::device_vector<std::int32_t>>
        gpu_geom(mesh->geometry(), qdegree);
    std::size_t nq = gpu_geom.qweights().size();

    // Prepare on-device containers for computation at quadrature points
    int ncells = mesh->topology()->index_map(3)->size_local();
    std::cout << "ncells = " << ncells << ", nq = " << nq << "\n";
    thrust::device_vector<U> G6_data(6 * nq * ncells);
    thrust::device_vector<std::int32_t> cells(ncells);
    thrust::copy(thrust::make_counting_iterator(0),
                 thrust::make_counting_iterator(ncells), cells.begin());
    gpu_geom.compute_G6(G6_data, cells);

    // Tabulate basis for element
    auto shape = element.tabulate_shape(1, nq);
    std::vector<T> table(
        std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>()));
    std::vector<T> qpoints(gpu_geom.qpoints().size());
    thrust::copy(gpu_geom.qpoints().begin(), gpu_geom.qpoints().end(),
                 qpoints.begin());
    element.tabulate(1, std::span(qpoints), {nq, 3}, std::span(table));
    assert(shape.size() == 4);
    assert(shape[0] == 4);
    assert(shape[1] == nq);
    int ndofs = shape[2];
    assert(shape[3] == 1);

    std::cout << "Ndofs(element) = " << ndofs << "\n";

    // Copy basis function and derivatives at qpts to phi_data
    thrust::device_vector<T> phi_data(table.begin(), table.end());

    // Assemble Laplacian on-device
    {
      common::Timer ta("Assembly on device");
      assemble(A, phi_data, G6_data, gpu_dofmap.map(), cells, nq, ndofs);
    }
    T norm = thrust::inner_product(A.values().begin(), A.values().end(),
                                   A.values().begin(), 0.0);
    std::cout << "A.norm = " << norm << "\n";

    // Make the bare Laplacian invertible (constant nullspace) by a small
    // diagonal shift, then solve A u = b with HYPRE on the GPU (PCG +
    // BoomerAMG), importing the DOLFINx-GPU matrix into HYPRE device memory.
    {
      common::Timer tsolve("HYPRE solve on device");
      shift_diagonal(A, T(1e-2));

      const std::int32_t nown = A.num_owned_rows();
      // Any smooth right-hand side on device.
      thrust::device_vector<T> b(nown);
      thrust::fill(b.begin(), b.end(), T(1.0));

      hypre_gpu::enable_device();
      hypre_gpu::MatrixExport A_h(A);
      hypre_gpu::Solver solver(A_h);

      thrust::device_vector<T> u(nown);
      solver.solve(b, u);

      // Verify in the HYPRE space: relative residual ||A u - b|| / ||b||.
      thrust::device_vector<T> r(nown);
      solver.matvec(u, r);
      thrust::device_vector<T> diff(nown);
      thrust::transform(r.begin(), r.end(), b.begin(), diff.begin(),
                        thrust::minus<T>());
      std::vector<double> hnr2(1), hnb2(1);
      double nr2 = thrust::inner_product(diff.begin(), diff.end(),
                                         diff.begin(), T(0));
      double nb2 = thrust::inner_product(b.begin(), b.end(), b.begin(), T(0));
      hnr2[0] = nr2;
      hnb2[0] = nb2;
      MPI_Reduce(MPI_IN_PLACE, hnr2.data(), 1, MPI_DOUBLE, MPI_SUM, 0,
                 MPI_COMM_WORLD);
      MPI_Reduce(MPI_IN_PLACE, hnb2.data(), 1, MPI_DOUBLE, MPI_SUM, 0,
                 MPI_COMM_WORLD);
      const double relres
          = std::sqrt(hnr2[0]) / std::sqrt(hnb2[0]);

      if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
      {
        std::cout << "relative residual ||A u - b||/||b|| = " << relres
                  << "\n";
        std::cout << (relres < 1e-6 ? "PASS" : "FAIL") << "\n";
      }
    }

    dolfinx::list_timings(MPI_COMM_WORLD);
  }

  MPI_Finalize();

  return 0;
}
