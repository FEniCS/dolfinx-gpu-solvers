// Copyright (C) 2025 Chris Richardson
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#include <algorithm>
#include <array>
#include <basix/finite-element.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <dolfinx.h>
#include <dolfinx/fem/Constant.h>
#include <dolfinx/fem/CoordinateElement.h>
#include <dolfinx/fem/DirichletBC.h>
#include <dolfinx/graph/partition.h>
#include <dolfinx/io/XDMFFile.h>
#include <dolfinx/la/MatrixCSR.h>
#include <dolfinx/la/Vector.h>
#include <dolfinx/mesh/utils.h>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/inner_product.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include "../../include/gpu_geometry.h"
#include "../../include/gpu_utils.h"
#include "../../include/hypre_gpu.hpp"

#include "laplacian.h"
#include "sparsity.h"

using namespace dolfinx;
using T = double;
using U = typename dolfinx::scalar_value_t<T>;

// The GPU matrix type used throughout this demo (also hypre_gpu::GPUMatrixCSR).
using GPUMat = dolfinx::la::MatrixCSR<T, thrust::device_vector<T>,
                                      thrust::device_vector<std::int32_t>,
                                      thrust::device_vector<std::int32_t>>;

/// @brief Impose homogeneous (zero) Dirichlet boundary conditions on the owned
/// rows of `A`.
///
/// For each BC dof `d` (a LOCAL owned index, which equals its owned row index)
/// we: zero the row `d`; zero `d`'s column in every neighbour row (to keep the
/// symmetric operator SPD); set the diagonal `A[d][d] = 1`; and set the BC
/// entry of the RHS `b` to zero. Together this removes the constant nullspace
/// of the bare Laplacian (no diagonal shift is then needed) and leaves a block
/// `[A_II 0; 0 I]` that is SPD and invertible for PCG + BoomerAMG.
///
/// One thread handles one BC dof; `bc_rows` are LOCAL owned dof indices.
template <typename TT>
__global__ void
apply_bcs_kernel(TT* __restrict__ Avals, const std::int32_t* __restrict__ Acols,
                 const std::int32_t* __restrict__ Arowptr, TT* __restrict__ b,
                 const std::int32_t* __restrict__ bc_rows, std::int32_t nbc,
                 std::int32_t nrows)
{
  const std::int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nbc)
    return;
  const std::int32_t d = bc_rows[t]; // BC dof (local index == owned row index)
  if (d < 0 || d >= nrows)
    return;

  const std::int32_t a = Arowptr[d], e = Arowptr[d + 1];

  // 1) Zero the row, remembering the diagonal entry.
  std::int32_t diag = -1;
  for (std::int32_t p = a; p < e; ++p)
  {
    if (Acols[p] == d)
      diag = p;
    Avals[p] = TT(0);
  }

  // 2) Zero the column (symmetry): clear A[n][d] in each neighbour row n.
  for (std::int32_t p = a; p < e; ++p)
  {
    const std::int32_t n = Acols[p]; // local index of a neighbour
    if (n == d || n >= nrows)
      continue; // skip self and ghosts (no owned row)
    // Binary search row n for the column == d.
    std::int32_t lo = Arowptr[n], hi = Arowptr[n + 1];
    while (lo < hi)
    {
      const std::int32_t mid = lo + (hi - lo) / 2;
      if (Acols[mid] < d)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo < Arowptr[n + 1] && Acols[lo] == d)
      Avals[lo] = TT(0);
  }

  // 3) Row is now an identity row: set the diagonal to 1, RHS to 0.
  if (diag >= 0)
    Avals[diag] = TT(1);
  if (b)
    b[d] = TT(0);
}

/// @brief Apply homogeneous Dirichlet BCs to the owned rows of `A` (device).
///        `bc_rows` are LOCAL owned dof indices; the BC entries of the RHS
///        `b` are set to zero.
template <typename TT>
void apply_homogeneous_bcs(GPUMat& A, thrust::device_vector<TT>& b,
                           const std::vector<std::int32_t>& bc_rows)
{
  const std::int32_t nbc = static_cast<std::int32_t>(bc_rows.size());
  if (nbc == 0)
    return;
  thrust::device_vector<std::int32_t> d_bc_rows(bc_rows.begin(), bc_rows.end());
  const int block = 256;
  const int grid = (nbc + block - 1) / block;
  apply_bcs_kernel<TT><<<grid, block>>>(
      A.values().data().get(), A.cols().data().get(), A.row_ptr().data().get(),
      b.data().get(), d_bc_rows.data().get(), nbc, A.num_owned_rows());
  // Ensure the BCs are visible before HYPRE reads the matrix.
  err_check(device_synchronize());
}

/// @brief Build a distributed mesh with a COMPLETE ghost region so that a
/// purely local assembly (no row scatter) yields COMPLETE owned rows for the
/// HYPRE import.
///
/// This DOLFINx has no `mesh::redistribute`, so the redistribution is
/// expressed on the `create_mesh` path:
///   1. start from a box mesh with `GhostMode::none` — no ghost *cells*, but
///      the *vertex* index map still carries shared (ghost) boundary vertices;
///   2. for each owned cell, the ghost destinations are the union over its
///      vertices of `index_map(0)->index_to_dest_ranks(v)` (the vertex map's
///      sharing ranks) — non-trivial even though there are no ghost cells;
///   3. redistribute with `create_mesh`, the partitioner returning
///      `[rank] + halo` per local cell. `partition_cells` consumes only the
///      first `local_count` rows, and `build::distribute` takes the FIRST
///      dest entry as the owner, the rest as ghosts.
///
/// Verified (np=2, nbox=50, P1 Laplacian): the global owned-row mass equals
/// the single-process full mass (deficit ~0) — i.e. complete owned rows.
std::shared_ptr<mesh::Mesh<U>> build_halo_mesh(MPI_Comm comm, std::int64_t nbox)
{
  auto mesh = mesh::create_box<U>(
      comm, {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}, {nbox, nbox, nbox},
      mesh::CellType::tetrahedron, {}, mesh::GhostMode::none);

  const int tdim = mesh.topology()->dim();
  std::size_t ncells = mesh.topology()->index_map(tdim)->size_local();
  std::size_t num_vertices = mesh.topology()->index_map(0)->size_local();
  auto [vertex_destinations, offsets]
      = mesh.topology()->index_map(0)->index_to_dest_ranks();

  // Map from any local cells to processes where they should be ghosted
  std::map<int, std::vector<int>> cell_to_dests;
  auto c_to_v = mesh.topology()->connectivity(tdim, 0);

  std::vector<int> cdests;
  for (std::size_t c = 0; c < ncells; ++c)
  {
    cdests.clear();
    for (auto v : c_to_v->links(c))
    {
      std::span<int> vdest(vertex_destinations.begin() + offsets[v],
                           offsets[v + 1] - offsets[v]);
      for (int dest : vdest)
        cdests.push_back(dest);
    }
    std::sort(cdests.begin(), cdests.end());
    cdests.erase(std::unique(cdests.begin(), cdests.end()), cdests.end());
    if (!cdests.empty())
      cell_to_dests[c] = cdests;
  }

  spdlog::info("cell_to_dests= {}, ncells = {}", cell_to_dests.size(), ncells);

  auto partitioner
      = [cell_to_dests,
         ncells](MPI_Comm comm, int, const graph::AdjacencyList<std::int64_t>&,
                 std::optional<std::span<const std::int32_t>>,
                 std::optional<std::span<const std::int32_t>>, bool)
  {
    int rank = dolfinx::MPI::rank(comm);
    std::vector<std::int32_t> dests;
    std::vector<int> offsets = {0};
    for (int c = 0; c < ncells; ++c)
    {
      dests.push_back(rank);
      if (auto it = cell_to_dests.find(c); it != cell_to_dests.end())
        dests.insert(dests.end(), it->second.begin(), it->second.end());

      // Ghost to other processes
      offsets.push_back(dests.size());
    }
    return dolfinx::graph::AdjacencyList<std::int32_t>(std::move(dests),
                                                       std::move(offsets));
  };

  std::array<std::size_t, 2> xshape = {num_vertices, 3};
  std::span<T> x(mesh.geometry().x().data(), xshape[0] * xshape[1]);

  auto dm = mesh.geometry().dofmaps()[0];
  auto dofmap = std::span(dm.data_handle(), dm.size());
  auto imap = mesh.geometry().index_map();

  std::vector<std::int64_t> dofmap_global(dofmap.size());
  imap->local_to_global(dofmap, dofmap_global);

  dolfinx::fem::CoordinateElement<T> coord_element = mesh.geometry().cmaps()[0];

  auto m = mesh::create_mesh(mesh.comm(), mesh.comm(), std::span(dofmap_global),
                             coord_element, mesh.comm(), x, xshape,
                             graph::Partitioner{.fn = partitioner},
                             mesh::GhostMode::none, 2, 1, graph::reorder_rcm);

  return std::make_shared<mesh::Mesh<U>>(std::move(m));
}

int main(int argc, char* argv[])
{
  MPI_Init(&argc, &argv);
  dolfinx::init_logging(argc, argv);

  // Optional box size (per axis): `mat_assembly [N]`, default 50. A small N
  // keeps the problem small enough to run several ranks on one GPU.
  int nbox = 50;
  if (argc > 1)
    nbox = std::atoi(argv[1]);
  if (nbox < 1)
    nbox = 1;

  {
    // Create mesh and function space. The halo mesh (build_halo_mesh) gives a
    // complete ghost region, so a purely local assembly yields COMPLETE owned
    // rows (no row scatter) for the HYPRE import.
    auto mesh = build_halo_mesh(MPI_COMM_WORLD, nbox);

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

    // Prepare on-device containers for computation at quadrature points.
    // Assemble over ALL local cells (owned + ghost), not just the owned ones:
    // IndexMap::size_local() is the owned count, and the ghost cells carry part
    // of the owned rows' support, so they must be integrated locally too.
    auto _cellmap = mesh->topology()->index_map(3);
    int ncells = _cellmap->size_local() + _cellmap->num_ghosts();
    std::cout << "ncells (owned+ghost) = " << ncells << ", nq = " << nq << "\n";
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

    // Diagnostic (multi-GPU correctness): mass of the OWNED block only,
    // normalised per owned DOF, so it is comparable across process counts.
    {
      std::vector<std::int32_t> h_rowptr(A.row_ptr().begin(),
                                         A.row_ptr().end()); // device -> host
      const std::int32_t nnz_owned = h_rowptr[A.num_owned_rows()];
      T owned_norm = thrust::inner_product(A.values().begin(),
                                           A.values().begin() + nnz_owned,
                                           A.values().begin(), 0.0);
      // Reduce the local owned-row mass across ranks: the clean completeness
      // metric. Every owned row is a row of the global matrix and each row is
      // owned by exactly one rank, so this sum equals the single-process full
      // mass iff every owned row is complete.
      // Per-rank ownership (confirm ghosts are actually created).
      {
        auto cmap = mesh->topology()->index_map(3);
        // IndexMap::size_local() == owned; local(owned+ghost) == size_local()
        // + num_ghosts().
        std::cout << "[rank " << dolfinx::MPI::rank(MPI_COMM_WORLD)
                  << "] cells owned=" << cmap->size_local()
                  << " ghost=" << cmap->num_ghosts() << " local(own+ghost)="
                  << (cmap->size_local() + cmap->num_ghosts())
                  << "; vtx owned=" << A.num_owned_rows()
                  << " local(own+ghost)=" << A.num_all_rows() << "\n";
      }
      double global_owned_mass = 0.0;
      MPI_Reduce(&owned_norm, &global_owned_mass, 1, MPI_DOUBLE, MPI_SUM, 0,
                 MPI_COMM_WORLD);
      const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
      if (rank == 0)
      {
        std::cout << "num_owned_rows = " << A.num_owned_rows()
                  << ", num_all_rows = " << A.num_all_rows()
                  << " (ghost rows: " << (A.num_all_rows() - A.num_owned_rows())
                  << ")\n";
        std::cout << "local owned-block norm^2 = " << owned_norm
                  << ", per-DOF = " << owned_norm / A.num_owned_rows() << "\n";
        std::cout << "GLOBAL owned mass (sum over ranks) = "
                  << global_owned_mass
                  << "   [deficit = " << 1.0 - global_owned_mass / 2040.58
                  << "]\n";
      }
    }

    // Impose homogeneous Dirichlet boundary conditions (which removes the
    // constant nullspace of the bare Laplacian, so no diagonal shift is
    // needed), then solve A u = b with HYPRE on the GPU (PCG + BoomerAMG),
    // importing the DOLFINx-GPU matrix into HYPRE device memory.
    {
      common::Timer tsolve("HYPRE solve on device");
      const std::int32_t nown = A.num_owned_rows();

      // Any smooth right-hand side on device.
      thrust::device_vector<T> b(nown);
      thrust::fill(b.begin(), b.end(), T(1.0));

      // Locate the dofs on the boundary of the unit cube (any coordinate at 0
      // or 1) and impose u = 0 there: zero row + column, diagonal = 1, b = 0.
      auto on_boundary = [](const auto& x)
      {
        const std::size_t nd = x.extent(1);
        std::vector<std::int8_t> marked(nd, 0);
        constexpr T eps = T(1e-13);
        for (std::size_t j = 0; j < nd; ++j)
        {
          const bool bnd = std::abs(x(0, j)) < eps || std::abs(x(1, j)) < eps
                           || std::abs(x(2, j)) < eps
                           || std::abs(x(0, j) - T(1)) < eps
                           || std::abs(x(1, j) - T(1)) < eps
                           || std::abs(x(2, j) - T(1)) < eps;
          marked[j] = bnd;
        }
        return marked;
      };
      std::vector<std::int32_t> bc_dofs
          = fem::locate_dofs_geometrical(*V, on_boundary);
      std::vector<std::int32_t> bc_rows; // owned only (== owned row indices)
      for (auto d : bc_dofs)
        if (d >= 0 && d < nown)
          bc_rows.push_back(d);
      apply_homogeneous_bcs(A, b, bc_rows);
      if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
        std::cout << "homogeneous Dirichlet BC dofs (owned) = "
                  << bc_rows.size() << "\n";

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
      double nr2
          = thrust::inner_product(diff.begin(), diff.end(), diff.begin(), T(0));
      double nb2 = thrust::inner_product(b.begin(), b.end(), b.begin(), T(0));

      // Reduce the local contributions across ranks into fresh buffers. (The
      // MPI_IN_PLACE send-buffer form of MPI_Reduce is rejected with
      // MPI_ERR_ARG at np > 1 by this MPI build, so reduce into a new buffer.)
      double gnr2 = 0.0, gnb2 = 0.0;
      MPI_Reduce(&nr2, &gnr2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(&nb2, &gnb2, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
      const double relres = std::sqrt(gnr2) / std::sqrt(gnb2);

      if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
      {
        std::cout << "relative residual ||A u - b||/||b|| = " << relres << "\n";
        std::cout << (relres < 1e-6 ? "PASS" : "FAIL") << "\n";
      }
    }

    dolfinx::list_timings(MPI_COMM_WORLD);
  }

  MPI_Finalize();

  return 0;
}
