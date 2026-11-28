// Copyright (C) 2026
//
// DOLFINx-GPU `la::MatrixCSR` (thrust::device_vector-backed) -> HYPRE solve
// path ("Option C", GPU): bulk-import the owned CSR block into a
// HYPRE_ParCSRMatrix that lives in DEVICE memory through the public HYPRE IJ
// interface, then PCG or GMRES + BoomerAMG on device, and read the owned
// part of the solution back into a thrust::device_vector. No PETSc in the
// path.
//
// This is the GPU counterpart of the host `hypre_direct.hpp`. The main
// differences from the host path:
//   * HYPRE objects are created in DEVICE memory: the IJ import uses
//     HYPRE_IJMatrixInitialize_v2(ij, HYPRE_MEMORY_DEVICE) (and the _v2
//     vector equivalent) instead of HYPRE_IJMatrixInitialize, and the
//     SetValues arrays passed afterwards are DEVICE pointers.
//   * DOLFINx stores LOCAL column indices, so the local->global gather, the
//     per-row entry counts and the global row indices are computed on device
//     with small __global__ kernels (this codebase's established pattern; the
//     local->global table comes from the column IndexMap, copied host->device
//     once).
//   * HYPRE is told to execute on device: HYPRE_SetExecutionPolicy(
//     HYPRE_EXEC_DEVICE).
//
// Requirements:
//   * A HYPRE build with GPU support (HYPRE_ENABLE_CUDA) so
//     HYPRE_MEMORY_DEVICE / HYPRE_EXEC_DEVICE are functional.
//   * Thrust (CUDA) or rocThrust (HIP). This header MUST be included from a
//     CUDA (__CUDACC__) or HIP (__HIPCC__) translation unit (it defines
//     __global__ kernels and uses <<<>>> launch syntax).
//   * The DOLFINx MatrixCSR instantiated with thrust::device_vector
//     containers (as in the mat_assembly demo).
//
// HYPRE return-code note: as in hypre_direct.hpp, HYPRE's IJ return codes
// are a sticky global flag (non-zero even on success), so we do NOT gate on
// them; we validate the resulting object (non-null + expected global size)
// and rely on HYPRE aborting internally with a message on a real failure,
// plus the caller's residual check for solver convergence.

#pragma once

#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>

// Vendor-agnostic CUDA/HIP runtime header + sync/error helpers, shared with
// the other demos. Must be included from a CUDA (nvcc) or HIP (hipcc)
// translation unit (enforced by gpu_utils.h).
#include "gpu_utils.h"

/// Synchronise the device and abort with a message on error.
#define HGP_SYNC() err_check(device_synchronize())

#include <thrust/device_vector.h>
#include <thrust/copy.h>

#include <dolfinx/common/IndexMap.h>
#include <dolfinx/la/MatrixCSR.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace hypre_gpu
{

// HYPRE_Real is double. HYPRE_BigInt is 64-bit when HYPRE_BIGINT, else int.
using Scalar = double;
using DeviceScalar = thrust::device_vector<Scalar>;
using DeviceInt32 = thrust::device_vector<std::int32_t>;
using DeviceBig = thrust::device_vector<HYPRE_BigInt>;

// The GPU DOLFINx matrix we accept: scalar double values with int32
// cols/rowptr, all thrust::device_vector-backed (matches mat_assembly).
using GPUMatrixCSR
    = dolfinx::la::MatrixCSR<Scalar, DeviceScalar, DeviceInt32, DeviceInt32>;

/// @brief Tell HYPRE to execute on and store in device memory (global policy;
///        call once before creating HYPRE objects). Also invoked by Solver.
inline void enable_device()
{
  HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
  HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
}

namespace detail
{
constexpr std::int32_t kBlock = 256;
inline std::int32_t grid_for(std::int32_t n)
{
  return (n + kBlock - 1) / kBlock;
}

/// @brief out[i] = gtable[local[i]]  (local->global column gather)
__global__ void gather_cols(HYPRE_BigInt* out, const std::int32_t* local,
                            const HYPRE_BigInt* gtable, std::int32_t n)
{
  const std::int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = gtable[local[i]];
}

/// @brief out[i] = rowptr[i+1] - rowptr[i]  (per-row entry count)
__global__ void row_sizes(HYPRE_Int* out, const std::int32_t* rp,
                          std::int32_t n)
{
  const std::int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = (HYPRE_Int)(rp[i + 1] - rp[i]);
}

/// @brief out[i] = first + i  (contiguous global index range)
__global__ void iota_big(HYPRE_BigInt* out, HYPRE_BigInt first,
                         std::int32_t n)
{
  const std::int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = first + i;
}
} // namespace detail

/// @brief Owns a HYPRE_ParCSRMatrix in device memory, bulk-imported from a
///        DOLFINx-GPU MatrixCSR (Option C, via the IJ interface).
///
/// Supported: scalar (block-size-1) matrices, which is what the GPU assembly
/// demos produce. A block-valued matrix would need the same bs^2 scalar
/// expansion as the host path, done on device.
class MatrixExport
{
public:
  /// @param A DOLFINx-GPU matrix, fully assembled (owned rows present).
  explicit MatrixExport(const GPUMatrixCSR& A) : _comm(A.comm())
  {
    const auto map0 = A.index_map(0);
    const auto map1 = A.index_map(1);
    const auto bs = A.block_size();
    if (bs[0] != bs[1])
      throw std::invalid_argument("Non-square block size not supported");
    if (bs[0] != 1)
      throw std::invalid_argument(
          "hypre_gpu::MatrixExport currently supports scalar (block-size-1) "
          "matrices only");

    const HYPRE_BigInt first = map0->local_range()[0];
    const std::int32_t m = A.num_owned_rows();
    const HYPRE_BigInt global = map0->size_global();

    _first_dof = static_cast<std::size_t>(first);
    _owned_dofs = static_cast<std::size_t>(m);
    _global_dofs = static_cast<std::size_t>(global);

    const DeviceScalar& dvals = A.values();
    const DeviceInt32& drp = A.row_ptr();
    const DeviceInt32& dcols_local = A.cols();
    _dvals_dev = dvals.data().get();

    // Owned nnz = row_ptr[m] (owned rows are [0, m)); read one element host.
    std::int32_t nnz_owned = 0;
    thrust::copy(drp.begin() + static_cast<std::size_t>(m),
                 drp.begin() + static_cast<std::size_t>(m) + 1, &nnz_owned);
    if (nnz_owned < 0
        || static_cast<std::size_t>(nnz_owned) > dvals.size())
      throw std::runtime_error("owned nnz inconsistent with value array");
    const std::int32_t nnz = nnz_owned;

    // Local->global table: host int64 vector from the column index map,
    // copied to device once.
    const std::vector<std::int64_t> gtable_host = map1->global_indices();
    _gtable.assign(gtable_host.begin(), gtable_host.end());
    const HYPRE_BigInt* gtable_dev = _gtable.data().get();

    // Device arrays consumed by the IJ import (all on the default stream).
    _dcols_global.resize(nnz);
    detail::gather_cols<<<detail::grid_for(nnz), detail::kBlock>>>(
        _dcols_global.data().get(), dcols_local.data().get(), gtable_dev, nnz);

    _drow_sizes.resize(m);
    detail::row_sizes<<<detail::grid_for(m), detail::kBlock>>>(
        _drow_sizes.data().get(), drp.data().get(), m);

    _drows.resize(m);
    detail::iota_big<<<detail::grid_for(m), detail::kBlock>>>(
        _drows.data().get(), first, m);

    // Make the prep visible to HYPRE (which reads on the default stream).
    HGP_SYNC();

    // -- Import via the IJ interface into DEVICE memory ---------------------
    // Canonical HYPRE sequence (hypre ex5.c / PETSc's HYPRE_IJ wrapper):
    //   Create -> SetObjectType(PARCSR) -> Initialize(_v2, DEVICE)
    //          -> SetValues -> Assemble -> GetObject.
    // SetObjectType and Initialize are mandatory (they allocate the
    // underlying ParCSR); Initialize_v2 selects the memory location.
    // Create takes each process's OWN contiguous GLOBAL row range
    // [lower, upper] (upper inclusive).
    const HYPRE_BigInt i_lo = _first_dof;
    const HYPRE_BigInt i_hi = _first_dof + _owned_dofs - 1;
    HYPRE_IJMatrixCreate(_comm, i_lo, i_hi, i_lo, i_hi, &_ij);
    if (!_ij)
      throw std::runtime_error("HYPRE_IJMatrixCreate returned no matrix");
    HYPRE_IJMatrixSetObjectType(_ij, HYPRE_PARCSR);
    HYPRE_IJMatrixInitialize_v2(_ij, HYPRE_MEMORY_DEVICE);
    // All four arrays below are DEVICE pointers (device-initialized object).
    HYPRE_IJMatrixSetValues(_ij, static_cast<HYPRE_Int>(_owned_dofs),
                            _drow_sizes.data().get(), _drows.data().get(),
                            _dcols_global.data().get(), _dvals_dev);
    HYPRE_IJMatrixAssemble(_ij);

    void* obj = nullptr;
    HYPRE_IJMatrixGetObject(_ij, &obj);
    if (!obj)
      throw std::runtime_error("HYPRE IJ->ParCSR import failed (null object)");
    _A = static_cast<HYPRE_ParCSRMatrix>(obj);
    HYPRE_BigInt gM = 0, gN = 0;
    HYPRE_ParCSRMatrixGetDims(_A, &gM, &gN);
    if (gM != static_cast<HYPRE_BigInt>(_global_dofs)
        || gN != static_cast<HYPRE_BigInt>(_global_dofs))
      throw std::runtime_error("HYPRE ParCSR global size mismatch after import");
  }

  MatrixExport(const MatrixExport&) = delete;
  MatrixExport& operator=(const MatrixExport&) = delete;
  ~MatrixExport()
  {
    // The IJ object owns the ParCSR; destroying it frees both.
    if (_ij)
      HYPRE_IJMatrixDestroy(_ij);
  }

  /// HYPRE ParCSR object (valid as long as this object lives).
  HYPRE_ParCSRMatrix object() const { return _A; }

  /// MPI communicator.
  MPI_Comm comm() const { return _comm; }

  /// Global size of the vector space (scalar DOFs; == blocks here).
  std::size_t global_dofs() const { return _global_dofs; }

  /// Global index of the first locally owned DOF.
  std::size_t first_dof() const { return _first_dof; }

  /// Number of locally owned DOFs.
  std::size_t owned_dofs() const { return _owned_dofs; }

private:
  MPI_Comm _comm = MPI_COMM_NULL;
  HYPRE_IJMatrix _ij = nullptr;
  HYPRE_ParCSRMatrix _A = nullptr;
  std::size_t _global_dofs = 0;
  std::size_t _first_dof = 0;
  std::size_t _owned_dofs = 0;
  // Device arrays consumed by the IJ import; must outlive Assemble.
  DeviceBig _gtable;
  DeviceBig _dcols_global;
  thrust::device_vector<HYPRE_Int> _drow_sizes;
  DeviceBig _drows;
  const Scalar* _dvals_dev = nullptr;
};

/// @brief A HYPRE ParVector in device memory, filled from (and read back to)
///        a thrust::device_vector (owned entries).
class VectorExport
{
public:
  /// @param A Exported matrix (sizes/layout only are used).
  explicit VectorExport(const MatrixExport& A)
      : _comm(A.comm()), _first(A.first_dof()), _owned(A.owned_dofs())
  {
    const HYPRE_BigInt j_lo = static_cast<HYPRE_BigInt>(_first);
    const HYPRE_BigInt j_hi = j_lo + static_cast<HYPRE_BigInt>(_owned) - 1;
    HYPRE_IJVectorCreate(_comm, j_lo, j_hi, &_ijv);
    if (!_ijv)
      throw std::runtime_error("HYPRE_IJVectorCreate returned no vector");
    HYPRE_IJVectorSetObjectType(_ijv, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize_v2(_ijv, HYPRE_MEMORY_DEVICE);
    void* obj = nullptr;
    HYPRE_IJVectorGetObject(_ijv, &obj);
    if (!obj)
      throw std::runtime_error("HYPRE IJ->ParVector import failed (null object)");
    _v = static_cast<HYPRE_ParVector>(obj);

    // Global indices of the owned entries (contiguous range), on device.
    _dindices.resize(_owned);
    detail::iota_big<<<detail::grid_for(static_cast<std::int32_t>(_owned)),
                       detail::kBlock>>>(_dindices.data().get(), j_lo,
                                         static_cast<std::int32_t>(_owned));
    HGP_SYNC();
  }

  VectorExport(const VectorExport&) = delete;
  VectorExport& operator=(const VectorExport&) = delete;
  ~VectorExport()
  {
    if (_ijv)
      HYPRE_IJVectorDestroy(_ijv);
  }

  HYPRE_ParVector object() const { return _v; }

  /// @brief Load the owned part of a device vector into this one.
  void set(const DeviceScalar& x)
  {
    if (x.size() < _owned)
      throw std::invalid_argument("vector does not cover all owned DOFs");
    HYPRE_IJVectorSetValues(_ijv, static_cast<HYPRE_Int>(_owned),
                            _dindices.data().get(), x.data().get());
    HYPRE_IJVectorAssemble(_ijv);
  }

  /// @brief Write the owned part of this vector back to a device vector.
  void get(DeviceScalar& x) const
  {
    if (x.size() < _owned)
      x.resize(_owned);
    HYPRE_ParVectorGetValues(
        _v, static_cast<HYPRE_Int>(_owned),
        const_cast<HYPRE_BigInt*>(_dindices.data().get()), x.data().get());
  }

private:
  MPI_Comm _comm = MPI_COMM_NULL;
  HYPRE_IJVector _ijv = nullptr;
  HYPRE_ParVector _v = nullptr;
  std::size_t _first = 0;
  std::size_t _owned = 0;
  DeviceBig _dindices;
};

/// @brief Iterative solver for an exported matrix: PCG or GMRES with
///        BoomerAMG as preconditioner (or BoomerAMG standalone), on device.
class Solver
{
public:
  enum class Krylov
  {
    none,  ///< BoomerAMG used as a standalone solver
    cg,    ///< Preconditioned CG (SPD) + BoomerAMG
    gmres  ///< GMRES (nonsymmetric) + BoomerAMG
  };

  struct Options
  {
    Krylov krylov;                  ///< Krylov method (cg/gmres/none)
    int max_iter;                   ///< Krylov iterations (or AMG-internal)
    double rtol;                    ///< relative tolerance
    int print_level;                ///< HYPRE print level
    int amg_interpolation;          ///< BoomerAMG interp type (14 = GPU-suitable)
    double amg_strong_threshold;    ///< BoomerAMG strong-connection threshold

    // Explicit default constructor (a brace-init default argument, `= {}`, is
    // rejected by the CUDA front-end in this build).
    Options()
        : krylov(Krylov::cg), max_iter(500), rtol(1e-10), print_level(1),
          amg_interpolation(14), amg_strong_threshold(0.05)
    {
    }
  };

  /// @param A Exported matrix. Must outlive the solver.
  explicit Solver(const MatrixExport& A, Options options = Options())
      : _A(A.object()), _b(A), _x(A)
  {
    // Route HYPRE to device execution/memory (global policy; idempotent).
    enable_device();

    HYPRE_Solver amg = nullptr;
    HYPRE_BoomerAMGCreate(&amg);
    if (!amg)
      throw std::runtime_error("HYPRE_BoomerAMGCreate returned no solver");
    _amg = amg;
    HYPRE_BoomerAMGSetPrintLevel(_amg, 0);
    HYPRE_BoomerAMGSetInterpType(_amg, options.amg_interpolation);
    HYPRE_BoomerAMGSetStrongThreshold(_amg, options.amg_strong_threshold);

    HYPRE_Solver kry = nullptr;
    if (options.krylov == Krylov::cg)
    {
      // BoomerAMG as preconditioner: no internal iteration.
      HYPRE_BoomerAMGSetTol(_amg, 0.0);
      HYPRE_ParCSRPCGCreate(A.comm(), &kry);
      if (!kry)
        throw std::runtime_error("HYPRE_ParCSRPCGCreate returned no solver");
      _kry = kry;
      HYPRE_ParCSRPCGSetTol(_kry, options.rtol);
      HYPRE_ParCSRPCGSetMaxIter(_kry, options.max_iter);
      HYPRE_ParCSRPCGSetPrintLevel(_kry, options.print_level);
      HYPRE_ParCSRPCGSetPrecond(_kry, HYPRE_BoomerAMGSolve,
                                HYPRE_BoomerAMGSetup, _amg);
      HYPRE_BoomerAMGSetup(_amg, _A, _b.object(), _x.object());
      HYPRE_ParCSRPCGSetup(_kry, _A, _b.object(), _x.object());
    }
    else if (options.krylov == Krylov::gmres)
    {
      HYPRE_BoomerAMGSetTol(_amg, 0.0);
      HYPRE_ParCSRGMRESCreate(A.comm(), &kry);
      if (!kry)
        throw std::runtime_error("HYPRE_ParCSRGMRESCreate returned no solver");
      _kry = kry;
      _kry_is_gmres = true;
      HYPRE_ParCSRGMRESSetTol(_kry, options.rtol);
      HYPRE_ParCSRGMRESSetMaxIter(_kry, options.max_iter);
      HYPRE_ParCSRGMRESSetPrintLevel(_kry, options.print_level);
      HYPRE_ParCSRGMRESSetPrecond(_kry, HYPRE_BoomerAMGSolve,
                                  HYPRE_BoomerAMGSetup, _amg);
      HYPRE_BoomerAMGSetup(_amg, _A, _b.object(), _x.object());
      HYPRE_ParCSRGMRESSetup(_kry, _A, _b.object(), _x.object());
    }
    else
    {
      // Standalone solver: let AMG iterate internally.
      HYPRE_BoomerAMGSetTol(_amg, options.rtol);
      HYPRE_BoomerAMGSetMaxIter(_amg, options.max_iter);
      HYPRE_BoomerAMGSetPrintLevel(_amg, options.print_level);
      HYPRE_BoomerAMGSetup(_amg, _A, _b.object(), _x.object());
    }
  }

  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;
  ~Solver()
  {
    if (_kry)
    {
      if (_kry_is_gmres)
        HYPRE_ParCSRGMRESDestroy(_kry);
      else
        HYPRE_ParCSRPCGDestroy(_kry);
    }
    if (_amg)
      HYPRE_BoomerAMGDestroy(_amg);
  }

  /// @brief Solve A u = b. On return the owned entries of `u` hold the
  ///        solution (both are device vectors).
  void solve(const DeviceScalar& b, DeviceScalar& u)
  {
    _b.set(b);
    if (_kry)
    {
      if (_kry_is_gmres)
        HYPRE_ParCSRGMRESSolve(_kry, _A, _b.object(), _x.object());
      else
        HYPRE_ParCSRPCGSolve(_kry, _A, _b.object(), _x.object());
    }
    else
    {
      HYPRE_BoomerAMGSolve(_amg, _A, _b.object(), _x.object());
    }
    _x.get(u);
  }

  /// @brief y = A x using the HYPRE matrix (for residual checks in the same
  ///        space the solve used). Reads/writes the owned entries (device).
  void matvec(const DeviceScalar& x, DeviceScalar& y)
  {
    _x.set(x);
    // y = 1 * A * x + 0 * y
    HYPRE_ParCSRMatrixMatvec(HYPRE_Complex(1.0), _A, _x.object(),
                             HYPRE_Complex(0.0), _b.object());
    _b.get(y);
  }

private:
  HYPRE_ParCSRMatrix _A = nullptr;
  HYPRE_Solver _amg = nullptr;
  HYPRE_Solver _kry = nullptr;
  bool _kry_is_gmres = false;
  VectorExport _b;
  VectorExport _x;
};

} // namespace hypre_gpu
