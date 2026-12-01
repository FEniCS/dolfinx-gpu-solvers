# Multi-GPU on-device matrix assembly + HYPRE solve

This demo assembles a P1 Laplacian on the GPU (CUDA or HIP) using DOLFINx,
builds a multi-GPU mesh with a **complete ghost region** so that a purely
local assembly yields **complete owned rows** (no row scatter), and then solves
`A u = b` on the GPU with HYPRE (PCG + BoomerAMG), importing the DOLFINx-GPU
CSR matrix into HYPRE **device** memory via the IJ interface. There is no
PETSc in the solve path.

## Files

* `main.cpp` — mesh construction (the complete-ghost-region halo), on-device
  assembly, and the HYPRE device solve + residual check.
* `laplacian.h` — the on-device `A += K` assembly kernel.
* `sparsity.h` / `sparsity.cpp` — GPU sparsity pattern from the dofmap.
* `../../include/hypre_gpu.hpp` — DOLFINx-GPU → HYPRE device import (IJ) and
  the PCG + BoomerAMG solver wrapper.

## The complete ghost region

`build_halo_mesh` redistributes a `GhostMode::none` box mesh so that every
owned vertex's full cell support is present locally. The ghost destinations
for a cell are the union over its vertices of
`index_map(0)->index_to_dest_ranks(v)` — the **vertex** index map's sharing
ranks. This is non-trivial even though the starting mesh has no ghost *cells*,
because the vertex map still carries shared boundary vertices. This DOLFINx has
no `mesh::redistribute`, so the redistribution is expressed through
`mesh::create_mesh` with a custom `graph::Partitioner`.

Verified at `np=2`: the sum of the owned-row mass across ranks equals the
single-process full mass (deficit ~0), i.e. the owned rows handed to HYPRE are
complete.

## Build

Set `CUDA_ARCH` (NVIDIA) or `HIP_ARCH` (AMD), with DOLFINx and HYPRE configured
for the same GPU backend:

```
cd build
cmake ..    # requires find_package(DOLFINX) and find_package(HYPRE)
make
```

## Run

```
mpirun -np 1 ./mat_assembly        # single GPU
mpirun -np 2 ./mat_assembly 50     # 2 GPUs, 50^3 box
```

The box size (per axis) is the optional first CLI argument (default `50`); keep
it small when running several ranks on one GPU.

## Notes

* The `PASS`/`FAIL` verdict is a real solve check — the relative residual
  `||A u - b|| / ||b||` computed in the HYPRE space. DOLFINx's `A.mult`
  under-counts off-diagonal terms on some ranks and should not be used for the
  multi-GPU residual.
* Cross-rank reductions write to a fresh buffer; this OpenMPI build rejects the
  `MPI_IN_PLACE` send-buffer form of `MPI_Reduce` at `np > 1`.
* HYPRE's **device** matvec is verified on NVIDIA (e.g. `sm_89`); it fails on
  AMD RDNA3 (`gfx1100`) — a HYPRE/rocSPARSE target issue, not a DOLFINx bug.
