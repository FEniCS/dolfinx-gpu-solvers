#!/usr/bin/env python3
"""
Patch EntityMap.h in the spack view to remove all C++20 'requires' clauses.

nvcc's EDG frontend (CUDA 12.x) crashes with an internal assertion error
("scope_stk.c", line 2012, update_template_param_symbol) on ANY requires
clause it encounters in a header compiled by nvcc.  EntityMap.h contains
two requires clauses (one on a constructor template, one on a free function
template); both must be removed.

Removing requires clauses is safe for compilation: the template will still
work, it just won't get the concept-checked diagnostics for wrong types.

This script does two things:
  1. Patches the file in-place in the spack view (following symlinks).
  2. Copies the entire dolfinx/mesh/ header directory to
     /tmp/dolfinx-cuda-fix/dolfinx/mesh/ and patches EntityMap.h there.
     The caller passes -I/tmp/dolfinx-cuda-fix to nvcc so it finds the
     patched EntityMap.h; all sibling headers (Topology.h etc.) are present
     in the same directory so relative #includes resolve correctly.
"""
import pathlib, re, shutil, sys, tempfile

MESH_SRC = pathlib.Path(
    "/spack-env/.spack-env/view/include/dolfinx/mesh"
)
OVERRIDE_DIR = pathlib.Path("/tmp/dolfinx-cuda-fix/dolfinx/mesh")
OVERRIDE_DST = OVERRIDE_DIR / "EntityMap.h"

view_path = MESH_SRC / "EntityMap.h"

if not view_path.exists():
    sys.exit(f"ERROR: {view_path} not found — is the spack env installed?")

real_path = view_path.resolve()
print(f"EntityMap.h -> {real_path}")

original = real_path.read_text()


def strip_requires(text):
    out = []
    req_indent = None
    n_removed = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n").rstrip("\r")
        this_indent = len(content) - len(content.lstrip())
        is_blank = content.strip() == ""
        if req_indent is not None:
            if is_blank or this_indent > req_indent:
                n_removed += 1
                continue
            else:
                req_indent = None
        if not is_blank and re.match(r"\s*requires[\s(]", line):
            req_indent = this_indent
            n_removed += 1
            continue
        out.append(line)
    return "".join(out), n_removed


patched, n = strip_requires(original)

if n == 0:
    print(f"WARNING: no requires clauses found in {real_path} — check the file version.")
else:
    # --- Attempt 1: atomic replace of the store file -----------------------
    tmp = pathlib.Path(
        tempfile.mktemp(dir=real_path.parent, prefix=".EntityMap.h.")
    )
    try:
        tmp.write_text(patched)
        tmp.chmod(real_path.stat().st_mode)
        shutil.move(str(tmp), str(real_path))
        print(f"In-place patch: replaced {real_path} (removed {n} lines)")
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        # --- Attempt 2: replace symlink with standalone file ---------------
        try:
            view_path.unlink()
            view_path.write_text(patched)
            print(f"In-place patch: replaced symlink with standalone copy (removed {n} lines)")
        except Exception as exc2:
            print(f"WARNING: in-place patch failed ({exc2}); relying on override copy only")

# --- Copy the entire mesh header directory to the override location --------
# This is essential: EntityMap.h uses relative #includes (e.g. "Topology.h").
# If only EntityMap.h is in the override dir, nvcc cannot find the siblings.
if OVERRIDE_DIR.exists():
    shutil.rmtree(OVERRIDE_DIR)
shutil.copytree(str(MESH_SRC), str(OVERRIDE_DIR), symlinks=False)
print(f"Copied {MESH_SRC} -> {OVERRIDE_DIR}")

# --- Now overwrite EntityMap.h in the copy with the patched version --------
OVERRIDE_DST.write_text(patched)
print(f"Override copy of EntityMap.h written: {OVERRIDE_DST}")

# --- Verify the override copy is clean -------------------------------------
remaining = [
    i + 1
    for i, line in enumerate(OVERRIDE_DST.read_text().splitlines())
    if re.match(r"\s*requires[\s(]", line)
]
if remaining:
    sys.exit(f"ERROR: requires clauses still present at lines {remaining}")
print("Verified: override EntityMap.h contains no requires clauses.")
