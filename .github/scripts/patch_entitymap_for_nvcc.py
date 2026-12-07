#!/usr/bin/env python3
"""
Patch dolfinx headers in the spack view to remove all C++20 'requires' clauses.

nvcc's EDG frontend (CUDA 12.x) crashes with an internal assertion error
("scope_stk.c", line 2012, update_template_param_symbol) on ANY requires
clause it encounters, including those in transitively-included headers.
dolfinx/mesh/EntityMap.h and dolfinx/graph/AdjacencyList.h both contain
requires clauses; AdjacencyList.h is pulled in by EntityMap.h.

Removing requires clauses is safe for compilation: the template will still
work; it just won't get concept-checked diagnostics for wrong types.

This script:
  1. Copies the ENTIRE dolfinx/ include tree to /tmp/dolfinx-cuda-fix/dolfinx/
     so ALL dolfinx headers (not just dolfinx/mesh/) are covered.
  2. Strips every requires clause from every .h file in the override tree.
  3. Verifies that no requires clauses remain.
  The caller passes -I/tmp/dolfinx-cuda-fix first so nvcc always finds the
  patched headers ahead of the spack view copies.
"""
import pathlib, re, shutil, sys

DOLFINX_SRC = pathlib.Path("/spack-env/.spack-env/view/include/dolfinx")
OVERRIDE_DST = pathlib.Path("/tmp/dolfinx-cuda-fix/dolfinx")

if not DOLFINX_SRC.exists():
    sys.exit(f"ERROR: {DOLFINX_SRC} not found — is the spack env installed?")


def strip_requires(text: str) -> tuple[str, int]:
    """Remove C++20 'requires' clauses from C++ source text.

    Handles:
    - Indentation-delimited requires clauses (the common case):
        template <typename U>
          requires SomeConcept<U>  <- stripped
        void foo(U&&);             <- kept
    - Brace-delimited requires expressions (requires requires { ... }):
        template <typename U>
          requires requires {      <- stripped
            typename U::value_type;
          }                        <- stripped (closing brace included)
        void foo(U&&);             <- kept
    """
    out = []
    req_indent = None   # indent level where requires keyword was seen
    brace_depth = 0     # number of unclosed '{' inside the requires block
    n_removed = 0

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n").rstrip("\r")
        this_indent = len(content) - len(content.lstrip())
        is_blank = content.strip() == ""

        if req_indent is not None:
            line_open = content.count("{")
            line_close = content.count("}")

            if brace_depth > 0:
                # Inside a brace-delimited requires block; count braces.
                new_depth = brace_depth + line_open - line_close
                n_removed += 1
                if new_depth <= 0:
                    # This line closes the requires block -- skip it and exit.
                    brace_depth = 0
                    req_indent = None
                else:
                    brace_depth = new_depth
                continue

            # Indentation-delimited: skip continuation lines that are blank
            # or more-indented than the requires keyword.
            if is_blank or this_indent > req_indent:
                n_removed += 1
                continue
            else:
                # First line back at or less than req_indent -- requires ended.
                req_indent = None
                brace_depth = 0
                # Fall through to process this line normally.

        if not is_blank and re.match(r"\s*requires[\s(]", line):
            req_indent = this_indent
            # Track braces opened on the same line as 'requires'.
            brace_depth = content.count("{") - content.count("}")
            n_removed += 1
            continue

        out.append(line)

    return "".join(out), n_removed


# -- Step 1: copy the entire dolfinx/ header tree to the override directory --
if OVERRIDE_DST.exists():
    shutil.rmtree(OVERRIDE_DST)
OVERRIDE_DST.parent.mkdir(parents=True, exist_ok=True)
# symlinks=False: resolve symlinks so we get real file content, not dangling links.
shutil.copytree(str(DOLFINX_SRC), str(OVERRIDE_DST), symlinks=False)
print(f"Copied {DOLFINX_SRC} -> {OVERRIDE_DST}")

# -- Step 2: patch every header in the override tree -------------------------
total_removed = 0
patched_files = []
for header in sorted(OVERRIDE_DST.rglob("*.h")):
    original = header.read_text()
    patched, n = strip_requires(original)
    if n > 0:
        header.write_text(patched)
        rel = header.relative_to(OVERRIDE_DST)
        print(f"  Patched {rel} (removed {n} lines)")
        patched_files.append(str(rel))
        total_removed += n

if total_removed == 0:
    print("WARNING: no requires clauses found in any dolfinx header -- check the spack install.")
else:
    print(f"Override: removed {total_removed} requires-clause lines from {len(patched_files)} file(s).")

# -- Step 3: verify no requires remain ----------------------------------------
remaining = []
for header in sorted(OVERRIDE_DST.rglob("*.h")):
    for i, line in enumerate(header.read_text().splitlines(), 1):
        if re.match(r"\s*requires[\s(]", line):
            rel = header.relative_to(OVERRIDE_DST)
            remaining.append(f"{rel}:{i}: {line.rstrip()}")

if remaining:
    sys.exit(
        "ERROR: requires clauses still present in override:\n"
        + "\n".join(remaining)
    )
print("Verified: override dolfinx headers contain no requires clauses.")
