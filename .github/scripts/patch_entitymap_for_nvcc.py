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
"""
import pathlib, re, sys

filepath = pathlib.Path(
    "/spack-env/.spack-env/view/include/dolfinx/mesh/EntityMap.h"
)

if not filepath.exists():
    sys.exit(f"ERROR: {filepath} not found — is the spack env installed?")

original = filepath.read_text()

# ---------------------------------------------------------------------------
# Strip all C++20 requires clauses.
#
# A requires clause occupies one or more lines:
#   - The first line's first non-whitespace token is 'requires' (or
#     'requires(').
#   - Continuation lines (the clause spans multiple lines) are indented
#     MORE than the 'requires' keyword's column.
#   - The clause ends at the first subsequent line whose indent is NOT
#     greater than the 'requires' indent (or at the next blank line).
# ---------------------------------------------------------------------------
def strip_requires(text: str) -> tuple[str, int]:
    out = []
    req_indent: int | None = None   # column of active 'requires' keyword
    n_removed = 0

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n").rstrip("\r")
        this_indent = len(content) - len(content.lstrip())
        is_blank = content.strip() == ""

        if req_indent is not None:
            if is_blank or this_indent > req_indent:
                # Still inside the requires clause — skip this line.
                n_removed += 1
                continue
            else:
                # First line at or below the requires indent — clause ended.
                req_indent = None

        # Detect start of a new requires clause.
        if not is_blank and re.match(r"\s+requires[\s(]", line):
            req_indent = this_indent
            n_removed += 1
            continue

        out.append(line)

    return "".join(out), n_removed


patched, n = strip_requires(original)

if n == 0:
    # Nothing removed — maybe an older/different version of the file, or already patched.
    print(f"WARNING: no requires clauses found in {filepath} — check the file version.")
else:
    filepath.write_text(patched)
    print(f"Patched {filepath}: removed {n} requires-clause line(s)")
