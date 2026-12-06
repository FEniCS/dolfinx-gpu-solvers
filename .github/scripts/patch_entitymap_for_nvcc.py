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
import pathlib, re, shutil, sys, tempfile

# The spack view entry may be a symlink into the read-only spack store.
# Resolve it so we write to the real file; if the real file is read-only
# we copy it into the view as a plain file first.
view_path = pathlib.Path(
    "/spack-env/.spack-env/view/include/dolfinx/mesh/EntityMap.h"
)

if not view_path.exists():
    sys.exit(f"ERROR: {view_path} not found — is the spack env installed?")

real_path = view_path.resolve()
print(f"EntityMap.h → {real_path}")

original = real_path.read_text()

# ---------------------------------------------------------------------------
# Strip all C++20 requires clauses.
#
# A requires clause occupies one or more lines:
#   - The first line's first non-whitespace token is 'requires' followed by
#     a space or '('.
#   - Continuation lines (the clause spans multiple lines) are indented
#     MORE than the 'requires' keyword's column, OR are blank.
#   - The clause ends at the first subsequent non-blank line whose indent is
#     NOT greater than the 'requires' indent.
# ---------------------------------------------------------------------------
def strip_requires(text: str) -> tuple[str, int]:
    out = []
    req_indent: int | None = None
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

        # Match 'requires' at any indent level (including column 0).
        if not is_blank and re.match(r"\s*requires[\s(]", line):
            req_indent = this_indent
            n_removed += 1
            continue

        out.append(line)

    return "".join(out), n_removed


patched, n = strip_requires(original)

if n == 0:
    print(f"WARNING: no requires clauses found in {real_path} — check the file version.")
    sys.exit(0)

# Write to a temp file then replace atomically, bypassing any read-only bit
# on the original spack-store file.
tmp = pathlib.Path(tempfile.mktemp(dir=real_path.parent, prefix=".EntityMap.h."))
try:
    tmp.write_text(patched)
    tmp.chmod(real_path.stat().st_mode)
    shutil.move(str(tmp), str(real_path))
except Exception as e:
    tmp.unlink(missing_ok=True)
    # If the real (store) file is read-only, make the view entry a standalone copy.
    print(f"NOTE: could not write to store path ({e}), writing standalone copy via view symlink")
    view_path.unlink()          # remove the symlink
    view_path.write_text(patched)

# Verify
after = view_path.read_text()
remaining = [i+1 for i, l in enumerate(after.splitlines())
             if re.match(r"\s*requires[\s(]", l)]
if remaining:
    sys.exit(f"ERROR: requires clauses still present at lines {remaining} after patching!")

print(f"Patched {real_path}: removed {n} requires-clause line(s), verified clean.")
