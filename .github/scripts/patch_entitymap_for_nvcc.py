#!/usr/bin/env python3
"""
Patch dolfinx headers so nvcc (EDG frontend) can compile them.

nvcc's EDG frontend crashes on C++20 `requires` clauses in template
parameter positions (scope_stk.c:2012).  The fix is to strip those
clauses from a *copy* of the headers placed in an override directory
that is searched first by nvcc.

Rules for stripping:
  - Strip lines where `requires` appears at the start (after whitespace),
    i.e. template-parameter constraints such as:
        requires SomeConcept<T>
        requires (std::is_integral_v<T>)
        requires requires { ... }   <- entire brace block too
  - Do NOT strip `requires` that opens a concept body:
        concept Foo = requires(...) {
    nor nested requirement statements inside a concept body:
        requires SomeConstraint<T>;
    These are distinguished by tracking braces opened by `requires(...){`
    expressions (tagged 'R' in brace_stack).  When such a brace is on the
    stack we are inside a concept body and inner `requires` lines are kept.
"""

from __future__ import annotations

import glob
import re
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Locate dolfinx C++ headers
# ---------------------------------------------------------------------------

def find_dolfinx_include() -> Path | None:
    """Return the directory containing dolfinx C++ headers (mesh/, fem/, ...).

    Tries (in order):
      1. import dolfinx directly — works when a spack/pip env is active
      2. the spack view include dir and site-packages
      3. standard system dist-packages paths
    Returns the first candidate that actually contains .h files.
    """
    candidates: list[Path] = []

    # Method 1: import dolfinx (available after `spack env activate`)
    try:
        import dolfinx as _d  # noqa: PLC0415
        pkg = Path(_d.__file__).parent
        # Pip installs headers directly into the package dir
        candidates.append(pkg)
        # Some builds put them under include/dolfinx/ inside the package
        candidates.append(pkg / "include" / "dolfinx")
    except ImportError:
        pass

    # Method 2: spack view locations
    for view in [Path("/spack-env/.spack-env/view")]:
        if view.exists():
            # C++ headers installed by fenics-dolfinx (the C++ package)
            candidates.append(view / "include" / "dolfinx")
            # Python package headers (py-fenics-dolfinx)
            for sp in sorted(view.glob("lib/python*/site-packages/dolfinx"), reverse=True):
                candidates.append(sp)
                candidates.append(sp / "include" / "dolfinx")

    # Method 3: system dist-packages / site-packages (various Python versions)
    for pattern in [
        "/usr/local/lib/python3*/dist-packages/dolfinx",
        "/usr/lib/python3*/dist-packages/dolfinx",
        "/usr/local/lib/python3*/site-packages/dolfinx",
    ]:
        for m in sorted(glob.glob(pattern), reverse=True):
            candidates.append(Path(m))

    # Method 4: bare system include
    candidates.extend([Path("/usr/local/include/dolfinx"), Path("/usr/include/dolfinx")])

    for c in candidates:
        if c.exists() and any(c.rglob("*.h")):
            return c

    return None


OVERRIDE_DST = Path("/tmp/dolfinx-cuda-fix/dolfinx")


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def strip_requires(text: str) -> tuple[str, int]:
    """Return (patched_text, n_lines_removed).

    Strips template-parameter `requires` clauses while preserving:
      * `requires` expressions that open concept bodies (the brace is tagged 'R')
      * nested requirement statements inside concept bodies (requires ...; lines)
    """
    out: list[str] = []
    req_indent: int | None = None
    brace_depth: int = 0
    brace_stack: list[str] = []
    n_removed: int = 0

    def in_requires_body() -> bool:
        return "R" in brace_stack

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n").rstrip("\r")
        this_indent = len(content) - len(content.lstrip())
        is_blank = content.strip() == ""

        # --- continuation of a multi-line requires clause already started ---
        if req_indent is not None:
            line_open = content.count("{")
            line_close = content.count("}")
            if brace_depth > 0:
                # Inside a `requires requires { ... }` block: drop whole block
                new_depth = brace_depth + line_open - line_close
                n_removed += 1
                if new_depth <= 0:
                    brace_depth = 0
                    req_indent = None
                else:
                    brace_depth = new_depth
                continue
            # No brace block: continuation by indentation
            if is_blank or this_indent > req_indent:
                n_removed += 1
                continue
            req_indent = None
            brace_depth = 0

        # --- check whether this line starts a strippable requires clause ---
        # Only strip when NOT inside a concept body (brace_stack has no 'R')
        if not in_requires_body() and not is_blank and re.match(r"\s*requires[\s(]", line):
            req_indent = this_indent
            brace_depth = content.count("{") - content.count("}")
            n_removed += 1
            continue

        # --- track braces to know if we enter a concept requires body ---
        is_req_opener = bool(re.search(r"\brequires\s*[\(\{]", content))
        req_brace_attributed = False
        for ch in content:
            if ch == "{":
                if is_req_opener and not req_brace_attributed:
                    brace_stack.append("R")
                    req_brace_attributed = True
                else:
                    brace_stack.append("O")
            elif ch == "}":
                if brace_stack:
                    brace_stack.pop()

        out.append(line)

    return "".join(out), n_removed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # -- Step 1: locate dolfinx include dir ----------------------------------
    include_src = find_dolfinx_include()
    if include_src is None:
        sys.exit(
            "ERROR: dolfinx C++ include directory not found.\n"
            "Ensure fenics-dolfinx is installed (via spack or pip) and that\n"
            "the spack environment is activated before calling this script."
        )
    print(f"Found dolfinx headers at: {include_src}")

    # -- Step 2: copy entire dolfinx tree to override dir -------------------
    if OVERRIDE_DST.exists():
        shutil.rmtree(OVERRIDE_DST)
    shutil.copytree(include_src, OVERRIDE_DST)
    print(f"Copied {include_src} -> {OVERRIDE_DST}")

    # -- Step 2b: patch all .h files in the override copy -------------------
    patched_count = 0
    for header in sorted(OVERRIDE_DST.rglob("*.h")):
        original = header.read_text()
        patched, n = strip_requires(original)
        if n > 0:
            header.write_text(patched)
            rel = header.relative_to(OVERRIDE_DST)
            print(f"  patched {rel}: removed {n} requires clause(s)")
            patched_count += 1

    print(f"Patched {patched_count} header(s).")

    # -- Step 3: verify no strippable requires remain -----------------------
    # Run strip_requires a second time; a correct patch leaves nothing to strip.
    remaining_issues = []
    for header in sorted(OVERRIDE_DST.rglob("*.h")):
        _, n = strip_requires(header.read_text())
        if n > 0:
            rel = header.relative_to(OVERRIDE_DST)
            remaining_issues.append(
                f"{rel}: {n} strippable requires clause(s) still present"
            )

    if remaining_issues:
        sys.exit(
            "ERROR: strippable requires clauses still present in override:\n"
            + "\n".join(remaining_issues)
        )
    print("Verified: override dolfinx headers contain no strippable requires clauses.")


if __name__ == "__main__":
    main()
