#!/usr/bin/env python3
"""
Patch dolfinx headers in-place so nvcc (EDG frontend) can compile them.

nvcc's EDG frontend crashes on C++20 `requires` clauses in template
parameter positions (scope_stk.c:2012).  This script strips those
clauses directly from the installed dolfinx headers.  It is safe to
run in an ephemeral CI container; the spack view is not persistent.

Rules for stripping:
  - Strip lines where `requires` appears at the start (after whitespace),
    i.e. template-parameter constraints such as:
        requires SomeConcept<T>
        requires (std::is_integral_v<T>)
        requires requires { ... }   <- entire brace block too
  - Also strip nested `requires` lines inside concept bodies
    (requires Concept<T>; type-requirements).  CUDA >=13.x accepts
    empty requires-expressions, so stripping these is safe.
  - Do NOT strip `requires` that opens a concept body:
        concept Foo = requires(...) {
    These never start the line (they are preceded by `= ` or similar).
    Braces opened by `requires(...){` are tagged 'R' in brace_stack to
    correctly track when we are inside a concept body.

Additionally, nvcc's EDG crashes on abbreviated function templates
(C++20 `auto&&` as a function parameter type, with or without an
explicit concept constraint) inside class definitions.  This script
also converts those parameters to named template parameters.

Usage:
    patch_entitymap_for_nvcc.py [DOLFINX_INCLUDE_DIR]

If DOLFINX_INCLUDE_DIR is given it is used directly (no auto-detection).
Otherwise the script probes several standard locations.
"""

from __future__ import annotations

import glob
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Locate dolfinx C++ headers
# ---------------------------------------------------------------------------

def find_dolfinx_include() -> Path | None:
    """Return the directory containing dolfinx C++ headers (mesh/, fem/, ...).

    Candidates (in priority order):
      0. Spack view include dir  — most reliable in CI
      1. import dolfinx          — works when spack/pip env is active
      2. Standard system paths
    Returns the first candidate that actually contains .h files.
    """
    candidates: list[Path] = []

    # Method 0 (highest priority): known spack view include path
    for view in [Path("/spack-env/.spack-env/view")]:
        if view.exists():
            # C++ headers installed by fenics-dolfinx (what nvcc uses)
            candidates.append(view / "include" / "dolfinx")
            # Python package headers (py-fenics-dolfinx may bundle a copy)
            for sp in sorted(view.glob("lib/python*/site-packages/dolfinx"), reverse=True):
                candidates.append(sp / "include" / "dolfinx")
                candidates.append(sp)

    # Method 1: import dolfinx (available after `spack env activate`)
    try:
        import dolfinx as _d  # noqa: PLC0415
        pkg = Path(_d.__file__).parent
        # Some builds put headers under include/dolfinx/ inside the package
        candidates.append(pkg / "include" / "dolfinx")
        # Pip installs headers directly into the package dir
        candidates.append(pkg)
    except ImportError:
        pass

    # Method 2: system dist-packages / site-packages (various Python versions)
    for pattern in [
        "/usr/local/lib/python3*/dist-packages/dolfinx",
        "/usr/lib/python3*/dist-packages/dolfinx",
        "/usr/local/lib/python3*/site-packages/dolfinx",
    ]:
        for m in sorted(glob.glob(pattern), reverse=True):
            candidates.append(Path(m))

    # Method 3: bare system include
    candidates.extend([Path("/usr/local/include/dolfinx"), Path("/usr/include/dolfinx")])

    for c in candidates:
        if c.exists() and any(c.rglob("*.h")):
            return c

    return None


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def strip_requires(text: str) -> tuple[str, int]:
    """Return (patched_text, n_lines_removed).

    Strips template-parameter `requires` clauses, including nested
    type-requirement lines inside concept bodies.  The concept body
    *opener* (e.g. ``concept C = requires(T t) {``) is always preserved
    because it never starts the line with `requires`.

    Brace tracking:
      brace_stack entries are 'R' (opened by a requires expression) or 'O'
      (all other opening braces).  This lets the continuation-stripping
      logic correctly skip brace blocks inside stripped `requires requires`
      clauses without corrupting the outer brace count.
    """
    out: list[str] = []
    req_indent: int | None = None
    brace_depth: int = 0
    brace_stack: list[str] = []
    n_removed: int = 0

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n").rstrip("\r")
        this_indent = len(content) - len(content.lstrip())
        is_blank = content.strip() == ""

        # --- continuation of a multi-line requires clause already started ---
        if req_indent is not None:
            line_open = content.count("{")
            line_close = content.count("}")
            if brace_depth > 0:
                # Inside a `requires requires { ... }` block: drop whole block.
                # We do NOT update brace_stack here because the entire block is
                # being removed; the outer stack remains correct.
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
        # Strip ALL `requires` lines that begin a line (after optional
        # whitespace), including those inside concept bodies.  CUDA >=13
        # accepts empty requires-expressions, so stripping nested
        # requirements is safe and necessary (EDG crashes on them too).
        if not is_blank and re.match(r"\s*requires[\s(]", line):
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


def strip_concept_auto(text: str) -> tuple[str, int]:
    """Replace abbreviated-template concept constraints with plain `auto`.

    C++20 abbreviated function templates use syntax like::

        void f(CellRange auto&& x);

    which is equivalent to a template parameter constrained by ``CellRange``.
    nvcc's EDG frontend crashes while completing a class whose member function
    uses this syntax (same scope_stk.c:2012 assertion as with explicit
    ``requires``).  Stripping the concept name and leaving ``auto`` is safe:
    the function body will still fail to compile if the type is wrong, so
    behaviour is unchanged for correct call sites.

    Only concept names that start with an uppercase letter are matched, which
    avoids false positives from plain ``auto``, ``const auto``, etc.
    """
    # Matches e.g. "CellRange auto" or "std::CellRange auto" but NOT
    # "const auto" / "static auto" / "decltype(auto)".
    _CONCEPT_AUTO = re.compile(
        r'\b([A-Z][A-Za-z0-9_]*(?:::[A-Za-z0-9_]+)?)\s+auto\b'
    )
    patched, n = _CONCEPT_AUTO.subn("auto", text)
    return patched, n


def convert_auto_params_to_template(text: str) -> tuple[str, int]:
    """Convert ``auto&&`` function parameters to named template parameters.

    After ``strip_concept_auto`` removes the concept name, residual ``auto&&``
    in a class member function parameter list is a C++20 abbreviated function
    template.  nvcc's EDG frontend crashes on that syntax at the class closing
    ``};`` (same scope_stk.c:2012 assert).

    Converts::

        RetType method(auto&& x, ...)

    to::

        template <typename _NvccAutoT0>
        RetType method(_NvccAutoT0&& x, ...)

    Lambda parameters are skipped: a ``[`` that appears on the same line
    before the ``(auto&&`` identifies the token as a lambda capture list,
    not a free function or class member function head.
    """
    _AUTO_PARAM = re.compile(r'\(auto&&\s+\w')
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    n_converted = 0
    counter = 0

    for line in lines:
        m = _AUTO_PARAM.search(line)
        if m:
            # Skip lambda parameters: a '[' before '(auto&&' on the same line
            # means this is a lambda, not a function declaration.
            bracket_pos = line.find("[")
            if bracket_pos != -1 and bracket_pos < m.start():
                out.append(line)
                continue
            # Determine indentation from the function declaration line
            indent = len(line) - len(line.lstrip())
            tname = f"_NvccAutoT{counter}"
            counter += 1
            # Prepend template declaration on its own line, same indent
            out.append(f"{' ' * indent}template <typename {tname}>\n")
            # Replace auto&& with the named type parameter
            new_line = re.sub(r"\bauto&&", f"{tname}&&", line)
            out.append(new_line)
            n_converted += 1
        else:
            out.append(line)

    return "".join(out), n_converted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # -- Step 0: determine include dir (from CLI arg or auto-detect) ----------
    if len(sys.argv) > 1:
        include_src = Path(sys.argv[1])
        if not include_src.exists():
            sys.exit(f"ERROR: specified dolfinx include path does not exist: {include_src}")
        print(f"Using specified dolfinx headers at: {include_src}")
    else:
        include_src = find_dolfinx_include()
        if include_src is None:
            sys.exit(
                "ERROR: dolfinx C++ include directory not found.\n"
                "Ensure fenics-dolfinx is installed (via spack or pip) and that\n"
                "the spack environment is activated before calling this script.\n"
                "You can also pass the include directory as an explicit argument:\n"
                "  python3 patch_entitymap_for_nvcc.py /path/to/dolfinx/include/dolfinx"
            )
        print(f"Found dolfinx headers at: {include_src}")

    # -- Step 1: patch .h files in-place ------------------------------------
    # Patching in-place avoids any include-path ordering issues with nvcc.
    # Safe in an ephemeral CI container; the spack view is not persistent.
    #
    # Restrict to mesh/ only.  fem/DirichletBC.h uses requires(!is_same_v<...>)
    # for exclusive overload selection; stripping it causes infinite constructor
    # delegation.  The scope_stk.c:2012 crash is caused by is_convertible_v<>
    # (which uses a nested requires internally) in template-head position — a
    # pattern found in mesh/ headers.  Leave fem/ and other sub-dirs alone.
    mesh_dir = include_src / "mesh"
    scan_root = mesh_dir if mesh_dir.exists() else include_src
    patched_count = 0
    for header in sorted(scan_root.rglob("*.h")):
        # Resolve through any symlinks so we patch the actual file on disk
        # (spack views use symlinks; following them patches the spack store).
        actual = header.resolve()
        original = actual.read_text()
        patched, n_req = strip_requires(original)
        patched, n_ca = strip_concept_auto(patched)
        patched, n_at = convert_auto_params_to_template(patched)
        n = n_req + n_ca + n_at
        if n > 0:
            actual.write_text(patched)
            rel = header.relative_to(include_src)
            detail = []
            if n_req:
                detail.append(f"{n_req} requires clause(s)")
            if n_ca:
                detail.append(f"{n_ca} concept-auto param(s)")
            if n_at:
                detail.append(f"{n_at} auto param(s) promoted to template")
            print(f"  patched {rel}: removed/converted {', '.join(detail)}")
            patched_count += 1

    print(f"Patched {patched_count} header(s).")

    # -- Step 2: verify no strippable requires or concept-auto params remain --
    # Run the transforms a second time; a correct patch leaves nothing to strip.
    remaining_issues = []
    for header in sorted(scan_root.rglob("*.h")):
        actual = header.resolve()
        body = actual.read_text()
        _, n_req = strip_requires(body)
        _, n_ca = strip_concept_auto(body)
        _, n_at = convert_auto_params_to_template(body)
        n = n_req + n_ca + n_at
        if n > 0:
            rel = header.relative_to(include_src)
            remaining_issues.append(
                f"{rel}: {n} remaining nvcc-incompatible construct(s)"
            )

    if remaining_issues:
        sys.exit(
            "ERROR: nvcc-incompatible constructs still present in dolfinx headers:\n"
            + "\n".join(remaining_issues)
        )
    print("Verified: dolfinx headers contain no nvcc-incompatible constructs.")


if __name__ == "__main__":
    main()
