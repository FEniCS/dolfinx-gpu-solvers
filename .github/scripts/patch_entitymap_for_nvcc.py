"""Patch DOLFINx's EntityMap.h for nvcc compatibility.

nvcc's EDG frontend (CUDA 12.x) crashes with an internal assertion
(update_template_param_symbol in scope_stk.c) on C++20 'requires'
clauses on constructor templates inside non-template classes.
EntityMap.h uses this pattern on its U&& constructor.

This script replaces the requires clause with semantically equivalent
std::enable_if_t SFINAE, which EDG handles correctly.  It is run
inside the CUDA CI container before building dg_convect and only
modifies the installed copy of the header in the spack env view.
"""

import pathlib
import re
import sys

header = pathlib.Path(
    "/spack-env/.spack-env/view/include/dolfinx/mesh/EntityMap.h"
)

if not header.exists():
    print(f"ERROR: {header} not found", file=sys.stderr)
    sys.exit(1)

text = header.read_text()

# Match (note: group 1 captures up to but NOT including the closing '>'):
#   template <typename U>
#     requires std::is_convertible_v<std::remove_cvref_t<U>,
#                                    std::vector<std::int32_t>>
#
# Replacement inserts the enable_if_t parameter BEFORE the closing '>',
# producing: template <typename U, std::enable_if_t<..., int> = 0>
pattern = (
    r"(  template <typename U)"
    r">\s*\n    requires std::is_convertible_v<std::remove_cvref_t<U>,"
    r"\s*\n\s*std::vector<std::int32_t>>"
)

replacement = (
    r"\1,"
    r" std::enable_if_t<"
    r"std::is_convertible_v<std::remove_cvref_t<U>, std::vector<std::int32_t>>,"
    r" int> = 0>"
)

patched, n = re.subn(pattern, replacement, text)

if n == 0:
    print("WARNING: pattern not found in EntityMap.h -- already patched or changed upstream?")
else:
    header.write_text(patched)
    print(f"Patched EntityMap.h ({n} substitution(s))")
