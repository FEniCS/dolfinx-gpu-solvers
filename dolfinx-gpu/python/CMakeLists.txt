# Copyright (C) 2025 Chris Richardson
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    MIT

cmake_minimum_required(VERSION 3.21)

project(dolfinx_gpu_nanobind LANGUAGES CXX)

find_package(
  Python
  COMPONENTS Interpreter Development ${SKBUILD_SABI_COMPONENT}
  REQUIRED
)

# Options
include(FeatureSummary)
feature_summary(WHAT ALL)

# Detect the installed nanobind package and import it into CMake
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NB_DIR
)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# If CUDA is available, the user should set CUDA_ARCH environment variable
if(DEFINED ENV{CUDA_ARCH})
  set(CMAKE_CUDA_ARCHITECTURES $ENV{CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 20)
  enable_language(CUDA)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g -march=native -std=c++20 -O3 -DNDEBUG --extended-lambda --expt-relaxed-constexpr -lineinfo")
endif()

# If HIP is available, the user should set HIP_ARCH environment variable
if(DEFINED ENV{HIP_ARCH})
  set(CMAKE_HIP_ARCHITECTURES $ENV{HIP_ARCH})
  set(CMAKE_HIP_STANDARD 20)
  enable_language(HIP)
endif()

find_package(DOLFINX REQUIRED CONFIG)
find_package(Ginkgo)

# get_cmake_property(_variableNames VARIABLES)
# list (SORT _variableNames)
# foreach (_variableName ${_variableNames})
#     message(STATUS "${_variableName}=${${_variableName}}")
# endforeach()


# Create the binding library nanobind handles its own calls to
# target_link_libraries

if(NOT "${SKBUILD_SABI_VERSION}" STREQUAL "")
  set(NANOBIND_SABI "STABLE_ABI")
endif()

nanobind_add_module(
  gpucpp
  NB_SUPPRESS_WARNINGS
  NOMINSIZE
  ${NANOBIND_SABI}
  wrappers/gpu.cu
)

set(CMAKE_CXX_EXTENSIONS OFF)
target_compile_definitions(gpucpp PRIVATE cxx_std_20)

if(DEFINED ENV{CUDA_ARCH})
  # Add compile flag
  target_compile_definitions(gpucpp PUBLIC GPUCPP_SUBMODULE)
  # CUDA direct solver
  find_package(cudss)
  target_link_libraries(gpucpp PRIVATE cudss)
  target_link_libraries(gpucpp PRIVATE cusparse)
  target_link_libraries(gpucpp PRIVATE dolfinx::dolfinx)
  if(Ginkgo_FOUND)
    target_link_libraries(gpucpp PRIVATE Ginkgo::ginkgo)
  endif()
endif()

if(DEFINED ENV{HIP_ARCH})
  set_source_files_properties(wrappers/gpu.cu PROPERTIES LANGUAGE HIP)
  # Locate ROCm root first so we can reference it in CMAKE_HIP_FLAGS.
  set(_rocm_root "$ENV{ROCM_PATH}")
  if(NOT _rocm_root)
    set(_rocm_root "/opt/rocm")
  endif()
  # -fclang-abi-compat=17: match Clang ABI of pre-compiled basix in spack
  #   buildcache (Clang 17 std::array mangling).
  # -isystem ${_rocm_root}/include: system /usr/include/hip/ may contain
  #   ROCm 6.x headers that use __AMDGCN_WAVEFRONT_SIZE — a macro removed in
  #   ROCm 7.x.  rocprim 7.2.4 also uses __hip_assert which is absent from
  #   those old headers.  -isystem with an explicit path is searched before the
  #   implicit system paths, so the ROCm 7.2.4 headers win.
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -fclang-abi-compat=17 -isystem ${_rocm_root}/include")
  # Locate hipsparse directly rather than via find_package(hipsparse).
  # hipsparse-config.cmake calls find_dependency(hip), which checks for
  # /opt/rocm/bin/hipcc; that binary may not be installed even when hipsparse
  # itself is present.  Using find_library bypasses the broken cmake chain.
  find_library(HIPSPARSE_LIB
    NAMES hipsparse
    HINTS "${_rocm_root}/lib" "${_rocm_root}/lib64"
    REQUIRED
  )
  find_path(HIPSPARSE_INCLUDE_DIR
    NAMES hipsparse/hipsparse.h
    HINTS "${_rocm_root}/include"
    REQUIRED
  )
  target_link_libraries(gpucpp PRIVATE dolfinx::dolfinx)
  target_link_libraries(gpucpp PRIVATE "${HIPSPARSE_LIB}")
  target_include_directories(gpucpp SYSTEM PRIVATE
    "${HIPSPARSE_INCLUDE_DIR}" "${_rocm_root}/include")
endif()

find_package(DOLFINX REQUIRED CONFIG)

if(DOLFINX_FOUND)
  message(STATUS "Found DOLFINx at ${DOLFINX_DIR}")
endif()

if(Ginkgo_FOUND)
  message(STATUS "Found Ginkgo at ${Ginkgo_DIR}")
  target_compile_definitions(gpucpp PRIVATE HAS_GINKGO)
endif()

execute_process(
  COMMAND ${Python_EXECUTABLE} -c
          "import dolfinx; print(dolfinx.get_include())"
  OUTPUT_VARIABLE DOLFINX_INCLUDE_DIR
  RESULT_VARIABLE DOLFINX_COMMAND_RESULT
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS ${Python_EXECUTABLE})

if(NOT DOLFINX_COMMAND_RESULT)
  message(STATUS "Found dolfinx include directory at ${DOLFINX_INCLUDE_DIR}")
  target_include_directories(gpucpp PRIVATE ${DOLFINX_INCLUDE_DIR})
else()
  message(FATAL_ERROR "*** dolfinx python headers not found. ***")
endif()

set_target_properties(gpucpp PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS gpucpp DESTINATION dolfinx_gpu)
