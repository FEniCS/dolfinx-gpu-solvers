# Copyright (C) 2025 Chris Richardson
#
# This file is part of DOLFINx (https://www.fenicsproject.org)
#
# SPDX-License-Identifier:    MIT

cmake_minimum_required(VERSION 3.21)

set(PROJECT_NAME mat_assembly)
project(${PROJECT_NAME} LANGUAGES C CXX)

if(NOT TARGET dolfinx)
  find_package(DOLFINX REQUIRED)
endif()

find_package(HYPRE REQUIRED)

set(CMAKE_INCLUDE_CURRENT_DIR ON)

if(DEFINED ENV{CUDA_ARCH})
  set(CMAKE_CUDA_ARCHITECTURES $ENV{CUDA_ARCH})
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g -march=native -std=c++20 -O3 -DNDEBUG --extended-lambda --expt-relaxed-constexpr -lineinfo")
  message(STATUS "Set CUDA architecture to $ENV{CUDA_ARCH}")
  enable_language(CUDA)
  set_source_files_properties(main.cpp sparsity.cpp PROPERTIES LANGUAGE CUDA)
elseif(DEFINED ENV{HIP_ARCH})
  set(CMAKE_HIP_ARCHITECTURES $ENV{HIP_ARCH})
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -fclang-abi-compat=17")
  enable_language(HIP)
  set_source_files_properties(main.cpp sparsity.cpp PROPERTIES LANGUAGE HIP)
else()
  message(FATAL_ERROR "Set CUDA_ARCH or HIP_ARCH")
endif()

add_executable(${PROJECT_NAME} main.cpp sparsity.cpp)
target_link_libraries(${PROJECT_NAME} dolfinx::dolfinx HYPRE::HYPRE)

# Set C++20 standard
set(CMAKE_CXX_EXTENSIONS OFF)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_20)
