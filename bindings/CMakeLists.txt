# Python module `_lithocam` from the rosetta-generated, reflection-free nanobind source (generated/auto_nanobind.cpp),
# compiled through extra_nanobind.cpp, which includes it unchanged and adds the hand-written numpy entry points.
#
# Build anywhere with an ordinary C++20 compiler (MSVC, GCC, Clang):
#   cmake -S bindings -B build_py -DPython_EXECUTABLE=<python with nanobind>
#   cmake --build build_py --config Release
#
# Regenerate generated/ after an API change on a host with the clang-p2996 fork (see README.md).
cmake_minimum_required(VERSION 3.18)
project(lithocam_python CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -c "import nanobind; print(nanobind.cmake_dir())"
                OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

set(LITHOCAM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
nanobind_add_module(_lithocam NB_STATIC
  extra_nanobind.cpp
  ${LITHOCAM_ROOT}/src/scallop.cpp
  ${LITHOCAM_ROOT}/src/kerf.cpp
  ${LITHOCAM_ROOT}/src/dropcutter.cpp
  ${LITHOCAM_ROOT}/src/pathdrop.cpp
  ${LITHOCAM_ROOT}/src/zmap.cpp
  ${LITHOCAM_ROOT}/src/tools.cpp
  ${LITHOCAM_ROOT}/src/registration.cpp
  ${LITHOCAM_ROOT}/src/lscm.cpp
  ${LITHOCAM_ROOT}/src/partfield.cpp
  ${LITHOCAM_ROOT}/src/kinematics.cpp
  ${LITHOCAM_ROOT}/src/ratecheck.cpp
  ${LITHOCAM_ROOT}/src/ladder.cpp)
target_include_directories(_lithocam PRIVATE ${LITHOCAM_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR})
# No fused multiply-add: GCC and Clang contract a * b + c into one rounding when the target has FMA (GCC 15 on
# Ubuntu 26.04 targets x86-64-v3 by default), and kernels that equal their numpy reference bit for bit
# (ladder_edge_weights, ladder_relax) then differ. MSVC does not contract by default. Measured in CI 2026-11-23.
if(NOT MSVC)
  target_compile_options(_lithocam PRIVATE -ffp-contract=off)
endif()

# Benchmark variants (python/tools/bench_variants.py): link-time optimisation, the host's vector units, OpenMP.
option(LITHOCAM_LTO "Link-time optimisation" OFF)
option(LITHOCAM_NATIVE "Compile for this CPU (-march=native; MSVC /arch:AVX2)" OFF)
option(LITHOCAM_OPENMP "Run the batch kernels' thread blocks on OpenMP" OFF)
if(LITHOCAM_LTO)
  set_property(TARGET _lithocam PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
endif()
if(LITHOCAM_NATIVE)
  if(MSVC)
    target_compile_options(_lithocam PRIVATE /arch:AVX2)
  elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(_lithocam PRIVATE -mcpu=native)   # Apple Silicon (not built here: no Mac)
  else()
    target_compile_options(_lithocam PRIVATE -march=native)
  endif()
endif()
if(LITHOCAM_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(_lithocam PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(_lithocam PRIVATE LITHOCAM_OPENMP)
endif()
install(TARGETS _lithocam LIBRARY DESTINATION . RUNTIME DESTINATION .)

# Optional module `_lithocam_meshopt` for python/src/lithocam/meshsimplify.py: meshoptimizer's simplifier (MIT,
# https://github.com/zeux/meshoptimizer) and an exact point-to-mesh distance. Built only when LITHOCAM_MESHOPT_DIR
# names a meshoptimizer source tree, tested at tag v1.3:
#   git clone -b v1.3 https://github.com/zeux/meshoptimizer
#   cmake -S bindings -B build_py -DPython_EXECUTABLE=<python with nanobind> -DLITHOCAM_MESHOPT_DIR=<that clone>
#   cmake --build build_py --config Release --target _lithocam_meshopt
# Left empty (the default), nothing here changes the build above.
set(LITHOCAM_MESHOPT_DIR "" CACHE PATH "meshoptimizer source tree for the optional _lithocam_meshopt module")
if(LITHOCAM_MESHOPT_DIR)
  nanobind_add_module(_lithocam_meshopt NB_STATIC
    meshopt_nanobind.cpp
    ${LITHOCAM_MESHOPT_DIR}/src/simplifier.cpp
    ${LITHOCAM_MESHOPT_DIR}/src/allocator.cpp)
  target_include_directories(_lithocam_meshopt PRIVATE ${LITHOCAM_MESHOPT_DIR}/src)
  if(NOT MSVC)
    target_compile_options(_lithocam_meshopt PRIVATE -ffp-contract=off)   # as _lithocam: the same result as MSVC
  endif()
  install(TARGETS _lithocam_meshopt LIBRARY DESTINATION . RUNTIME DESTINATION .)
endif()

# Optional module `_lithocam_meshquery` for the statue cutter guard (python/src/lithocam/studio/statue_ops.py): the
# closest-point query of lithocam.statue.MeshQuery compiled, same candidates and arithmetic (meshquery_nanobind.cpp).
# No third-party source. Built only with -DLITHOCAM_MESHQUERY=ON:
#   cmake -S bindings -B build_py -DPython_EXECUTABLE=<python with nanobind> -DLITHOCAM_MESHQUERY=ON
#   cmake --build build_py --config Release --target _lithocam_meshquery
# Python finds the module in LITHOCAM_MESHQUERY_CORE, LITHOCAM_CORE or the repo's build_py; without it the guard
# uses the numpy query. OFF (the default): nothing here changes the build above.
option(LITHOCAM_MESHQUERY "Build the optional _lithocam_meshquery module (cutter guard closest-point query)" OFF)
if(LITHOCAM_MESHQUERY)
  nanobind_add_module(_lithocam_meshquery NB_STATIC meshquery_nanobind.cpp)
  if(NOT MSVC)
    target_compile_options(_lithocam_meshquery PRIVATE -ffp-contract=off)   # the numpy arithmetic, no fused multiply-add
  endif()
  install(TARGETS _lithocam_meshquery LIBRARY DESTINATION . RUNTIME DESTINATION .)
endif()
