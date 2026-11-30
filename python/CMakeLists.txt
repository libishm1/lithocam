# Wheel build (scikit-build-core, python/pyproject.toml): compiles the nanobind modules of ../bindings and installs
# them into the lithocam package (wheel.install-dir = "lithocam"), so `import lithocam._lithocam` works.
cmake_minimum_required(VERSION 3.18)
project(lithocam_wheel CXX)
set(LITHOCAM_OPENMP ON CACHE BOOL "" FORCE)
set(LITHOCAM_MESHQUERY ON CACHE BOOL "" FORCE)
# robot cells (URDF, SRDF, meshes) the studio loads; lithocam.studio.program finds them next to the package modules
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../cells/ DESTINATION cells
        PATTERN "make_cells.py" EXCLUDE PATTERN "__pycache__" EXCLUDE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../bindings ${CMAKE_CURRENT_BINARY_DIR}/bindings)
