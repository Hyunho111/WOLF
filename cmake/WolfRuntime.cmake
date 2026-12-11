# Initial cache for the WOLF synchronous application.
# cmake -S . -B build -C cmake/WolfRuntime.cmake
# This keeps the contract build feature selection; compiler/dependency versions
# must also be recorded for reproducible builds. CPU inference is not implied.
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
set(BUILD_APPS ON CACHE BOOL "Synchronous application")
set(BUILD_TESTS ON CACHE BOOL "Upstream tests")
set(BUILD_ROS2 OFF CACHE BOOL "ROS2 wrapper")
set(HAVE_LIBREALSENSE OFF CACHE BOOL "RealSense")
set(USE_NN OFF CACHE BOOL "Upstream CNN assets are not distributed")
set(USE_GPU ON CACHE BOOL "Contract feature selection")
set(USE_CUDA ON CACHE BOOL "Contract feature selection")
set(USE_COLIDMAP ON CACHE BOOL "Contract feature selection")
set(DO_TIMING ON CACHE BOOL "Timing")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Static libraries")
set(USE_SYSTEM_BRISK OFF CACHE BOOL "Bundled BRISK")
set(USE_SYSTEM_DBOW2 OFF CACHE BOOL "Bundled DBoW2")
set(USE_SYSTEM_CERES OFF CACHE BOOL "Bundled Ceres")
