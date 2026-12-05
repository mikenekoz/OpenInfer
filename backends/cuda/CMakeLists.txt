cmake_minimum_required(VERSION 3.24)

# Build for the local GPU architecture only by default (design doc 7.11)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(openinfer_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# Share one dynamic cudart with the Rust-side runtime shim, so there is a single runtime state
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

find_package(CUDAToolkit REQUIRED)

# Official base kernel package: a standalone .so the framework loads at runtime; only the
# two C ABI symbols are exported
add_library(openinfer_kernels_cuda SHARED
  kernels/package.cpp
  kernels/rmsnorm.cu
  kernels/elementwise.cu
  kernels/embedding.cu
  kernels/argmax.cu
)
target_include_directories(openinfer_kernels_cuda PUBLIC include PRIVATE kernels)
target_link_libraries(openinfer_kernels_cuda PRIVATE CUDA::cudart)
set_target_properties(openinfer_kernels_cuda PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
)

# Kernel smoke test
add_executable(test_kernels tests/test_kernels.cu)
target_include_directories(test_kernels PRIVATE include)
target_link_libraries(test_kernels PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})

enable_testing()
add_test(NAME kernels COMMAND test_kernels $<TARGET_FILE:openinfer_kernels_cuda>)
