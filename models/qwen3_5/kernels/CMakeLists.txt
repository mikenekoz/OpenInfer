cmake_minimum_required(VERSION 3.24)

# Build for the local GPU architecture only by default (design doc 7.11)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(qwen35_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# Share one dynamic cudart with the framework's runtime shim, so there is a single runtime state
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

find_package(CUDAToolkit REQUIRED)

# The framework's kernel C ABI header
set(OPENINFER_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../../../backends/cuda/include)

# Kernel package of the Qwen3.5 model: a standalone .so the framework loads at runtime;
# only the two C ABI symbols are exported
add_library(qwen35_kernels SHARED
  src/package.cpp
  src/rmsnorm.cu
  src/elementwise.cu
  src/embedding.cu
  src/argmax.cu
)
target_include_directories(qwen35_kernels PRIVATE ${OPENINFER_INCLUDE} src)
target_link_libraries(qwen35_kernels PRIVATE CUDA::cudart)
set_target_properties(qwen35_kernels PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
)

# Kernel smoke test
add_executable(test_kernels tests/test_kernels.cu)
target_include_directories(test_kernels PRIVATE ${OPENINFER_INCLUDE})
target_link_libraries(test_kernels PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})

enable_testing()
add_test(NAME kernels COMMAND test_kernels $<TARGET_FILE:qwen35_kernels>)
