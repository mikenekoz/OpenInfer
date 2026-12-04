cmake_minimum_required(VERSION 3.24)
project(openinfer_kernels_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 官方基础算子包：编译成独立的 .so，由框架在运行时加载
file(GLOB_RECURSE KERNEL_SOURCES CONFIGURE_DEPENDS src/*.cu src/*.cpp)
if(KERNEL_SOURCES)
  add_library(openinfer_kernels_cuda SHARED ${KERNEL_SOURCES})
  target_include_directories(openinfer_kernels_cuda PUBLIC include)
endif()
