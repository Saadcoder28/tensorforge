cmake_minimum_required(VERSION 3.24)
project(tensorforge VERSION 0.1.0 LANGUAGES CXX)

option(TENSORFORGE_BUILD_TESTS "Build the GoogleTest suite" ${PROJECT_IS_TOP_LEVEL})
option(TENSORFORGE_NATIVE "Optimize for the build machine's CPU (binary is not portable)" OFF)
option(TENSORFORGE_CUDA "Build the CUDA backend (needs the CUDA toolkit)" OFF)
option(TENSORFORGE_PYTHON "Build the Python module (normally through pip)" OFF)
option(TENSORFORGE_WERROR "Treat compiler warnings as errors" OFF)
set(TENSORFORGE_SANITIZE "" CACHE STRING "Value for -fsanitize=, e.g. address,undefined or thread")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
include(cmake/CompilerFlags.cmake)

if(TENSORFORGE_CUDA)
  # 86 is the A10G and other Ampere cards. Newer GPUs run it too, after the driver recompiles it.
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "GPU architectures to compile for")
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

add_library(tensorforge
  src/backend.cpp
  src/chat.cpp
  src/cpu/cpu_backend.cpp
  src/cpu/linear.cpp
  src/cpu/quantized_linear.cpp
  src/cpu/transformer_ops.cpp
  src/drafter.cpp
  src/engine.cpp
  src/evaluate.cpp
  src/generator.cpp
  src/json.cpp
  src/kv_cache.cpp
  src/llama.cpp
  src/make_backend.cpp
  src/model_config.cpp
  src/prefix_cache.cpp
  src/quantize.cpp
  src/safetensors.cpp
  src/sampler.cpp
  src/sched/latency_model.cpp
  src/sched/attention_profile.cpp
  src/sched/linear_profile.cpp
  src/sched/planner.cpp
  src/sched/sampling.cpp
  src/sched/simulator.cpp
  src/server/api.cpp
  src/server/http.cpp
  src/server/load.cpp
  src/server/server.cpp
  src/tensor.cpp
  src/thread_pool.cpp
  src/tokenizer.cpp
  src/unicode.cpp
)
target_include_directories(tensorforge PUBLIC include PRIVATE src)
target_link_libraries(tensorforge PUBLIC Threads::Threads)
tensorforge_set_flags(tensorforge)
# The vector helpers in these files are internal to them, so how they cross an ABI boundary is moot.
set_source_files_properties(src/cpu/linear.cpp src/cpu/quantized_linear.cpp PROPERTIES COMPILE_OPTIONS -Wno-psabi)

if(TENSORFORGE_CUDA)
  target_sources(tensorforge PRIVATE src/cuda/attention_layout.cpp src/cuda/cuda_backend.cpp
                                     src/cuda/kernels.cu)
  target_compile_definitions(tensorforge PRIVATE TENSORFORGE_HAS_CUDA)
  target_link_libraries(tensorforge PRIVATE CUDA::cudart_static CUDA::cublas)
endif()

foreach(app bench generate load perplexity profile serve simulate)
  add_executable(tensorforge-${app} apps/${app}.cpp)
  target_link_libraries(tensorforge-${app} PRIVATE tensorforge)
  tensorforge_set_flags(tensorforge-${app})
endforeach()

if(TENSORFORGE_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  set_target_properties(tensorforge PROPERTIES POSITION_INDEPENDENT_CODE ON)
  pybind11_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE tensorforge)
  install(TARGETS _core DESTINATION tensorforge COMPONENT python)
endif()

if(TENSORFORGE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
