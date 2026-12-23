# Uses an installed GoogleTest when there is one, and otherwise downloads a pinned release.
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW ON)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(tensorforge_tests
  attention_profile_test.cpp
  backend_test.cpp
  cuda_kernels_test.cpp
  drafter_test.cpp
  engine_test.cpp
  generator_test.cpp
  json_test.cpp
  kernels_reference_test.cpp
  kernels_test.cpp
  kv_cache_test.cpp
  linear_profile_test.cpp
  llama_test.cpp
  model_reference_test.cpp
  planner_test.cpp
  prefix_cache_test.cpp
  quantize_test.cpp
  safetensors_test.cpp
  sampler_test.cpp
  server_api_test.cpp
  server_http_test.cpp
  server_test.cpp
  simulator_test.cpp
  tensor_test.cpp
  thread_pool_test.cpp
  tokenizer_test.cpp
)
if(TENSORFORGE_CUDA)
  target_sources(tensorforge_tests PRIVATE cuda_backend_test.cpp)
else()
  # Plain C++ that the emulated kernels need. The library contains it only with CUDA.
  target_sources(tensorforge_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/cuda/attention_layout.cpp)
endif()
target_link_libraries(tensorforge_tests PRIVATE tensorforge GTest::gtest_main)
# The CUDA kernels are internal, and one test runs their source on the host.
target_include_directories(tensorforge_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(tensorforge_tests PRIVATE
  TENSORFORGE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
tensorforge_set_flags(tensorforge_tests)

include(GoogleTest)
gtest_discover_tests(tensorforge_tests DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 600)

# The command-line tool, end to end. The model has random weights, so only the statistics and the
# error handling are checked.
add_test(NAME cli_generates
  COMMAND tensorforge-generate --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
          --prompt "Hello" --chat --max-new-tokens 5 --ignore-eos --profile)
set_tests_properties(cli_generates PROPERTIES PASS_REGULAR_EXPRESSION "generated 5 tokens")
foreach(guesser "--speculate;lookup" "--draft-model;${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama")
  list(GET guesser 0 name)
  add_test(NAME cli_speculates${name}
    COMMAND tensorforge-generate --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
            --prompt "again and again and again" --max-new-tokens 20 --ignore-eos ${guesser})
  set_tests_properties(cli_speculates${name} PROPERTIES
    PASS_REGULAR_EXPRESSION "guesses right, [0-9.]+ tokens per step")
endforeach()
add_test(NAME cli_rejects_unknown_option COMMAND tensorforge-generate --bogus)
set_tests_properties(cli_rejects_unknown_option PROPERTIES
  PASS_REGULAR_EXPRESSION "error: unknown option --bogus")
add_test(NAME cli_rejects_unknown_device
  COMMAND tensorforge-generate --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama --prompt x
          --device toaster)
set_tests_properties(cli_rejects_unknown_device PROPERTIES
  PASS_REGULAR_EXPRESSION "error: unknown device toaster")
add_test(NAME cli_serve_rejects_a_bad_address
  COMMAND tensorforge-serve --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
          --address nowhere)
set_tests_properties(cli_serve_rejects_a_bad_address PROPERTIES
  PASS_REGULAR_EXPRESSION "error: server: not an IPv4 address: nowhere")
add_test(NAME cli_load_reports_a_missing_server
  COMMAND tensorforge-load --port 1 --requests 1 --rates 1000)
set_tests_properties(cli_load_reports_a_missing_server PROPERTIES
  PASS_REGULAR_EXPRESSION "error: no request was completed")
add_test(NAME cli_simulates COMMAND tensorforge-simulate --requests 20 --seeds 1)
set_tests_properties(cli_simulates PROPERTIES PASS_REGULAR_EXPRESSION "oracle,9,")
add_test(NAME cli_benchmarks
  COMMAND tensorforge-bench --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
          --prompt-tokens 20 --new-tokens 5 --max-concurrency 4)
set_tests_properties(cli_benchmarks PROPERTIES PASS_REGULAR_EXPRESSION "\n4,")
add_test(NAME cli_profiles
  COMMAND tensorforge-profile --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
          --max-rows 64 --rounds 1 --kernels tiled)
set_tests_properties(cli_profiles PROPERTIES PASS_REGULAR_EXPRESSION "\ntiled,[0-9]+,[0-9]+")
add_test(NAME cli_measures_perplexity
  COMMAND tensorforge-perplexity --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
          --file ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt --window 32 --max-tokens 100)
set_tests_properties(cli_measures_perplexity PROPERTIES PASS_REGULAR_EXPRESSION "\nint4,[0-9.]+,93,")
add_test(NAME cli_profiles_attention
  COMMAND tensorforge-profile --model ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny_llama
          --op attention --rows 1,4 --rounds 1)
set_tests_properties(cli_profiles_attention PROPERTIES
  PASS_REGULAR_EXPRESSION ",4,1,4096,[0-9.]+,")
add_test(NAME cli_simulates_a_measured_profile
  COMMAND tensorforge-simulate --requests 20 --seeds 1 --rates 0.5
          --profile-file ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/linear_profile.csv)
set_tests_properties(cli_simulates_a_measured_profile PROPERTIES
  PASS_REGULAR_EXPRESSION "oracle,0.5,")
