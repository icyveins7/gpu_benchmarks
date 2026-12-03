cmake_minimum_required(VERSION 3.24)

project(
  "proj_basicops"
DESCRIPTION "Basic operations"
  LANGUAGES CXX CUDA)

# --------------------
set_source_files_properties(basicops.cu PROPERTIES LANGUAGE CUDA)

foreach(_type int float double cuComplex)
  string(TOLOWER "${_type}" _suffix)
  add_executable(basicops_${_suffix})
  target_include_directories(basicops_${_suffix}
                             PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_sources(basicops_${_suffix} PRIVATE ${PROJECT_SOURCE_DIR}/basicops.cu)
  target_compile_options(basicops_${_suffix} PRIVATE -DBASICOPS_TYPE=${_type})
endforeach()

# --------------------
set_source_files_properties(inflate.cu PROPERTIES LANGUAGE CUDA)
add_executable(inflate)

target_include_directories(inflate
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  inflate PRIVATE
  ${PROJECT_SOURCE_DIR}/inflate.cu
)
# --------------------
set_source_files_properties(deflate.cu PROPERTIES LANGUAGE CUDA)
add_executable(deflate)

target_include_directories(deflate
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  deflate PRIVATE
  ${PROJECT_SOURCE_DIR}/deflate.cu
)
# --------------------
set_source_files_properties(run_length_encode.cu PROPERTIES LANGUAGE CUDA)
add_executable(run_length_encode)

target_include_directories(run_length_encode
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  run_length_encode PRIVATE
  ${PROJECT_SOURCE_DIR}/run_length_encode.cu
)
# --------------------
set_source_files_properties(transpose.cu PROPERTIES LANGUAGE CUDA)
add_executable(transpose)

target_include_directories(transpose
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  transpose PRIVATE
  ${PROJECT_SOURCE_DIR}/transpose.cu
)
# --------------------
set_source_files_properties(cub_using_device_length.cu PROPERTIES LANGUAGE CUDA)
add_executable(cub_using_device_length)

target_include_directories(cub_using_device_length
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

# Turn this on, otherwise CDP doesn't work with CUB
set_property(TARGET cub_using_device_length PROPERTY CUDA_SEPARABLE_COMPILATION ON)
# Avoid linking an older system libcudadevrt, which causes undefined __cudaCDP2* symbols.
find_library(CUDA_DEVICE_RUNTIME_LIBRARY NAMES cudadevrt
             PATHS ${CUDAToolkit_LIBRARY_DIR} NO_DEFAULT_PATH REQUIRED NO_CACHE)
target_link_libraries(cub_using_device_length PRIVATE ${CUDA_DEVICE_RUNTIME_LIBRARY})

target_sources(
  cub_using_device_length PRIVATE
  ${PROJECT_SOURCE_DIR}/cub_using_device_length.cu
  ${PROJECT_SOURCE_DIR}/../src/containers/streams.cu
)
# --------------------
set_source_files_properties(cub_combine_sequence_starts_and_lengths.cu PROPERTIES LANGUAGE CUDA)
add_executable(cub_combine_sequence_starts_and_lengths)

target_include_directories(cub_combine_sequence_starts_and_lengths
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  cub_combine_sequence_starts_and_lengths PRIVATE
  ${PROJECT_SOURCE_DIR}/cub_combine_sequence_starts_and_lengths.cu
)
# --------------------
set_source_files_properties(gather_vs_custom.cu PROPERTIES LANGUAGE CUDA)
add_executable(gather_vs_custom)

target_include_directories(gather_vs_custom
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  gather_vs_custom PRIVATE
  ${PROJECT_SOURCE_DIR}/gather_vs_custom.cu
)
add_executable(gather_vs_custom2)

target_include_directories(gather_vs_custom2
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  gather_vs_custom2 PRIVATE
  ${PROJECT_SOURCE_DIR}/gather_vs_custom.cu
)
target_compile_options(gather_vs_custom2 PRIVATE -DGATHER_TWO_ARRAYS)

# -------------------- Tests
if (GTEST_FOUND)
  add_executable(test_transpose test_transpose.cu ${GENERIC_TEST_MAIN})
  target_link_libraries(test_transpose GTest::gtest)
  gtest_discover_tests(test_transpose)
endif()

# --------------------
set_source_files_properties(events_vs_nvtx.cu PROPERTIES LANGUAGE CUDA)
add_executable(events_vs_nvtx)

target_include_directories(events_vs_nvtx
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  events_vs_nvtx PRIVATE
  ${PROJECT_SOURCE_DIR}/events_vs_nvtx.cu
)

# --------------------
add_executable(pageable_vs_staged_h2d pageable_vs_staged_h2d.cu)

# --------------------
set_source_files_properties(profile_sections_example.cu PROPERTIES LANGUAGE CUDA)
foreach(_target IN ITEMS
    profile_sections_example
    profile_sections_example_nvtx
    profile_sections_example_cudaProfilerApi)
  add_executable(${_target})
  target_include_directories(${_target}
                             PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_sources(${_target} PRIVATE
                 ${PROJECT_SOURCE_DIR}/profile_sections_example.cu)
endforeach()

target_compile_definitions(profile_sections_example
                           PRIVATE PROFILE_SECTIONS_CONTINUOUS)
target_compile_definitions(profile_sections_example_nvtx
                           PRIVATE PROFILE_SECTIONS_NVTX)
target_compile_definitions(profile_sections_example_cudaProfilerApi
                           PRIVATE PROFILE_SECTIONS_CUDA_PROFILER_API)

# --------------------
set_source_files_properties(basic_stream_compaction.cu PROPERTIES LANGUAGE CUDA)
add_executable(basic_stream_compaction)

target_include_directories(basic_stream_compaction
                           PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                           )

target_sources(
  basic_stream_compaction PRIVATE
  ${PROJECT_SOURCE_DIR}/basic_stream_compaction.cu
  ${PROJECT_SOURCE_DIR}/../src/containers/streams.cu
)

# --------------------
add_executable(default_stream_probe default_stream_probe.cu)

# # -------------------- Tests
# if (GTEST_FOUND)
#   message("Enabling tests for proj_basicops")
#
#   # --------------------
#   add_executable(test_bitset test_bitset.cu)
#   target_link_libraries(test_bitset GTest::gtest_main)
#   gtest_discover_tests(test_bitset)
# endif()
