cmake_minimum_required(VERSION 3.25)
project(cnnruntime VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Keep executables, DLLs and registry.json together for every configuration.
foreach(_cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${_cfg}" _CFG)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${_CFG} "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${_CFG} "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${_CFG} "${CMAKE_BINARY_DIR}/lib")
endforeach()

add_library(cnnruntime STATIC src/arena.c)
target_include_directories(cnnruntime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(cnnruntime PRIVATE _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(cnnruntime PRIVATE /W4)
endif()

enable_testing()
add_executable(test_arena tests/test_arena.c)
target_link_libraries(test_arena PRIVATE cnnruntime)
target_include_directories(test_arena PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
add_test(NAME arena COMMAND test_arena)
