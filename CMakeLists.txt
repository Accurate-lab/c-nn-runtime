cmake_minimum_required(VERSION 3.25)
project(cnnruntime VERSION 0.13.1 LANGUAGES C CXX)
find_package(OpenMP)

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

add_library(cnnruntime STATIC
    src/arena.c
    src/dll_loader.c
    src/graph.c
    src/nn_registry.c
    src/loss.c
    src/optimizer.c
    src/checkpoint.c
)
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

function(add_nn_operator target source)
    add_library(${target} SHARED ${source})
    set_target_properties(${target} PROPERTIES PREFIX "")
    target_link_libraries(${target} PRIVATE cnnruntime)
    target_compile_definitions(${target} PRIVATE NN_OPS_EXPORTS _CRT_SECURE_NO_WARNINGS)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    endif()
endfunction()

add_nn_operator(fc ops/fc/fc.c)
add_nn_operator(relu ops/relu/relu.c)
add_nn_operator(conv2d ops/conv2d/conv2d.c)
if(OpenMP_C_FOUND)
    target_link_libraries(conv2d PRIVATE OpenMP::OpenMP_C)
    target_link_libraries(fc PRIVATE OpenMP::OpenMP_C)
    if(MSVC)
        target_compile_options(conv2d PRIVATE /arch:AVX2 /fp:fast)
        target_compile_definitions(conv2d PRIVATE NN_AVX2=1)
    endif()
else()
    message(FATAL_ERROR "OpenMP for C is required by optimized Conv2d")
endif()
add_nn_operator(maxpool2d ops/maxpool2d/maxpool2d.c)
add_nn_operator(flatten ops/flatten/flatten.c)
add_nn_operator(dropout ops/dropout/dropout.c)
if(MSVC)
    foreach(_op fc relu maxpool2d flatten dropout)
        target_compile_options(${_op} PRIVATE /arch:AVX2 /fp:fast)
        target_compile_definitions(${_op} PRIVATE NN_AVX2=1)
    endforeach()
endif()
add_custom_command(TARGET fc POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/config/registry.json"
            "$<TARGET_FILE_DIR:fc>/registry.json"
    VERBATIM
)

add_executable(test_registry tests/test_registry.c)
target_link_libraries(test_registry PRIVATE cnnruntime)
target_include_directories(test_registry PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_registry PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_registry fc relu conv2d maxpool2d flatten dropout)
add_test(NAME registry COMMAND test_registry registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_grad_check tests/test_grad_check.c)
target_link_libraries(test_grad_check PRIVATE cnnruntime)
target_include_directories(test_grad_check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
add_dependencies(test_grad_check fc relu)
add_test(NAME grad_check COMMAND test_grad_check registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_graph tests/test_graph.c)
target_link_libraries(test_graph PRIVATE cnnruntime)
target_include_directories(test_graph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
add_dependencies(test_graph fc relu)
add_test(NAME graph COMMAND test_graph registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(mlp_xor examples/mlp_xor.c)
target_link_libraries(mlp_xor PRIVATE cnnruntime)
add_dependencies(mlp_xor fc relu)
add_test(NAME xor_training COMMAND mlp_xor --config registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_library(cnnruntime_cpp STATIC cpp/runtime.cpp)
target_link_libraries(cnnruntime_cpp PUBLIC cnnruntime)
target_include_directories(cnnruntime_cpp PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
if(MSVC)
    target_compile_options(cnnruntime_cpp PRIVATE /W4)
endif()

add_executable(mlp_xor_cpp examples/mlp_xor_cpp.cpp)
target_link_libraries(mlp_xor_cpp PRIVATE cnnruntime_cpp)
add_dependencies(mlp_xor_cpp fc relu)
add_test(NAME cpp_facade_xor COMMAND mlp_xor_cpp registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_adam tests/test_adam.c)
target_link_libraries(test_adam PRIVATE cnnruntime)
target_include_directories(test_adam PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_adam PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_adam fc relu)
add_test(NAME adam COMMAND test_adam registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME xor_adam COMMAND mlp_xor_cpp registry.json adam
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_checkpoint tests/test_checkpoint.c)
target_link_libraries(test_checkpoint PRIVATE cnnruntime)
target_include_directories(test_checkpoint PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_checkpoint PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_checkpoint fc relu)
add_test(NAME checkpoint COMMAND test_checkpoint registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_conv2d tests/test_conv2d.c)
target_link_libraries(test_conv2d PRIVATE cnnruntime)
target_include_directories(test_conv2d PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_conv2d PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_conv2d fc relu conv2d)
add_test(NAME conv2d COMMAND test_conv2d registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_maxpool2d tests/test_maxpool2d.c)
target_link_libraries(test_maxpool2d PRIVATE cnnruntime)
target_include_directories(test_maxpool2d PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_maxpool2d PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_maxpool2d fc relu conv2d maxpool2d)
add_test(NAME maxpool2d COMMAND test_maxpool2d registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_flatten tests/test_flatten.c)
target_link_libraries(test_flatten PRIVATE cnnruntime)
target_include_directories(test_flatten PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_flatten PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_flatten fc relu conv2d maxpool2d flatten dropout)
add_test(NAME flatten COMMAND test_flatten registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(test_dropout tests/test_dropout.c)
target_link_libraries(test_dropout PRIVATE cnnruntime)
target_include_directories(test_dropout PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(test_dropout PRIVATE _CRT_SECURE_NO_WARNINGS)
add_dependencies(test_dropout fc relu conv2d maxpool2d flatten dropout)
add_test(NAME dropout COMMAND test_dropout registry.json
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Ctrl+F5 in Visual Studio must use the directory containing registry.json
# and the operator DLLs, not the generated .vcxproj directory.
if(MSVC)
    set_target_properties(mlp_xor PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:mlp_xor>")
    set_target_properties(mlp_xor_cpp PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:mlp_xor_cpp>")
endif()

add_executable(mlp_mnist examples/mlp_mnist.cpp)
target_link_libraries(mlp_mnist PRIVATE cnnruntime_cpp)
add_dependencies(mlp_mnist fc relu)

add_executable(cnn_mnist_eval examples/cnn_mnist_eval.cpp)
target_link_libraries(cnn_mnist_eval PRIVATE cnnruntime_cpp)
add_dependencies(cnn_mnist_eval fc relu conv2d maxpool2d flatten dropout)

add_executable(cnn_mnist_train examples/cnn_mnist_train.cpp)
target_link_libraries(cnn_mnist_train PRIVATE cnnruntime_cpp)
add_dependencies(cnn_mnist_train fc relu conv2d maxpool2d flatten dropout)

add_executable(profile_c_runtime bench/profile_c_runtime.cpp)
target_link_libraries(profile_c_runtime PRIVATE cnnruntime_cpp)
target_link_libraries(profile_c_runtime PRIVATE conv2d)
add_dependencies(profile_c_runtime fc relu conv2d maxpool2d flatten dropout)

add_executable(digits_mlp_bench bench/mlp_digits_train.cpp)
target_link_libraries(digits_mlp_bench PRIVATE cnnruntime_cpp)
add_dependencies(digits_mlp_bench fc relu)
