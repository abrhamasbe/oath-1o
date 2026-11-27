cmake_minimum_required(VERSION 3.20)
project(oath_runtime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OATH_ENABLE_VULKAN "Link Vulkan SDK if present (dynamic loader always active)" ON)

if(MSVC)
    add_compile_options(/W4 /O2 /arch:AVX2 /fp:fast)
else()
    add_compile_options(-Wall -Wextra -Werror -O3 -pthread)
endif()

add_library(oath_runtime_core STATIC
    ggml_oath_ops.cpp
    paged_kv_512k.cpp
)
target_include_directories(oath_runtime_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(OATH_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        target_compile_definitions(oath_runtime_core PUBLIC OATH_HAVE_VULKAN_SDK=1)
        target_link_libraries(oath_runtime_core PUBLIC Vulkan::Vulkan)
    endif()
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(oath_runtime_core PUBLIC dl pthread)
endif()

add_executable(oath-runtime server.cpp)
target_link_libraries(oath-runtime PRIVATE oath_runtime_core)
if(WIN32)
    target_link_libraries(oath-runtime PRIVATE ws2_32)
endif()

enable_testing()
add_executable(oath_runtime_tests tests/test_runtime_core.cpp)
target_link_libraries(oath_runtime_tests PRIVATE oath_runtime_core)
set(OATH_TEST_MODEL "" CACHE FILEPATH "Tiny exported .oath model for CTest generation coverage")
if(OATH_TEST_MODEL)
    add_test(NAME oath_runtime_core_suite COMMAND oath_runtime_tests "${OATH_TEST_MODEL}")
else()
    add_test(NAME oath_runtime_core_suite COMMAND oath_runtime_tests)
endif()
