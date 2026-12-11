# Unit tests of the KiFive Live Link pure C++17 core (Source/KiFiveLiveLink/Private/Core).
# No Unreal Engine needed, no external dependencies.
#
#   cmake -S unreal/KiFiveLiveLink/Tests -B build/kifive-ue-tests
#   cmake --build build/kifive-ue-tests -j
#   ctest --test-dir build/kifive-ue-tests --output-on-failure
#
# Options: -DKIFIVE_SANITIZE=OFF (ASan+UBSan are on by default), -DKIFIVE_WERROR=OFF,
#          -DCMAKE_CXX_STANDARD=20 (Unreal 5.3+ compiles C++20; the core must build as 17 and 20).
cmake_minimum_required(VERSION 3.16)
project(KiFiveLiveLinkCoreTests LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(KIFIVE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" ON)
option(KIFIVE_WERROR "Treat warnings as errors" ON)

set(KIFIVE_CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Source/KiFiveLiveLink/Private/Core)
get_filename_component(KIFIVE_VECTORS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../protocol/testvectors ABSOLUTE)

add_library(kifive_core STATIC
  ${KIFIVE_CORE_DIR}/KiFiveWire.cpp
  ${KIFIVE_CORE_DIR}/KiFiveSkeleton.cpp
  ${KIFIVE_CORE_DIR}/KiFiveConnection.cpp
  ${KIFIVE_CORE_DIR}/KiFiveSubjectRegistry.cpp
  ${KIFIVE_CORE_DIR}/KiFiveRetarget.cpp)
target_include_directories(kifive_core PUBLIC ${KIFIVE_CORE_DIR})

add_executable(kifive_core_tests
  test_main.cpp
  test_math.cpp
  test_wire.cpp
  test_fuzz.cpp
  test_registry.cpp
  test_connection.cpp
  test_retarget.cpp
  test_hub_fixture.cpp)
target_link_libraries(kifive_core_tests PRIVATE kifive_core)
target_compile_definitions(kifive_core_tests PRIVATE
  KIFIVE_TESTVECTORS_DIR="${KIFIVE_VECTORS_DIR}"
  KIFIVE_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # The core is compiled like an Unreal module: no exceptions, no RTTI, strict conversions
  # (MSVC treats narrowing conversions as warnings-as-errors in many UE configurations).
  set(KIFIVE_COMMON_FLAGS -Wall -Wextra -Wpedantic -Wshadow -Wundef -Wcast-qual -fno-exceptions -fno-rtti)
  target_compile_options(kifive_core PRIVATE ${KIFIVE_COMMON_FLAGS}
    -Wconversion -Wsign-conversion -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual)
  target_compile_options(kifive_core_tests PRIVATE ${KIFIVE_COMMON_FLAGS})
  if(KIFIVE_WERROR)
    target_compile_options(kifive_core PRIVATE -Werror)
    target_compile_options(kifive_core_tests PRIVATE -Werror)
  endif()
  if(KIFIVE_SANITIZE)
    set(KIFIVE_SAN -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_compile_options(kifive_core PRIVATE ${KIFIVE_SAN})
    target_compile_options(kifive_core_tests PRIVATE ${KIFIVE_SAN})
    target_link_options(kifive_core_tests PRIVATE ${KIFIVE_SAN})
  endif()
elseif(MSVC)
  # Same model as above: core AND tests without exceptions and RTTI (kf_test.h uses neither).
  # _HAS_EXCEPTIONS must be identical in every translation unit linked into one binary: with
  # _HAS_EXCEPTIONS=0 the MSVC STL defines std::bad_alloc, std::length_error, ... (and the inline
  # code that raises them) differently, so linking such a core into exception-enabled test code is
  # an ODR violation. CMake's default /EHsc and /GR are removed so that /EHs-c- and /GR- do not
  # trigger "D9025: overriding '/EHs' with '/EHs-'".
  string(REGEX REPLACE "/EH[a-z-]*" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  string(REGEX REPLACE "/GR-?" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  set(KIFIVE_COMMON_FLAGS /W4 /permissive- /EHs-c- /GR-)
  target_compile_options(kifive_core PRIVATE ${KIFIVE_COMMON_FLAGS})
  target_compile_options(kifive_core_tests PRIVATE ${KIFIVE_COMMON_FLAGS})
  target_compile_definitions(kifive_core PRIVATE _HAS_EXCEPTIONS=0)
  # The tests use std::getenv (C4996 "may be unsafe" in the UCRT).
  target_compile_definitions(kifive_core_tests PRIVATE _HAS_EXCEPTIONS=0 _CRT_SECURE_NO_WARNINGS)
  if(KIFIVE_WERROR)
    target_compile_options(kifive_core PRIVATE /WX)
  endif()
endif()

enable_testing()
add_test(NAME kifive_core_tests COMMAND kifive_core_tests --vectors ${KIFIVE_VECTORS_DIR})
