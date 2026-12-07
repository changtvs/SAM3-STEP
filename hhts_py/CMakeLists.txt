cmake_minimum_required(VERSION 3.18)
project(hhts_py LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PYBIND11_FINDPYTHON ON)

find_package(pybind11 CONFIG REQUIRED)

# Path to the upstream HHTS C++ submodule
set(HHTS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../submodules/hhts")
if(NOT EXISTS "${HHTS_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR
    "HHTS submodule not found at '${HHTS_ROOT}'. "
    "Run `git submodule update --init --recursive` first."
  )
endif()

# Build only the headless core library target (hhts::hhts)
set(HHTS_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(HHTS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HHTS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(HHTS_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)

add_subdirectory("${HHTS_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/hhts_build" EXCLUDE_FROM_ALL)

pybind11_add_module(_hhts_py MODULE
  "${CMAKE_CURRENT_LIST_DIR}/src/bindings.cpp"
)

target_link_libraries(_hhts_py PRIVATE hhts::hhts)

# Install compiled extension into the Python package directory
if(DEFINED SKBUILD_PLATLIB_DIR)
  install(TARGETS _hhts_py
    LIBRARY DESTINATION "${SKBUILD_PLATLIB_DIR}/hhts_py"
    RUNTIME DESTINATION "${SKBUILD_PLATLIB_DIR}/hhts_py"
    ARCHIVE DESTINATION "${SKBUILD_PLATLIB_DIR}/hhts_py"
  )
else()
  install(TARGETS _hhts_py
    LIBRARY DESTINATION "hhts_py"
    RUNTIME DESTINATION "hhts_py"
    ARCHIVE DESTINATION "hhts_py"
  )
endif()
