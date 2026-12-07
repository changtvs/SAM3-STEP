cmake_minimum_required(VERSION 3.18)
project(etps_py LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PYBIND11_FINDPYTHON ON)

find_package(pybind11 CONFIG REQUIRED)
find_package(OpenCV REQUIRED)

# Path to the ETPS C++ submodule
set(ETPS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../submodules/etps")

file(GLOB ETPS_SOURCES
  "${ETPS_ROOT}/src/*.cpp"
)

# Exclude the standalone CLI entry point (spixel.cpp)
list(FILTER ETPS_SOURCES EXCLUDE REGEX ".*spixel\\.cpp$")

pybind11_add_module(_etps MODULE
  "${CMAKE_CURRENT_LIST_DIR}/src/bindings.cpp"
  ${ETPS_SOURCES}
)

target_include_directories(_etps PRIVATE
  "${ETPS_ROOT}/src"
  "${ETPS_ROOT}/src/contrib"
)

target_link_libraries(_etps PRIVATE ${OpenCV_LIBS})

# Install compiled extension into the Python package directory
if(DEFINED SKBUILD_PLATLIB_DIR)
  install(TARGETS _etps
    LIBRARY DESTINATION "${SKBUILD_PLATLIB_DIR}/etps_py"
    RUNTIME DESTINATION "${SKBUILD_PLATLIB_DIR}/etps_py"
    ARCHIVE DESTINATION "${SKBUILD_PLATLIB_DIR}/etps_py"
  )
else()
  install(TARGETS _etps
    LIBRARY DESTINATION "etps_py"
    RUNTIME DESTINATION "etps_py"
    ARCHIVE DESTINATION "etps_py"
  )
endif()
