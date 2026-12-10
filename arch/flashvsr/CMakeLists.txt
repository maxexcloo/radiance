# Built in radiance's tree with -DRAD_BUILD_FLASHVSR=ON, or standalone against an installed radiance
# (`cmake -S arch/flashvsr -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see
# cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(flashvsr LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
elseif(NOT RAD_BUILD_FLASHVSR)
  return()
endif()

rad_add_plugin(flashvsr architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/flashvsr.cpp)
