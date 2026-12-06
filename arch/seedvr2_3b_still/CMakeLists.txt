# Built in radiance's tree with -DRAD_BUILD_SEEDVR2=ON, or standalone against an installed radiance
# (`cmake -S arch/seedvr2_3b_still -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see
# cmake/RadAddPlugin.cmake. Its patch projection kernel is plugin/seedvr2_gfx1201.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(seedvr2_3b_still LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
elseif(NOT RAD_BUILD_SEEDVR2)
  return()
endif()

rad_add_plugin(seedvr2_3b_still architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/seedvr2_3b_still.cpp)
