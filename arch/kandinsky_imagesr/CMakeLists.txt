# Built in radiance's tree with -DRAD_BUILD_IMAGESR=ON, or standalone against an installed radiance
# (`cmake -S arch/kandinsky_imagesr -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see
# cmake/RadAddPlugin.cmake. Its kernels are plugin/imagesr_ref.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(kandinsky_imagesr LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
elseif(NOT RAD_BUILD_IMAGESR)
  return()
endif()

rad_add_plugin(kandinsky_imagesr architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/kandinsky_imagesr.cpp)
