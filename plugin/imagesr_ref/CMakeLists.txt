# imagesr_ref -- Kandinsky ImageSR's own ops (arch/kandinsky_imagesr), as a host reference library
# and, on a gfx1201 build, as imagesr_gfx1201 with device rows over the same host rows.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(imagesr_ref LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

# The host reference rounds as the device does: no FMA contraction.
rad_add_plugin(imagesr_ref kernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/imagesr_ref.cpp)
target_compile_options(imagesr_ref PRIVATE -ffp-contract=off)

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(IMAGESR_GPU_TARGETS "^gfx1201$")
endif()
if(IMAGESR_GPU_TARGETS)
  rad_add_plugin(imagesr_gfx1201 kernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/imagesr_ref.cpp
                 HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/imagesr_hip.hip GPU_TARGETS ${IMAGESR_GPU_TARGETS})
  target_compile_definitions(imagesr_gfx1201 PRIVATE IMAGESR_WITH_HIP=1)
  target_compile_options(imagesr_gfx1201 PRIVATE -ffp-contract=off)
endif()
