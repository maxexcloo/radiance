# seedvr2_gfx1201 -- SeedVR2's patch projection (arch/seedvr2_3b_still) for gfx1201.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(seedvr2_gfx1201 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  enable_language(HIP)
  rad_plugin_defaults()
endif()

rad_add_plugin(seedvr2_gfx1201 kernels HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/patch_projection_gfx1201.hip
               GPU_TARGETS gfx1201)
