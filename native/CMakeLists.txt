cmake_minimum_required(VERSION 3.18)
project(odin_native LANGUAGES CXX)

add_library(odin_native SHARED odin_native.cpp)
target_compile_features(odin_native PRIVATE cxx_std_17)
set_target_properties(odin_native PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
