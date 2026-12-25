cmake_minimum_required(VERSION 3.16)

add_library(omniperception OBJECT 
    decider.cpp
    perceptron.cpp
)
if(OpenVINO_FOUND)
  target_compile_definitions(omniperception PUBLIC SP_WITH_OPENVINO)
  target_link_libraries(omniperception openvino::runtime)
endif()