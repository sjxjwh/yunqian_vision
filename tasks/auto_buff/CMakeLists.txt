cmake_minimum_required(VERSION 3.16)

find_package(Ceres REQUIRED)

add_library(auto_buff OBJECT 
    buff_type.cpp
    buff_detector.cpp
    buff_solver.cpp
    buff_aimer.cpp
    buff_target.cpp
    yolo11_buff.cpp
)

target_link_libraries(auto_buff auto_aim serial ${CERES_LIBRARIES})
if(OpenVINO_FOUND)
  target_compile_definitions(auto_buff PUBLIC SP_WITH_OPENVINO)
  target_link_libraries(auto_buff openvino::runtime)
endif()