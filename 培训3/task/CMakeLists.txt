cmake_minimum_required(VERSION 3.15)

project(buff)

find_package(OpenCV 4.5.0)

add_executable(task task.cpp)

target_link_libraries(task ${OpenCV_LIBRARIES})