cmake_minimum_required(VERSION 3.20)

project(demo-lightwam)

# demo-lightwam — runs the stages built so far on a reference dump and compares them
add_executable(${PROJECT_NAME}
    demo.cpp
)

add_dependencies(${PROJECT_NAME} experimental-lightwam-shaders)
