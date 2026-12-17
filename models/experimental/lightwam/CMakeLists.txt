cmake_minimum_required(VERSION 3.20)

project(demo-lightwam)

# demo-lightwam — one observation's latent, prompt embedding and state to an action chunk
add_executable(${PROJECT_NAME}
    demo.cpp
)
