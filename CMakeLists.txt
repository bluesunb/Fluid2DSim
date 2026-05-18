cmake_minimum_required(VERSION 4.1)
project(Fluid2DSim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(USE_SFML2 "Use SFML 2.x for graphics rendering" ON)
 if (USE_SFML2)
     set(SFML_ROOT "/opt/homebrew/Cellar/sfml@2/2.6.2_1")
     list(APPEND CMAKE_PREFIX_PATH "${SFML_ROOT}/lib/cmake/SFML")
     find_package(SFML 2 COMPONENTS graphics window system REQUIRED)
     if(NOT SFML_FOUND)
         message(FATAL_ERROR "SFML not found. Please install SFML 2.x or higher.")
     endif()
 else ()
     set(SFML_ROOT "/opt/homebrew/Cellar/sfml/3.0.1")
     list(APPEND CMAKE_PREFIX_PATH "${SFML_ROOT}/lib/cmake/SFML")
     find_package(SFML 3 COMPONENTS Graphics Window System REQUIRED)
     if(NOT SFML_FOUND)
         message(FATAL_ERROR "SFML 3 not found. Please install SFML 3 or higher.")
     endif()
 endif ()


configure_file(
    ${CMAKE_SOURCE_DIR}/shaders/FluidKernels.metal
    ${CMAKE_BINARY_DIR}/FluidKernels.metal
)

add_executable(Fluid2DSim src/main.cpp src/MetalFluid.mm src/MetalFluid.hpp)

if (USE_SFML2)
    target_link_libraries(${PROJECT_NAME} sfml-graphics)
else ()
    target_link_libraries(${PROJECT_NAME} SFML::Graphics)
endif ()

target_link_libraries(${PROJECT_NAME} "-framework Metal" "-framework Foundation")

target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_20)