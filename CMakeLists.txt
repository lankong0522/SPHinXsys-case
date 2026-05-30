cmake_minimum_required(VERSION 3.23)
project(CrossPlatformProject CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 设置头文件路径
include_directories(include)

# 设置源文件
file(GLOB SRC_FILES 
    "src/*.cpp"  
)

# 设置入口文件
file(GLOB RUN_FILES "run/sph_test.cpp")
set(SPHINXSYS_USE ON)
if(SPHINXSYS_USE)
    set(SPHINXSYS_USE_3D ON)
endif()

list(APPEND SRC_FILES ${RUN_FILES})

# 设置可执行文件的名称
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        set(TARGET_NAME "linux-gcc-release")
    elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(TARGET_NAME "linux-gcc-debug")
    elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    	set(TARGET_NAME "linux-gcc-rel-info")
    endif()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        set(TARGET_NAME "windows-msvc-release")
    elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(TARGET_NAME "windows-msvc-debug")
    endif()
else()
    set(TARGET_NAME "main")
endif()

# 添加可执行文件，名称由 TARGET_NAME 变量决定
add_executable(${TARGET_NAME} ${SRC_FILES})

# 设置输出目录为 bin
set_target_properties(${TARGET_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/../bin
)
find_package(Eigen3 CONFIG REQUIRED)
target_link_libraries(${TARGET_NAME} PRIVATE Eigen3::Eigen)

if(SPHINXSYS_USE)
  include(/home/lankong/packge/cmake/ConfigureSPHinXsys.cmake)
endif()

