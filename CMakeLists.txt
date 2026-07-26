cmake_minimum_required(VERSION 3.16)
project(medical_image_crypto_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(USE_DCMTK "Enable DICOM input/output through DCMTK" ON)

find_package(OpenSSL REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(medical_crypto src/medical_crypto.cpp)

target_link_libraries(medical_crypto PRIVATE OpenSSL::Crypto ${OpenCV_LIBS})
target_include_directories(medical_crypto PRIVATE ${OpenCV_INCLUDE_DIRS})

if(USE_DCMTK)
    find_package(DCMTK CONFIG REQUIRED)

    message(STATUS "DCMTK found: DICOM support enabled")
    target_compile_definitions(medical_crypto PRIVATE USE_DCMTK)

    target_include_directories(medical_crypto PRIVATE
        C:/vcpkg/installed/x64-windows/include
    )

    target_link_libraries(medical_crypto PRIVATE
        C:/vcpkg/installed/x64-windows/lib/dcmdata.lib
        C:/vcpkg/installed/x64-windows/lib/dcmimgle.lib
        C:/vcpkg/installed/x64-windows/lib/ofstd.lib
        C:/vcpkg/installed/x64-windows/lib/oflog.lib
    )
endif()

if(MSVC)
    target_compile_options(medical_crypto PRIVATE /W4 /O2)
else()
    target_compile_options(medical_crypto PRIVATE -Wall -Wextra -O3)
endif()