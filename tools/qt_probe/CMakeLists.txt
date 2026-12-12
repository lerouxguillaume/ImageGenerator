# qt_probe: a Qt Quick window that proves the toolkit on a system, before the
# app's own window is written (roadmap_ui.md, step 0). A project of its own:
# the app's CMakeLists.txt does not know Qt yet.
#
#   Linux:    cmake -S tools/qt_probe -B build-qt-probe -DCMAKE_PREFIX_PATH=$HOME/libs/qt/6.12.1/gcc_64
#   Windows:  bash tools/qt_probe/build-windows.sh
cmake_minimum_required(VERSION 3.22)
project(QtProbe CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Qt6 6.12 REQUIRED COMPONENTS Core Gui Qml Quick)
qt_standard_project_setup(REQUIRES 6.12)

qt_add_executable(qt_probe main.cpp)
qt_add_qml_module(qt_probe
    URI Probe
    QML_FILES Main.qml)
target_link_libraries(qt_probe PRIVATE Qt6::Core Qt6::Gui Qt6::Qml Qt6::Quick)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(qt_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()
# On Windows: a console program, as the app is (its commands print there), and
# the C++ runtime as a DLL. Qt's libraries load libstdc++-6.dll; a program
# that carried its own copy inside it (-static-libstdc++, as the app's exe
# does today) would run two C++ runtimes at once.
if(WIN32)
    set_target_properties(qt_probe PROPERTIES WIN32_EXECUTABLE OFF)
endif()
