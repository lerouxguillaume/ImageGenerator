cmake_minimum_required(VERSION 3.14)
project(ImageGenerator CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(USE_CUDA  "Enable CUDA GPU acceleration via ONNX Runtime" OFF)
option(USE_DML   "Enable DirectML GPU acceleration via ONNX Runtime (Windows)" OFF)
option(USE_GENAI "Enable ONNX Runtime GenAI for offline LLM prompt enhancement" OFF)

# ── Find SFML ─────────────────────────────────────────────────────────────────
# If SFML is not in a standard location, set SFML_DIR:
#   cmake -DSFML_DIR=/path/to/sfml/lib/cmake/SFML ..
find_package(SFML 2.5 COMPONENTS graphics window system REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(OpenCV REQUIRED)

if(NOT DEFINED ONNXRUNTIME_ROOT)
    if(WIN32)
        set(ONNXRUNTIME_ROOT "C:/onnxruntime" CACHE PATH "ONNX Runtime root directory")
    elseif(APPLE)
        set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "ONNX Runtime root directory")
    elseif(USE_CUDA)
        set(ONNXRUNTIME_ROOT "$ENV{HOME}/libs/onnxruntime/onnxruntime-linux-x64-gpu_cuda13-1.32.0" CACHE PATH "ONNX Runtime root directory")
    else()
        set(ONNXRUNTIME_ROOT "$ENV{HOME}/libs/onnxruntime/onnxruntime-linux-x64-1.32.0" CACHE PATH "ONNX Runtime root directory")
    endif()
endif()
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include")
    message(FATAL_ERROR
        "ONNX Runtime not found in ${ONNXRUNTIME_ROOT} (no include/ folder there).\n"
        "Unpack a release of ONNX Runtime 1.32.0 and give its folder: -DONNXRUNTIME_ROOT=/path/to/onnxruntime-...\n"
        "(docs/build_system.md)")
endif()
# On Windows the import library is onnxruntime.lib; set it directly to avoid
# find_library suffix mismatches during Linux→Windows cross-compilation.
if(WIN32)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
    if(NOT EXISTS "${ONNXRUNTIME_LIB}")
        message(FATAL_ERROR "ONNX Runtime import library not found: ${ONNXRUNTIME_LIB}")
    endif()
else()
    # Looked for again at each configure, and only in ONNXRUNTIME_ROOT: a cached
    # result kept a build folder on the library of the previous root after
    # ONNXRUNTIME_ROOT had changed (the new headers with the old library).
    unset(ONNXRUNTIME_LIB CACHE)
    find_library(ONNXRUNTIME_LIB onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
endif()

# Sources are globbed on purpose: no list to maintain. The price: every .cpp
# under src/ is compiled, a stray debug file included, and cmake must be re-run
# after a file is added or removed (docs/build_system.md).
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS
        "src/*.cpp"
        "src/*.h"
)

# ── The headless code: one static library for the app and the tests ───────────
# Everything that needs neither SFML, OpenCV nor ONNX Runtime (rules, parsers,
# the import, the config). Listed by hand: these files sit among others in
# src/sd/ and elsewhere. A file added here is compiled once, for the app and for
# domain_tests; a headless file that is NOT added here is still built into the
# app by the glob, and domain_tests fails to link if a test uses it.
set(DOMAIN_SOURCES
    src/prompt/ClipTokenizer.cpp
    src/sampling/SdScheduler.cpp
    src/sampling/SdSampler.cpp
    src/prompt/PromptParser.cpp
    src/prompt/WeightedPrompt.cpp
    src/prompt/PromptCompiler.cpp
    src/prompt/PromptMerge.cpp
    src/prompt/PromptBlocks.cpp
    src/prompt/PromptChunks.cpp
    src/sd/core/OnnxTextLength.cpp
    src/sd/core/OnnxControlInputs.cpp
    src/prompt/PromptTokenCount.cpp
    src/llm/EnhancementApply.cpp
    src/llm/LlmAnswer.cpp
    src/text/TextEditBuffer.cpp
    src/import/ImportedModelRegistry.cpp
    src/import/ImportPlan.cpp
    src/import/Sha256.cpp
    src/import/PythonEnvManager.cpp
    src/import/PythonEnvPlan.cpp
    src/import/PythonEnvSwitch.cpp
    src/platform/Subprocess.cpp
    src/platform/ZenityCommand.cpp
    src/platform/ExecutablePath.cpp
    src/import/ModelImporter.cpp
    src/import/SafetensorsInspector.cpp
    src/lora/LoraCatalog.cpp
    src/config/AppConfig.cpp
    src/presets/PresetManager.cpp
    src/sd/core/SdModelConfig.cpp
    src/controlnet/ControlNetInfo.cpp
    src/controlnet/ControlNetCatalog.cpp
    src/controlnet/ControlImageSpec.cpp
    src/controlnet/ControlJson.cpp
    src/sd/core/OnnxParser.cpp
    src/sd/core/OnnxIndex.cpp
    src/sd/core/LoraParser.cpp
    src/sd/core/LoraMath.cpp
    src/sd/core/SdLoraMatch.cpp
    src/managers/Logger.cpp
    src/gallery/OutputGallery.cpp
    src/gallery/ImageMetadata.cpp
    src/gallery/ParametersText.cpp
    src/gallery/ImageFile.cpp
    src/gallery/RecordSummary.cpp
    src/gallery/RecordHistory.cpp
    src/upscale/UpscalePlan.cpp
    src/detect/DetectorCatalog.cpp
    src/detect/ImageFit.cpp
    src/detect/DepthFit.cpp
    src/detect/YoloxDecode.cpp
    src/detect/SimccDecode.cpp
    src/detect/PoseLayout.cpp
    src/detect/PoseDrawing.cpp
    src/detect/PoseJson.cpp
    src/detail/DetailPlan.cpp
    src/inpaint/InpaintMask.cpp
    src/sheet/SheetLayout.cpp
    src/recolour/Recolour.cpp
    src/inpaint/MaskCanvas.cpp
    src/outpaint/OutpaintPlan.cpp
    src/region/RegionPlan.cpp
    src/gpu/GpuMemory.cpp
    src/gpu/GpuMemoryMonitor.cpp
    src/size/ImageSize.cpp
    src/preview/LatentPreview.cpp
    src/job/GenerationJobBuilder.cpp
    src/train/TrainDataset.cpp
    src/train/TrainScreen.cpp
    src/train/TrainImageFacts.cpp
    src/train/TrainChecks.cpp
    src/train/TrainSetup.cpp
    src/train/TrainRun.cpp
    src/train/LoraTrainer.cpp
    src/train/EpochSheet.cpp
    src/train/TrainHistory.cpp
    src/platform/SystemMemory.cpp
)
add_library(domain STATIC ${DOMAIN_SOURCES})
target_include_directories(domain PUBLIC src)
# ${CMAKE_DL_LIBS}: GpuMemoryMonitor opens the NVIDIA management library at run
# time (dlopen), so the card's memory is read without linking it.
target_link_libraries(domain PUBLIC nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(domain PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(UNIX)
    # As the app: symbols and frame pointers for the crash handler's backtrace.
    target_compile_options(domain PRIVATE -g -fno-omit-frame-pointer)
endif()
# The app's glob below must not compile them a second time.
foreach(_source ${DOMAIN_SOURCES})
    list(REMOVE_ITEM SOURCES "${CMAKE_SOURCE_DIR}/${_source}")
endforeach()

# Embed the application icon.
# Generate all icon assets first with:  python scripts/generate_icon.py
if(WIN32)
    # Embeds icon into the .exe via windres.
    list(APPEND SOURCES resources/app.rc)
    set_source_files_properties(resources/app.rc PROPERTIES
        COMPILE_FLAGS "--include-dir \"${CMAKE_SOURCE_DIR}/assets\" --include-dir \"${CMAKE_SOURCE_DIR}/resources\""
        OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/resources/app.manifest")
elseif(APPLE)
    # Bundle the .icns and declare it as the app icon.
    set(MACOSX_BUNDLE_ICON_FILE icon.icns)
    set_source_files_properties("${CMAKE_SOURCE_DIR}/assets/icon.icns" PROPERTIES
        MACOSX_PACKAGE_LOCATION Resources)
    list(APPEND SOURCES "${CMAKE_SOURCE_DIR}/assets/icon.icns")
endif()

if(APPLE)
    add_executable(image_generator MACOSX_BUNDLE ${SOURCES})
    set_target_properties(image_generator PROPERTIES
        MACOSX_BUNDLE_BUNDLE_NAME      "ImageGenerator"
        MACOSX_BUNDLE_GUI_IDENTIFIER   "com.imageGenerator.app"
        MACOSX_BUNDLE_ICON_FILE        "icon.icns")
else()
    add_executable(image_generator ${SOURCES})
endif()

# The commit the build is made from, for `image_generator --version`: written
# again at every build, so a build after a commit says the new one.
add_custom_target(build_info
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/generated/BuildInfo.hpp
            -P ${CMAKE_SOURCE_DIR}/cmake/BuildInfo.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/generated/BuildInfo.hpp
    VERBATIM)
add_dependencies(image_generator build_info)
target_include_directories(image_generator PRIVATE ${CMAKE_BINARY_DIR}/generated)

if(USE_CUDA)
    target_compile_definitions(image_generator PRIVATE USE_CUDA)
    message(STATUS "CUDA GPU acceleration enabled")
endif()
if(USE_DML)
    target_compile_definitions(image_generator PRIVATE USE_DML)
    message(STATUS "DirectML GPU acceleration enabled")
endif()

if(USE_GENAI)
    if(NOT DEFINED ORT_GENAI_ROOT)
        if(WIN32)
            set(ORT_GENAI_ROOT "C:/ort-genai" CACHE PATH "ORT GenAI root directory")
        else()
            set(ORT_GENAI_ROOT "$ENV{HOME}/libs/ort-genai" CACHE PATH "ORT GenAI root directory")
        endif()
    endif()
    if(NOT EXISTS "${ORT_GENAI_ROOT}/include")
        message(FATAL_ERROR
            "ONNX Runtime GenAI not found in ${ORT_GENAI_ROOT} (no include/ folder there).\n"
            "Give its folder with -DORT_GENAI_ROOT=/path/to/ort-genai, or configure without -DUSE_GENAI=ON.")
    endif()
    # On Windows use the import library directly (same pattern as ONNXRUNTIME_LIB).
    if(WIN32)
        set(ORT_GENAI_LIB "${ORT_GENAI_ROOT}/lib/onnxruntime-genai.lib")
        if(NOT EXISTS "${ORT_GENAI_LIB}")
            message(FATAL_ERROR "ORT GenAI import library not found: ${ORT_GENAI_LIB}")
        endif()
    else()
        find_library(ORT_GENAI_LIB onnxruntime-genai PATHS ${ORT_GENAI_ROOT}/lib REQUIRED)
    endif()
    target_compile_definitions(image_generator PRIVATE USE_GENAI)
    target_include_directories(image_generator PRIVATE ${ORT_GENAI_ROOT}/include)
    target_link_libraries(image_generator ${ORT_GENAI_LIB})
    # Copy the genai DLL next to the binary on Windows.
    if(WIN32)
        file(GLOB _genai_dlls "${ORT_GENAI_ROOT}/lib/*.dll")
        foreach(_dll ${_genai_dlls})
            add_custom_command(TARGET image_generator POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:image_generator>")
        endforeach()
    endif()
    message(STATUS "ORT GenAI prompt enhancement enabled (${ORT_GENAI_ROOT})")
endif()

if(UNIX AND NOT APPLE)
    target_compile_options(image_generator PRIVATE -g -fno-omit-frame-pointer -fno-pie)
    target_link_options(image_generator PRIVATE -rdynamic -no-pie)
elseif(APPLE)
    target_compile_options(image_generator PRIVATE -g -fno-omit-frame-pointer)
else()
    # Statically link GCC/C++ runtimes so libgcc_s_seh-1.dll / libstdc++-6.dll
    # don't need to be shipped alongside the executable.
    target_link_options(image_generator PRIVATE -static-libgcc -static-libstdc++)

    # ONNX Runtime Windows headers use MSVC SAL annotations not available in MinGW
    target_compile_definitions(image_generator PRIVATE
        _Frees_ptr_opt_=
        _In_=
        _Out_=
        _Inout_=
        _In_opt_=
        _Out_opt_=
    )
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(image_generator PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Code that is not ours (xxhash): a SYSTEM include, so that the compiler and
# clang-tidy keep their warnings for our own files.
target_include_directories(image_generator SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party)

target_include_directories(image_generator PRIVATE
    ${ONNXRUNTIME_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(image_generator
    domain
    ${CMAKE_DL_LIBS}
    sfml-graphics
    sfml-window
    sfml-system
    nlohmann_json::nlohmann_json
    ${ONNXRUNTIME_LIB}
    ${OpenCV_LIBS}
)

if(WIN32)
    # shell32: SHCreateItemFromParsingName; SHBrowseForFolder / SHGetPathFromIDList (the fallback)
    # ole32:   CoInitialize / CoCreateInstance / CoUninitialize / CoTaskMemFree;
    #          OleInitialize / RegisterDragDrop / ReleaseStgMedium (files dropped on the window)
    # uuid:    CLSID_FileOpenDialog and the dialog's interface ids (IFileOpenDialog, the folder chooser)
    # comdlg32: GetOpenFileName (file picker for import modal)
    target_link_libraries(image_generator shell32 ole32 comdlg32 uuid)
endif()

# Copy default config.json next to the binary only when none exists there yet,
# so user-edited configs are never overwritten by a rebuild.
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND}
        -DSRC="${CMAKE_SOURCE_DIR}/config.json"
        -DDST="$<TARGET_FILE_DIR:image_generator>/config.json"
        -P "${CMAKE_SOURCE_DIR}/cmake/copy_default_config.cmake")

# Copy tokenizer files (models/vocab.json, models/merges.txt) next to the binary
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/models"
    "$<TARGET_FILE_DIR:image_generator>/models")

# Copy the upscalers (description files, and the .onnx files when they have been
# fetched: scripts/fetch_upscalers.sh) next to the binary
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/upscalers"
    "$<TARGET_FILE_DIR:image_generator>/upscalers")

# Copy the detectors (description files, and the .onnx files when they have been
# fetched: scripts/fetch_detectors.sh) next to the binary
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/detectors"
    "$<TARGET_FILE_DIR:image_generator>/detectors")

# Copy export scripts so the import pipeline can find them at runtime
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/scripts"
    "$<TARGET_FILE_DIR:image_generator>/scripts")

# Create the generated-images directory next to the binary and drop a placeholder
# so the empty directory survives zip packaging (zip tools drop empty dirs).
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:image_generator>/assets/generated"
    COMMAND ${CMAKE_COMMAND} -E touch
        "$<TARGET_FILE_DIR:image_generator>/assets/generated/.gitkeep")

# On Windows copy all required DLLs next to the binary
if(WIN32)
    # Ask the cross-compiler where each runtime DLL lives.
    # libgcc_s_seh-1.dll and libwinpthread-1.dll can be in different directories
    # (e.g. gcc/x86_64-w64-mingw32/<ver>/ vs x86_64-w64-mingw32/bin/).
    foreach(_rt_dll libgcc_s_seh-1.dll libstdc++-6.dll libwinpthread-1.dll)
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=${_rt_dll}
            OUTPUT_VARIABLE _RT_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(IS_ABSOLUTE "${_RT_PATH}")
            list(APPEND _MINGW_RUNTIME_DLLS "${_RT_PATH}")
        endif()
    endforeach()

    set(_WIN_DLL_DIRS
        "${ONNXRUNTIME_ROOT}/lib"
        "${SFML_DIR}/../../../bin"
        "${OpenCV_DIR}/../../../bin"  # OpenCV_DIR is lib/cmake/opencv4; go up 3 levels to install root
    )
    # Copy MinGW runtime DLLs individually (they may come from different dirs)
    foreach(_dll ${_MINGW_RUNTIME_DLLS})
        add_custom_command(TARGET image_generator POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:image_generator>")
    endforeach()
    foreach(_dir ${_WIN_DLL_DIRS})
        file(GLOB _dlls "${_dir}/*.dll")
        foreach(_dll ${_dlls})
            add_custom_command(TARGET image_generator POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:image_generator>")
        endforeach()
    endforeach()
endif()


# ── Domain tests (headless: no SFML window, no ONNX model) ────────────────────
# Run with:  ctest --test-dir build --output-on-failure
# They link the `domain` library (above): the code with no SFML / OpenCV /
# ONNX Runtime dependency, listed once for the app and for them.
option(BUILD_TESTS "Build the headless domain-logic tests" ON)
if(BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
    enable_testing()
    # One file per area (tests/domain/); main.cpp runs them all in one process.
    add_executable(domain_tests
        tests/domain/main.cpp
        tests/domain/prompt_tests.cpp
        tests/domain/sampling_tests.cpp
        tests/domain/inpaint_tests.cpp
        tests/domain/region_tests.cpp
        tests/domain/headless_tests.cpp
        tests/domain/job_tests.cpp
        tests/domain/lora_tests.cpp
        tests/domain/gallery_tests.cpp
        tests/domain/platform_tests.cpp
        tests/domain/import_tests.cpp
        tests/domain/text_llm_tests.cpp
        tests/domain/config_tests.cpp
        tests/domain/controlnet_tests.cpp
        tests/domain/detect_tests.cpp
        tests/domain/onnx_tests.cpp
        tests/domain/train_tests.cpp
    )
    target_include_directories(domain_tests PRIVATE src)
    target_compile_definitions(domain_tests PRIVATE
        UPSCALERS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/upscalers"
        DETECTORS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/detectors")
    target_link_libraries(domain_tests domain nlohmann_json::nlohmann_json)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(domain_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    # The tests under AddressSanitizer + UndefinedBehaviorSanitizer: the parsers
    # they cover (safetensors header, ONNX protobuf wire, PNG chunks) read files
    # from outside. Only this target: the app links ONNX Runtime and SFML, which
    # are not built for it. Use a build folder of its own:
    #   cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_SANITIZERS=ON
    #   cmake --build build-asan --target domain_tests && ctest --test-dir build-asan --output-on-failure
    option(ENABLE_SANITIZERS "Build domain_tests with the address and undefined-behaviour sanitizers" OFF)
    if(ENABLE_SANITIZERS)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            # The library too: it is the code under test. (The app of such a
            # build folder is not meant to be built.)
            foreach(_target domain domain_tests)
                target_compile_options(${_target} PRIVATE
                    -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
            endforeach()
            target_link_options(domain_tests PRIVATE -fsanitize=address,undefined)
        else()
            message(WARNING "ENABLE_SANITIZERS is only wired for GCC and Clang")
        endif()
    endif()
    add_test(NAME domain_tests
             COMMAND domain_tests "${CMAKE_SOURCE_DIR}/models")

    # The import scripts' own tests (tests/scripts, Python unittest). They need
    # a Python with onnx, numpy and onnxconverter-common (not torch): the one
    # given with -DIMPORT_TEST_PYTHON=, else the import environment the app
    # made next to this build, else python3. Without one that has onnx the
    # test is not registered, and the configure says so.
    set(IMPORT_TEST_PYTHON "" CACHE FILEPATH "Python with onnx, for the tests of tests/scripts")
    set(_import_test_python "")
    foreach(_candidate "${IMPORT_TEST_PYTHON}" "${CMAKE_BINARY_DIR}/python_env/bin/python" "python3")
        if(_candidate AND NOT _import_test_python)
            execute_process(COMMAND "${_candidate}" -c "import onnx, numpy, onnxconverter_common"
                            RESULT_VARIABLE _has_onnx OUTPUT_QUIET ERROR_QUIET)
            if(_has_onnx EQUAL 0)
                set(_import_test_python "${_candidate}")
            endif()
        endif()
    endforeach()
    if(_import_test_python)
        add_test(NAME import_script_tests
                 COMMAND "${_import_test_python}" -m unittest discover -b
                 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}/tests/scripts")
        message(STATUS "import_script_tests: run with ${_import_test_python}")
    else()
        message(STATUS "import_script_tests: not registered (no Python with onnx; give -DIMPORT_TEST_PYTHON=)")
    endif()
endif()
