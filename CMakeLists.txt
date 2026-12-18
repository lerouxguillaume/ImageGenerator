# 3.22: what Qt 6.12's QML modules ask for (the window, below).
cmake_minimum_required(VERSION 3.22)
project(ImageGenerator CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# One compiler version for every build: GCC 16 (Linux: cmake/toolchain-gcc16.cmake,
# which the presets name; Windows: the MinGW that scripts/build-windows.sh
# checks). Without this, `cmake -B build` alone takes the system's GCC 13 and
# says nothing. docs/build_system.md, "The compilers".
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
    message(FATAL_ERROR
        "The compiler is GCC ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER}); the project is built with GCC 16.\n"
        "Linux: cmake --preset cpu (or cuda, asan, tsan), or -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-gcc16.cmake.\n"
        "Windows: bash scripts/build-windows.sh.")
endif()

option(USE_CUDA  "Enable CUDA GPU acceleration via ONNX Runtime" OFF)
option(USE_DML   "Enable DirectML GPU acceleration via ONNX Runtime (Windows)" OFF)
option(USE_GENAI "Enable ONNX Runtime GenAI for offline LLM prompt enhancement" OFF)
# A warning in the domain library or in its tests stops the build (-Werror):
# they compile without one, and a warning left in is the next one nobody reads.
# ON for the native builds. OFF when cross-compiling: the Windows build has
# another compiler version, whose own warnings must not stop a deploy; they are
# read in its output. The sanitizer build turns it off for itself (see there).
if(CMAKE_CROSSCOMPILING)
    option(WARNINGS_AS_ERRORS "A warning in domain or domain_tests stops the build" OFF)
else()
    option(WARNINGS_AS_ERRORS "A warning in domain or domain_tests stops the build" ON)
endif()

find_package(nlohmann_json REQUIRED)
# The three modules the code includes, and no other: asked for whole, OpenCV
# links every module of the system's package, and its highgui loads Qt 5 into
# a program that has Qt 6 (the window).
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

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

# Sources are listed per target, one list each: domain, runtime, cli, window
# and the executable. A .cpp that is in no list, or in two, stops the configure with
# its name (the check after the lists); with CONFIGURE_DEPENDS the next build
# runs that check again after a file is added or removed.
#
# The layers, each linking only the ones below it:
#   domain   the headless rules: no window toolkit, OpenCV or ONNX Runtime (no include
#            path for them, so such an include does not compile); domain_tests
#   runtime  ONNX Runtime and OpenCV: the pipeline (src/sd/ort), the job service,
#            the detectors, the upscaler, the sheet, the LLM enhancer
#   cli      the commands of the command line (src/headless); no window toolkit
#   window   the Qt window (src/window): the only code with Qt's include paths,
#            so a Qt include anywhere else does not compile. Beside cli: neither
#            includes the other
#   image_generator  main.cpp: a command or the window, one executable. It
#            includes no Qt header, and a command makes no Qt object

# ── domain: the headless code, one static library for the app and the tests ───
# Everything that needs neither a window toolkit, OpenCV nor ONNX Runtime (rules, parsers,
# the import, the config).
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
    src/prompt/PromptForRun.cpp
    src/prompt/PromptCardCounts.cpp
    src/sd/core/OnnxTextLength.cpp
    src/sd/core/OnnxControlInputs.cpp
    src/prompt/PromptTokenCount.cpp
    src/llm/EnhancementApply.cpp
    src/llm/LlmAnswer.cpp
    src/llm/EnhancerSession.cpp
    src/import/ImportedModelRegistry.cpp
    src/import/ImportView.cpp
    src/import/ModelStore.cpp
    src/models/ModelSelection.cpp
    src/models/ModelsPage.cpp
    src/import/ImportPlan.cpp
    src/import/Sha256.cpp
    src/import/PythonEnvManager.cpp
    src/import/PythonEnvPlan.cpp
    src/import/PythonEnvSwitch.cpp
    src/platform/Subprocess.cpp
    src/engine/EngineMessages.cpp
    src/engine/EngineClient.cpp
    src/engine/EngineJob.cpp
    src/platform/ExecutablePath.cpp
    src/import/ModelImporter.cpp
    src/import/SafetensorsInspector.cpp
    src/lora/LoraCatalog.cpp
    src/lora/LoraPicks.cpp
    src/catalogs/CatalogWatcher.cpp
    src/config/AppConfig.cpp
    src/config/SettingsStore.cpp
    src/config/SettingsFolders.cpp
    src/sd/core/SdModelConfig.cpp
    src/sd/core/ExecutionPlan.cpp
    src/sd/core/OrtFailure.cpp
    src/controlnet/ControlNetInfo.cpp
    src/controlnet/ControlNetCatalog.cpp
    src/controlnet/ControlImageSpec.cpp
    src/controlnet/ControlCardState.cpp
    src/controlnet/ControlJson.cpp
    src/sd/core/OnnxParser.cpp
    src/sd/core/OnnxIndex.cpp
    src/sd/core/LoraParser.cpp
    src/sd/core/LoraMath.cpp
    src/sd/core/SdLoraMatch.cpp
    src/managers/Logger.cpp
    src/gallery/OutputGallery.cpp
    src/gallery/Favourites.cpp
    src/gallery/Trash.cpp
    src/gallery/ThumbCache.cpp
    src/gallery/ImageMetadata.cpp
    src/gallery/ParametersText.cpp
    src/gallery/ImageFile.cpp
    src/platform/AtomicFile.cpp
    src/platform/ExclusiveLock.cpp
    src/platform/CrashTrace.cpp
    src/log/LogRetention.cpp
    src/gallery/RecordSummary.cpp
    src/gallery/RecordHistory.cpp
    src/upscale/UpscalePlan.cpp
    src/upscale/UpscaleFactor.cpp
    src/edit/EditSession.cpp
    src/upscale/HiresUpscalerFit.cpp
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
    src/region/RegionBoxes.cpp
    src/region/RegionPlan.cpp
    src/gpu/GpuMemory.cpp
    src/gpu/GpuMemoryMonitor.cpp
    src/size/ImageSize.cpp
    src/size/RunPlan.cpp
    src/preview/LatentPreview.cpp
    src/job/GenerationJobBuilder.cpp
    src/job/ScreenRequest.cpp
    src/job/DetailJobBuilder.cpp
    src/job/VaryJobBuilder.cpp
    src/job/SharpenJobBuilder.cpp
    src/headless/GenerateFlags.cpp
    src/headless/ListOutput.cpp
    src/job/JobStatus.cpp
    src/job/JobRunner.cpp
    src/job/RunProgress.cpp
    src/job/WaitingLine.cpp
    src/job/Task.cpp
    src/command/CommandTable.cpp
    src/create/ImageStrip.cpp
    src/library/Compare.cpp
    src/library/Filter.cpp
    src/library/ImageList.cpp
    src/library/Selection.cpp
    src/library/View.cpp
    src/zoom/ImageZoom.cpp
    src/create/FromImage.cpp
    src/create/RunChoices.cpp
    src/create/Tools.cpp
    src/notice/NoticeList.cpp
    src/slider/SliderValue.cpp
    src/colour/ColourPick.cpp
    src/train/TrainDataset.cpp
    src/train/TrainScreen.cpp
    src/train/Captioning.cpp
    src/train/TrainStep.cpp
    src/train/PickStep.cpp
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
    target_compile_options(domain PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wold-style-cast -Wnon-virtual-dtor)
    if(WARNINGS_AS_ERRORS)
        target_compile_options(domain PRIVATE -Werror)
    endif()
endif()
if(UNIX)
    # As the app: symbols and frame pointers for the crash handler's backtrace.
    target_compile_options(domain PRIVATE -g -fno-omit-frame-pointer)
endif()
# ── runtime: ONNX Runtime and OpenCV ─────────────────────────────────────────
set(RUNTIME_SOURCES
    src/sd/ort/ControlImage.cpp
    src/sd/ort/DepthDetector.cpp
    src/sd/ort/Detailer.cpp
    src/sd/ort/LoraInjector.cpp
    src/sd/ort/ModelManager.cpp
    src/sd/ort/PoseDetector.cpp
    src/sd/ort/OrtFailureError.cpp
    src/sd/ort/SdControlNet.cpp
    src/sd/ort/SdDenoise.cpp
    src/sd/ort/SdHires.cpp
    src/sd/ort/SdLoader.cpp
    src/sd/ort/SdPipeline.cpp
    src/sd/ort/SdRunOutput.cpp
    src/sd/ort/SdRunSources.cpp
    src/sd/ort/SdTextEncoder.cpp
    src/sd/ort/SdUNet.cpp
    src/sd/ort/SdVae.cpp
    src/sd/ort/Sharpen.cpp
    src/sd/ort/SmallModel.cpp
    src/sd/ort/Upscaler.cpp
    src/sd/engine/EngineRun.cpp
    src/gallery/ThumbFile.cpp
    src/job/GenerationService.cpp
    src/llm/OrtLlmEnhancer.cpp
    src/recolour/RecolourFile.cpp
    src/sheet/ContactSheet.cpp
)

# ── cli: the commands of the command line ─────────────────────────────────────
set(CLI_SOURCES
    src/headless/CommandLineMain.cpp
    src/headless/HeadlessGenerate.cpp
    src/headless/HeadlessDetail.cpp
    src/headless/HeadlessDetect.cpp
    src/headless/HeadlessEnhance.cpp
    src/headless/HeadlessImageTools.cpp
    src/headless/HeadlessSystem.cpp
    src/headless/HeadlessTrain.cpp
    src/headless/HeadlessImport.cpp
    src/headless/HeadlessSharpen.cpp
    src/headless/HeadlessList.cpp
    src/headless/HeadlessDelete.cpp
)

# ── window: the Qt window ─────────────────────────────────────────────────────
set(WINDOW_SOURCES
    src/window/Activity.cpp
    src/window/AssistantHand.cpp
    src/window/CardQuestion.cpp
    src/window/ColourPick.cpp
    src/window/Commands.cpp
    src/window/CompareImages.cpp
    src/window/DiskWatch.cpp
    src/window/EngineWatch.cpp
    src/window/FormingImage.cpp
    src/window/GpuMeter.cpp
    src/window/Guide.cpp
    src/window/GuidePreview.cpp
    src/window/ImageActions.cpp
    src/window/ImageTools.cpp
    src/window/JobQueue.cpp
    src/window/FavouriteImages.cpp
    src/window/LibraryImages.cpp
    src/window/LibraryThumbs.cpp
    src/window/LibraryView.cpp
    src/window/TrashImages.cpp
    src/window/LoraChoice.cpp
    src/window/ModelChoice.cpp
    src/window/Notices.cpp
    src/window/OpenInCreate.cpp
    src/window/PaintLayer.cpp
    src/window/Palette.cpp
    src/window/PromptDraft.cpp
    src/window/RegionBoxes.cpp
    src/window/RunSettings.cpp
    src/window/Session.cpp
    src/window/ImportPage.cpp
    src/window/ModelsPage.cpp
    src/window/SettingsPage.cpp
    src/window/DatasetImages.cpp
    src/window/CaptionPage.cpp
    src/window/TrainPage.cpp
    src/window/PickPage.cpp
    src/window/Shell.cpp
    src/window/ShownImage.cpp
    src/window/SliderValue.cpp
    src/window/UpscaleChoice.cpp
    src/window/WindowMain.cpp
)
# Its pages, in src/window/qml/. Theme and Icons, the singletons of the tokens
# and of the icons, are not among them: they are written from
# src/window/tokens.json and icons.json (below).
set(WINDOW_QML
    Main.qml
    ActivityCard.qml
    ActivityPanel.qml
    AssistantPanel.qml
    AssistantPress.qml
    AssistantTag.qml
    AssistantTyping.qml
    Backdrop.qml
    Chip.qml
    ColourPicker.qml
    Components.qml
    CaptionsStep.qml
    CountButton.qml
    DatasetTile.qml
    Field.qml
    FocusRing.qml
    Icon.qml
    IconBar.qml
    IconButton.qml
    ImageArea.qml
    ImageStrip.qml
    ImageTool.qml
    ImageToolbar.qml
    ToolColumn.qml
    ToolRow.qml
    PaintOptions.qml
    ExtendOptions.qml
    GuideOptions.qml
    RegionLayer.qml
    RegionOptions.qml
    StripTile.qml
    MemoryMeter.qml
    Menu.qml
    HeartButton.qml
    HistoryStep.qml
    InfoText.qml
    LibraryCompare.qml
    LibraryLarge.qml
    LibraryPage.qml
    LibraryTile.qml
    LibraryTrash.qml
    LoraPicker.qml
    ModelButton.qml
    ModelCard.qml
    ModelsScreen.qml
    ImportView.qml
    NoticeCard.qml
    NoticeStack.qml
    SearchButton.qml
    SearchPanel.qml
    KeyMark.qml
    Panel.qml
    Popover.qml
    ProgressCard.qml
    PromptFields.qml
    PromptPanel.qml
    PushButton.qml
    QuestionCard.qml
    ScrollMark.qml
    SelectionBar.qml
    SegmentedControl.qml
    SettingsScreen.qml
    Slider.qml
    TextBox.qml
    TickBox.qml
    TickMark.qml
    Tooltip.qml
    TopBar.qml
    TrainScreen.qml
    TrainStep.qml
    TrainingRow.qml
    PickStep.qml
)

# The text's font, in src/window/fonts/: Inter 4.1, the four weights the tokens
# name (SIL Open Font License 1.1; its text, Inter-LICENSE.txt, goes with the
# app). Carried in the program, so that both systems draw the same letters.
set(WINDOW_FONTS
    Inter-Regular.ttf
    Inter-Medium.ttf
    Inter-SemiBold.ttf
    Inter-Bold.ttf
)

set(APP_SOURCES src/main.cpp)

# Every .cpp under src/ in exactly one list.
file(GLOB_RECURSE _found_sources CONFIGURE_DEPENDS RELATIVE "${CMAKE_SOURCE_DIR}" "src/*.cpp")
set(_listed_sources ${DOMAIN_SOURCES} ${RUNTIME_SOURCES} ${CLI_SOURCES} ${WINDOW_SOURCES} ${APP_SOURCES})
set(_source_errors "")
foreach(_source ${_found_sources})
    set(_count 0)
    foreach(_listed ${_listed_sources})
        if(_listed STREQUAL _source)
            math(EXPR _count "${_count} + 1")
        endif()
    endforeach()
    if(_count EQUAL 0)
        string(APPEND _source_errors "\n  ${_source}: in no list")
    elseif(_count GREATER 1)
        string(APPEND _source_errors "\n  ${_source}: in ${_count} lists")
    endif()
endforeach()
foreach(_listed ${_listed_sources})
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/${_listed}")
        string(APPEND _source_errors "\n  ${_listed}: listed, not there")
    endif()
endforeach()
if(_source_errors)
    message(FATAL_ERROR "Each .cpp under src/ belongs to one target's list "
                        "(DOMAIN_SOURCES, RUNTIME_SOURCES, CLI_SOURCES, WINDOW_SOURCES, APP_SOURCES):"
                        "${_source_errors}")
endif()

# The options of the code above domain, as they were for the app: warnings;
# symbols and frame pointers for the crash handler's backtrace (no PIE on
# Linux, so its addresses read as they are).
function(image_generator_options _target)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${_target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wold-style-cast -Wnon-virtual-dtor)
    endif()
    if(UNIX AND NOT APPLE)
        target_compile_options(${_target} PRIVATE -g -fno-omit-frame-pointer -fno-pie)
    elseif(APPLE)
        target_compile_options(${_target} PRIVATE -g -fno-omit-frame-pointer)
    endif()
endfunction()

add_library(runtime STATIC ${RUNTIME_SOURCES})
image_generator_options(runtime)
# PUBLIC: the headers of the runtime that the command line and
# main.cpp include bring ONNX Runtime's and OpenCV's.
# SYSTEM: a warning inside these headers is not ours to fix (-Wshadow finds
# three in ONNX Runtime 1.32.0's).
target_include_directories(runtime SYSTEM PUBLIC
    ${ONNXRUNTIME_ROOT}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(runtime PUBLIC
    domain
    ${ONNXRUNTIME_LIB}
    ${OpenCV_LIBS}
)
# PUBLIC: headers of the runtime (SdPipeline.hpp, SdTypes.hpp) read these
# defines, so every file that includes them must see the same ones.
if(USE_CUDA)
    target_compile_definitions(runtime PUBLIC USE_CUDA)
    message(STATUS "CUDA GPU acceleration enabled")
endif()
if(USE_DML)
    target_compile_definitions(runtime PUBLIC USE_DML)
    message(STATUS "DirectML GPU acceleration enabled")
endif()
if(NOT UNIX)
    # ONNX Runtime Windows headers use MSVC SAL annotations not available in MinGW
    target_compile_definitions(runtime PUBLIC
        _Frees_ptr_opt_=
        _In_=
        _Out_=
        _Inout_=
        _In_opt_=
        _Out_opt_=
    )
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
    target_compile_definitions(runtime PUBLIC USE_GENAI)
    # Only OrtLlmEnhancer.cpp includes ort_genai.h.
    target_include_directories(runtime PRIVATE ${ORT_GENAI_ROOT}/include)
    target_link_libraries(runtime PUBLIC ${ORT_GENAI_LIB})
    message(STATUS "ORT GenAI prompt enhancement enabled (${ORT_GENAI_ROOT})")
endif()

add_library(cli STATIC ${CLI_SOURCES})
image_generator_options(cli)
target_link_libraries(cli PUBLIC runtime)

# The commit the build is made from, for `image_generator --version` (CommandLineMain.cpp):
# written again at every build, so a build after a commit says the new one.
add_custom_target(build_info
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/generated/BuildInfo.hpp
            -P ${CMAKE_SOURCE_DIR}/cmake/BuildInfo.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/generated/BuildInfo.hpp
    VERBATIM)
add_dependencies(cli build_info)
target_include_directories(cli PRIVATE ${CMAKE_BINARY_DIR}/generated)

# ── window: Qt 6.12 and Qt Quick ─────────────────────────────────────────────
# The kit scripts/fetch_qt.sh fetches. Only its LGPL modules: the GPL-only
# ones are listed in docs/build_system.md and must never be linked.
# The Windows cross-build gives QT_KIT (the Windows kit) and takes Qt's own
# toolchain file, which finds the kit (scripts/build-windows.sh).
if(NOT DEFINED QT_KIT)
    if(DEFINED ENV{QT_ROOT})
        set(QT_KIT "$ENV{QT_ROOT}/6.12.1/gcc_64" CACHE PATH "The Qt kit the window is built with")
    else()
        set(QT_KIT "$ENV{HOME}/libs/qt/6.12.1/gcc_64" CACHE PATH "The Qt kit the window is built with")
    endif()
endif()
if(NOT EXISTS "${QT_KIT}/lib/cmake/Qt6/Qt6Config.cmake")
    message(FATAL_ERROR
        "Qt 6.12 not found in ${QT_KIT}.\n"
        "Fetch it with: bash scripts/fetch_qt.sh, or give its kit: -DQT_KIT=/path/to/6.12.1/gcc_64\n"
        "(docs/build_system.md)")
endif()
list(APPEND CMAKE_PREFIX_PATH "${QT_KIT}")
find_package(Qt6 6.12 REQUIRED COMPONENTS Core Gui Qml Quick)
# Qt's present behaviour for a QML module, said here and not through
# qt_standard_project_setup(), which turns Qt's code generators on for every
# target of the project: a module's files are under /qt/qml in the program's
# resources (QTP0001), and a page in a subfolder gets what it needs to find
# the others (QTP0004).
qt_policy(SET QTP0001 NEW)
qt_policy(SET QTP0004 NEW)

add_library(window STATIC ${WINDOW_SOURCES})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(window PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wold-style-cast -Wnon-virtual-dtor)
endif()
if(UNIX)
    # As the rest of the app, but position-independent: the Linux kit refuses
    # code that is not (it is built with "reduce relocations"), where the other
    # libraries are compiled with -fno-pie. The executable is still linked
    # without PIE.
    target_compile_options(window PRIVATE -g -fno-omit-frame-pointer)
    set_target_properties(window PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
# moc for this target only (a class with signals or properties that QML reads).
set_target_properties(window PROPERTIES AUTOMOC ON)
target_link_libraries(window PUBLIC runtime Qt6::Core Qt6::Gui Qt6::Qml Qt6::Quick)
# The classes QML reads (QML_ELEMENT) are registered by generated code, which
# includes their headers by name.
target_include_directories(window PRIVATE src/window)

# The pages, compiled into the program as the QML module "ImageGenerator". In
# the module each has its file name alone, whatever its folder here.
set(_window_qml "")
foreach(_qml ${WINDOW_QML})
    set_source_files_properties(src/window/qml/${_qml} PROPERTIES QT_RESOURCE_ALIAS ${_qml})
    list(APPEND _window_qml src/window/qml/${_qml})
endforeach()
# The tokens and the icons: Theme.qml and Icons.qml are written here, at the
# configure, each from the one file that holds its values, and a change of
# that file makes the next build configure again. In window_qml/, which no
# deploy copies.
include(cmake/GenerateTheme.cmake)
set(_window_generated ${CMAKE_BINARY_DIR}/window_qml/tokens)
generate_theme(${CMAKE_SOURCE_DIR}/src/window/tokens.json ${_window_generated}/Theme.qml)
generate_icons(${CMAKE_SOURCE_DIR}/src/window/icons.json ${_window_generated}/Icons.qml)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    src/window/tokens.json src/window/icons.json)
foreach(_qml Theme.qml Icons.qml)
    set_source_files_properties(${_window_generated}/${_qml} PROPERTIES
        QT_RESOURCE_ALIAS ${_qml}
        QT_QML_SINGLETON_TYPE TRUE)
    list(APPEND _window_qml ${_window_generated}/${_qml})
endforeach()
qt_add_qml_module(window
    URI ImageGenerator
    # Where the module's own files are written in the build folder (its qmldir,
    # for Qt's tools); the program reads the copy it carries. Not under qml/:
    # in the Windows build folder that is where Qt's modules are put to run from.
    OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/window_qml/ImageGenerator
    QML_FILES ${_window_qml})
# The fonts, in the program's resources under /fonts: the window loads every
# file it finds there (WindowMain.cpp), so a weight is added here alone.
set(_window_fonts "")
foreach(_font ${WINDOW_FONTS})
    list(APPEND _window_fonts src/window/fonts/${_font})
endforeach()
qt_add_resources(window "window_fonts"
    PREFIX "/fonts"
    BASE src/window/fonts
    FILES ${_window_fonts})

# ── image_generator: the executable ──────────────────────────────────────────
# Embed the application icon.
# Generate all icon assets first with:  python scripts/generate_icon.py
if(WIN32)
    # Embeds icon into the .exe via windres.
    list(APPEND APP_SOURCES resources/app.rc)
    set_source_files_properties(resources/app.rc PROPERTIES
        COMPILE_FLAGS "--include-dir \"${CMAKE_SOURCE_DIR}/assets\" --include-dir \"${CMAKE_SOURCE_DIR}/resources\""
        OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/resources/app.manifest")
elseif(APPLE)
    # Bundle the .icns and declare it as the app icon.
    set(MACOSX_BUNDLE_ICON_FILE icon.icns)
    set_source_files_properties("${CMAKE_SOURCE_DIR}/assets/icon.icns" PROPERTIES
        MACOSX_PACKAGE_LOCATION Resources)
    list(APPEND APP_SOURCES "${CMAKE_SOURCE_DIR}/assets/icon.icns")
endif()

if(APPLE)
    add_executable(image_generator MACOSX_BUNDLE ${APP_SOURCES})
    set_target_properties(image_generator PROPERTIES
        MACOSX_BUNDLE_BUNDLE_NAME      "ImageGenerator"
        MACOSX_BUNDLE_GUI_IDENTIFIER   "com.imageGenerator.app"
        MACOSX_BUNDLE_ICON_FILE        "icon.icns")
else()
    add_executable(image_generator ${APP_SOURCES})
endif()
image_generator_options(image_generator)
# windowplugin: the QML module of a static library is found at run time only
# when its plugin is linked into the program by name.
target_link_libraries(image_generator window windowplugin cli)

if(UNIX AND NOT APPLE)
    target_link_options(image_generator PRIVATE -rdynamic -no-pie)
endif()
# On Windows the C++ runtime is a DLL (copied beside the exe below), not linked
# into it as it was before Qt: Qt's libraries load libstdc++-6.dll, and one
# program must not run two C++ runtimes.

# Copy the genai DLL next to the binary on Windows.
if(USE_GENAI AND WIN32)
    file(GLOB _genai_dlls "${ORT_GENAI_ROOT}/lib/*.dll")
    foreach(_dll ${_genai_dlls})
        add_custom_command(TARGET image_generator POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:image_generator>")
    endforeach()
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

# The licence of what the program carries and must be given with it (the
# font's), in licenses/ next to the binary: a deploy copies the folder.
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:image_generator>/licenses"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_SOURCE_DIR}/src/window/fonts/Inter-LICENSE.txt"
    "$<TARGET_FILE_DIR:image_generator>/licenses/Inter-LICENSE.txt")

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

# The engine (the Python package that makes the images, and converts a
# checkpoint at import) beside the binary, which starts it from there
add_custom_command(TARGET image_generator POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_SOURCE_DIR}/engine"
    "$<TARGET_FILE_DIR:image_generator>/engine")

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


# ── Domain tests (headless: no window, no ONNX model) ────────────────────
# Run with:  ctest --test-dir build --output-on-failure
# They link the `domain` library (above): the code with no window toolkit / OpenCV /
# ONNX Runtime dependency, listed once for the app and for them.
option(BUILD_TESTS "Build the headless domain-logic tests" ON)
if(BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
    enable_testing()
    # One file per area (tests/domain/<area>_tests.cpp), and one ctest entry per
    # area (below): a failure names its area, and the areas can run side by
    # side (ctest -j). A new area: its name here and its file.
    set(DOMAIN_TEST_AREAS
        prompt sampling inpaint region headless job lora gallery platform import
        models text_llm config controlnet detect onnx train engine)
    set(_domain_test_sources tests/domain/main.cpp)
    foreach(_area ${DOMAIN_TEST_AREAS})
        list(APPEND _domain_test_sources tests/domain/${_area}_tests.cpp)
    endforeach()
    add_executable(domain_tests ${_domain_test_sources})
    target_include_directories(domain_tests PRIVATE src)
    # The engine area starts a fake engine (tests/engine/fake_engine.py), which
    # any python3 runs. Without one those tests say so and check nothing.
    find_program(ENGINE_FAKE_PYTHON NAMES python3 python)
    if(NOT ENGINE_FAKE_PYTHON)
        set(ENGINE_FAKE_PYTHON "")
        message(STATUS "domain.engine: no python3 found; its tests with a process will not run")
    endif()
    target_compile_definitions(domain_tests PRIVATE
        UPSCALERS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/upscalers"
        DETECTORS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/detectors"
        ENGINE_TEST_PYTHON="${ENGINE_FAKE_PYTHON}"
        ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    target_link_libraries(domain_tests domain nlohmann_json::nlohmann_json)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(domain_tests PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wold-style-cast -Wnon-virtual-dtor)
        if(WARNINGS_AS_ERRORS)
            target_compile_options(domain_tests PRIVATE -Werror)
        endif()
    endif()
    # The tests under AddressSanitizer + UndefinedBehaviorSanitizer: the parsers
    # they cover (safetensors header, ONNX protobuf wire, PNG chunks) read files
    # from outside. Only this target: the app links ONNX Runtime, which
    # is not built for it. Use a build folder of its own:
    #   cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_SANITIZERS=ON
    #   cmake --build build-asan --target domain_tests && ctest --test-dir build-asan --output-on-failure
    option(ENABLE_SANITIZERS "Build domain_tests with the address and undefined-behaviour sanitizers" OFF)
    if(ENABLE_SANITIZERS)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            # The library too: it is the code under test. (The app of such a
            # build folder is not meant to be built.)
            foreach(_target domain domain_tests)
                # -Wno-error: with the sanitizers the compiler prints
                # -Wmaybe-uninitialized for the standard library's <regex>.
                target_compile_options(${_target} PRIVATE
                    -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
                    -Wno-error)
            endforeach()
            target_link_options(domain_tests PRIVATE -fsanitize=address,undefined)
        else()
            message(WARNING "ENABLE_SANITIZERS is only wired for GCC and Clang")
        endif()
    endif()
    # The tests under ThreadSanitizer: the job runner, the long tasks, the work
    # queue and the reader of a child process have threads. A build folder of
    # its own, as above (the two sanitizers cannot be in one build):
    #   cmake --preset tsan && cmake --build --preset tsan && ctest --preset tsan
    # Only domain_tests: ONNX Runtime is not built for it, and a report from
    # inside it would say nothing of the app's code.
    option(ENABLE_THREAD_SANITIZER "Build domain_tests with the thread sanitizer" OFF)
    if(ENABLE_THREAD_SANITIZER)
        if(ENABLE_SANITIZERS)
            message(FATAL_ERROR "ENABLE_THREAD_SANITIZER and ENABLE_SANITIZERS need a build folder each")
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            foreach(_target domain domain_tests)
                target_compile_options(${_target} PRIVATE
                    -fsanitize=thread -fno-omit-frame-pointer -Wno-error)
            endforeach()
            target_link_options(domain_tests PRIVATE -fsanitize=thread)
            # GCC 13's thread sanitizer stops at start ("unexpected memory
            # mapping") under the address randomisation of recent kernels:
            # the tests are started without it.
            find_program(SETARCH_PROGRAM setarch)
            if(SETARCH_PROGRAM)
                set(_domain_test_launcher "${SETARCH_PROGRAM}" -R)
            endif()
        else()
            message(WARNING "ENABLE_THREAD_SANITIZER is only wired for GCC and Clang")
        endif()
    endif()
    # `domain_tests <models dir> <area>` runs one area; without the area, all
    # of them in one process (the count of every check).
    foreach(_area ${DOMAIN_TEST_AREAS})
        add_test(NAME domain.${_area}
                 COMMAND ${_domain_test_launcher} $<TARGET_FILE:domain_tests> "${CMAKE_SOURCE_DIR}/models" ${_area})
    endforeach()

    # ── Runtime tests (the real loader, cache and pipeline, on toy models) ────
    # They link `runtime`: ONNX Runtime's CPU provider runs the toy models of
    # tests/runtime/models (a few kB, checked in; make_toy_models.py makes
    # them), so no card and no real model is needed. Only in a build without a
    # GPU provider: with one, the loader would put the toy sessions on the card.
    # One file per area (tests/runtime/<area>_tests.cpp) and one ctest entry
    # each, as for the domain tests.
    if(NOT USE_CUDA AND NOT USE_DML)
        set(RUNTIME_TEST_AREAS cache run edit lora job engine)
        set(_runtime_test_sources tests/runtime/main.cpp)
        foreach(_area ${RUNTIME_TEST_AREAS})
            list(APPEND _runtime_test_sources tests/runtime/${_area}_tests.cpp)
        endforeach()
        add_executable(runtime_tests ${_runtime_test_sources})
        target_include_directories(runtime_tests PRIVATE src tests/domain)
        target_link_libraries(runtime_tests runtime nlohmann_json::nlohmann_json)
        # As the app, which the runtime library is compiled for (no PIE on Linux).
        image_generator_options(runtime_tests)
        # The engine area runs the pipeline against the fake engine, as domain.engine does.
        target_compile_definitions(runtime_tests PRIVATE
            ENGINE_TEST_PYTHON="${ENGINE_FAKE_PYTHON}"
            ENGINE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
        if(UNIX AND NOT APPLE)
            target_link_options(runtime_tests PRIVATE -no-pie)
        endif()
        # The tokenizer's files are read from beside the binary, as the app's.
        add_custom_command(TARGET runtime_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/models"
            "$<TARGET_FILE_DIR:runtime_tests>/models")
        foreach(_area ${RUNTIME_TEST_AREAS})
            add_test(NAME runtime.${_area}
                     COMMAND runtime_tests "${CMAKE_SOURCE_DIR}/tests/runtime/models" ${_area})
        endforeach()
    endif()

    # No colour and no size written in a page of the window: each is a token.
    if(UNIX)
        add_test(NAME qml_tokens
                 COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/check_qml_tokens.sh"
                         "${CMAKE_SOURCE_DIR}/src/window/qml")
        # A command a page names is one of the table (src/command/CommandTable.hpp).
        add_test(NAME qml_commands
                 COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/check_qml_commands.sh"
                         "${CMAKE_SOURCE_DIR}/src/window/qml"
                         "${CMAKE_SOURCE_DIR}/src/command/CommandTable.hpp")
    endif()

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

    # The engine's own tests and checks (tests/engine with pytest on toy
    # models, on the processor; ruff and pyright over engine/). They need the
    # app's Python packages (torch, diffusers, transformers) and those of
    # engine/requirements_dev.txt: the Python given with -DENGINE_TEST_PYTHON=,
    # else the environment the app made next to this build, else the one next
    # to the CUDA build. Each of the three is registered when that Python has
    # what it needs, and the configure says which are not.
    set(ENGINE_TEST_PYTHON "" CACHE FILEPATH "Python with the app's packages and engine/requirements_dev.txt")
    set(_engine_python "")
    foreach(_candidate "${ENGINE_TEST_PYTHON}" "${CMAKE_BINARY_DIR}/python_env/bin/python"
                       "${CMAKE_SOURCE_DIR}/build-cuda/python_env/bin/python")
        if(_candidate AND NOT _engine_python AND EXISTS "${_candidate}")
            execute_process(COMMAND "${_candidate}" -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('torch', 'diffusers', 'transformers')) else 1)"
                            RESULT_VARIABLE _has_torch OUTPUT_QUIET ERROR_QUIET)
            if(_has_torch EQUAL 0)
                set(_engine_python "${_candidate}")
            endif()
        endif()
    endforeach()
    if(_engine_python)
        foreach(_check IN ITEMS "tests|pytest|-m|pytest|tests/engine"
                                "ruff|ruff|-m|ruff|check|--output-format|concise|engine|tests/engine"
                                "pyright|pyright|-m|pyright|--pythonpath|${_engine_python}")
            string(REPLACE "|" ";" _parts "${_check}")
            list(POP_FRONT _parts _name _module)
            execute_process(COMMAND "${_engine_python}" -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('${_module}') else 1)"
                            RESULT_VARIABLE _has_module OUTPUT_QUIET ERROR_QUIET)
            if(_has_module EQUAL 0)
                add_test(NAME engine_${_name}
                         COMMAND "${_engine_python}" ${_parts}
                         WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
                message(STATUS "engine_${_name}: run with ${_engine_python}")
            else()
                message(STATUS "engine_${_name}: not registered (${_engine_python} has no ${_module}; engine/requirements_dev.txt)")
            endif()
        endforeach()
    else()
        message(STATUS "engine_tests, engine_ruff, engine_pyright: not registered (no Python with torch and diffusers; give -DENGINE_TEST_PYTHON=)")
    endif()
endif()
