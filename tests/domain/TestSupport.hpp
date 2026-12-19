#pragma once
// What every file of the domain tests shares: the CHECK macro and its counters,
// two small helpers, and the list of the tests (each is defined in the
// *_tests.cpp file of its area and called by main.cpp).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// One count for the whole run (inline: the same variables in every file).
inline int g_failed = 0;
inline int g_checks = 0;
// `--debug-write-parity` (main.cpp): the file of fixed cases the engine's
// Python port is held to is written from the C++ and not checked against it.
inline bool g_writeParity = false;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failed;                                                          \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; \
        }                                                                        \
    } while (0)

template <typename F>
inline bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

// A broken invariant of the caller, told apart from a failure of the user's.
template <typename F>
inline bool throwsLogicError(F&& f) {
    try { f(); } catch (const std::logic_error&) { return true; } catch (const std::exception&) { return false; }
    return false;
}

inline std::vector<int64_t> head(const std::vector<int64_t>& v, size_t n) {
    return {v.begin(), v.begin() + static_cast<std::ptrdiff_t>(std::min(n, v.size()))};
}

// A safetensors file written by hand: the 8-byte header length (or
// `forcedLen` in its place, for a file that lies about it), the JSON header,
// the data. Used by the loader's tests and by the import's.
inline void writeSafetensors(const fs::path& p, const std::string& header, const std::string& data,
                             uint64_t forcedLen = UINT64_MAX) {
    std::ofstream f(p, std::ios::binary);
    const uint64_t len = forcedLen == UINT64_MAX ? header.size() : forcedLen;
    f.write(reinterpret_cast<const char*>(&len), 8);
    f << header << data;
}

// A file's whole content.
inline std::string slurp(const fs::path& p) {
    std::ifstream f(p);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// ── The tests (main.cpp says in which order they run) ────────────────────────
// A PNG with the smallest valid layout (gallery_tests.cpp), for a record to be embedded in.
std::vector<unsigned char> tinyPng();

void testTokenizer(const fs::path& modelsDir);
void testPrompt();
void testPromptBlocks(const fs::path& modelsDir);
void testPromptForm();
void testPromptChunks(const fs::path& modelsDir);
void testInpaintMask();
void testMaskFill();
void testOutpaintPlan();
void testRegionPlan();
void testRegionBoxes();
void testSheetLayout();
void testRecordHistory();
void testRecordedSettings();
void testRecolour();
void testImageSize();
void testRunPlan();
void testLatentPreview();
void testSamplers();
void testRunStepCount();
void testHeadlessArgs();
void testListOutput();
void testSameJobBothWays(const fs::path& tmp);
void testRecordNamesAndThenUpscale(const fs::path& tmp);
void testModelSelection(const fs::path& tmp);
void testModelsPage(const fs::path& tmp);
void testJobBuilder();
void testDetailRequest();
void testJobStatus();
void testFailure();
void testRunJob();
void testJobRunner();
void testTask();
void testNotices();
void testColourPick();
void testSliderValue();
void testCommands();
void testRunChoices();
void testOpenedImage();
void testRunProgress();
void testImageStrip();
void testWaitingLine();
void testVaryRequest();
void testSharpenRequest();
void testOutputDirProblem(const fs::path& tmp);
void testTextReuse();
void testMaskCanvas();
void testEditSession(const fs::path& tmp);
void testToolbox(const fs::path& tmp);
void testNoise();
void testScheduler();
void testSamplingParity();
void testSafetensors(const fs::path& tmp);
void testLoraCatalog(const fs::path& tmp);
void testLoraPicks();
void testSafetensorsInspect(const fs::path& tmp);
void testGallery(const fs::path& tmp);
void testTrash(const fs::path& tmp);
void testThumbCache(const fs::path& tmp);
void testFavourites(const fs::path& tmp);
void testLibraryList(const fs::path& tmp);
void testLibraryFilter();
void testLibrarySelection();
void testLibraryCompare();
void testImageZoom();
void testTrashRestore(const fs::path& tmp);
void testTrainDataset(const fs::path& tmp);
void testTrainScreen(const fs::path& tmp);
void testTrainCaptioning();
void testTrainStep();
void testPickStep();
void testTrainIncoming(const fs::path& tmp);
void testTrainImageFacts(const fs::path& tmp);
void testTrainChecks();
void testTrainCheckpointFile(const fs::path& tmp);
void testTrainRun();
void testEpochSheet(const fs::path& tmp);
void testTrainHistory(const fs::path& tmp);
void testLoraTrainer(const fs::path& tmp);
void testSystemMemory();
void testImageFile(const fs::path& tmp);
void testRegistryOrder(const fs::path& tmp);
void testEnhancementApply();
void testEnhanceRequest();
void testLlmAnswer();
void testEnhancerSession();
void testImageMetadata(const fs::path& tmp);
void testParametersText(const fs::path& tmp);
void testLoggerCrashLine(const fs::path& tmp);
void testExclusiveLock(const fs::path& tmp);
void testLogRetention(const fs::path& tmp);
void testCrashLine();
void testScriptProtocol();
void testDialogStartFolder(const fs::path& tmp);
void testImportPlan(const fs::path& tmp);
void testSourceHash(const fs::path& tmp);
void testWindowsQuoting();
void testSubprocessCancel();
void testPythonEnvPlan();
void testPythonEnvReady(const fs::path& tmp);
void testPythonEnvSetup(const fs::path& tmp);
void testPythonEnvSwitch(const fs::path& tmp);
void testPythonEnvRow();
void testRunToCompletion(const fs::path& tmp);
void testImporterCancel(const fs::path& tmp);
void testImporterEndState(const fs::path& tmp);
void testRegistry(const fs::path& tmp);
void testImportView();
void testModelStoreRepair(const fs::path& tmp);
void testAppConfig(const fs::path& tmp);
void testSettingsStore(const fs::path& tmp);
void testCatalogWatcher(const fs::path& tmp);
void testGpuMemory();
void testUpscalePlan(const fs::path& tmp);
void testControlImageSpec(const fs::path& tmp);
void testDetailPlan();
void testDetection(const fs::path& tmp);
void testControlNetInfo(const fs::path& tmp);
void testControlNetCatalog(const fs::path& tmp);
void testControlCardState(const fs::path& tmp);
void testModelConfig(const fs::path& tmp);
void testOnnxTextLength();
void testOnnxControlInputs();
void testExecutionPlan();
void testOrtFailure();
void testOnnxParser(const fs::path& tmp);
void testLoraMath();
void testLoraMatching();
void testLoraParity();
void testEngineMessages(const fs::path& tmp);
void testEngineJob(const fs::path& tmp);
void testSubprocessTalking();
void testEngineClient(const fs::path& tmp);
