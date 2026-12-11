// Headless regression tests for domain logic — no SFML window, no ONNX model.
// Run with:  ctest --test-dir build   (or ./build/domain_tests <models dir>)
// The tests are in the *_tests.cpp files of this folder, one per area; they run
// here, in one process and in this order (some share the temporary folder).
#include "TestSupport.hpp"

#include <ctime>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    const fs::path modelsDir = argc > 1 ? fs::path(argv[1]) : fs::path("models");
    const fs::path tmp = fs::temp_directory_path() / ("imggen_domain_tests_" + std::to_string(::time(nullptr)));
    fs::create_directories(tmp);

    try {
        testTokenizer(modelsDir);
        testPrompt();
        testPromptBlocks(modelsDir);
        testPromptForm();
        testPromptChunks(modelsDir);
        testNoise();
        testScheduler();
        testSafetensors(tmp);
        testImportPlan(tmp);
        testSourceHash(tmp);
        testImporterEndState(tmp);
        testWindowsQuoting();
        testPythonEnvPlan();
        testPythonEnvRow();
#ifndef _WIN32
        testPythonEnvReady(tmp);
        testPythonEnvSetup(tmp);
        testSubprocessCancel();
        testRunToCompletion(tmp);
        testImporterCancel(tmp);
        testPythonEnvSwitch(tmp);
#endif
        testRegistry(tmp);
        testModelStoreRepair(tmp);
        testRegistryOrder(tmp);
        testSafetensorsInspect(tmp);
        testLoraCatalog(tmp);
        testLoraPicks();
        testGallery(tmp);
        testTrash(tmp);
        testThumbCache(tmp);
        testTrainDataset(tmp);
        testTrainScreen(tmp);
        testTrainIncoming(tmp);
        testTrainImageFacts(tmp);
        testTrainChecks();
        testTrainCheckpointFile(tmp);
        testTrainRun();
        testEpochSheet(tmp);
        testTrainHistory(tmp);
        testLoraTrainer(tmp);
        testSystemMemory();
        testImageFile(tmp);
        testImageMetadata(tmp);
        testParametersText(tmp);
        testThumbnailQueue();
        testDialogTask();
        testZenityCommand();
        testScriptProtocol();
        testDialogStartFolder(tmp);
        testEnhancementApply();
        testLlmAnswer();
        testEnhancerSession();
        testTextEditBuffer();
        testAppConfig(tmp);
        testSettingsStore(tmp);
        testCatalogWatcher(tmp);
        testUpscalePlan(tmp);
        testGpuMemory();
        testPresets(tmp);
        testPresetApply(tmp);
        testControlImageSpec(tmp);
        testDetection(tmp);
        testDetailPlan();
        testOnnxTextLength();
        testOnnxControlInputs();
        testExecutionPlan();
        testOrtFailure();
        testModelConfig(tmp);
        testControlNetInfo(tmp);
        testControlNetCatalog(tmp);
        testControlCardState(tmp);
        testOnnxParser(tmp);
        testLoraMath();
        testLoraMatching();
        testInpaintMask();
        testMaskFill();
        testOutpaintPlan();
        testRegionPlan(tmp);
        testSheetLayout();
        testRecordHistory();
        testRecordedSettings();
        testRecolour();
        testMaskCanvas();
        testEditSession(tmp);
        testRunStepCount();
        testImageSize();
        testRunPlan();
        testLatentPreview();
        testSamplers();
        testTextReuse();
        testWeightLabel();
        testHeadlessArgs();
        testListOutput(tmp);
        testSameJobBothWays(tmp);
        testGeneratePreset(tmp);
        testRecordNamesAndThenUpscale(tmp);
        testModelSelection(tmp);
        testJobBuilder();
        testDetailRequest();
        testJobStatus();
        testRunJob();
        testJobRunner();
        testTask();
        testOutputDirProblem(tmp);
        testLoggerCrashLine(tmp);
    } catch (const std::exception& e) {
        ++g_failed;
        std::cerr << "FAIL uncaught exception: " << e.what() << "\n";
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);

    std::cout << (g_failed ? "FAILED" : "OK") << ": " << (g_checks - g_failed) << "/" << g_checks
              << " checks passed\n";
    return g_failed ? 1 : 0;
}
