// Headless regression tests for domain logic — no window, no ONNX model.
//
//   ctest --test-dir build                     every area, one ctest entry each
//   ./build/domain_tests <models dir>          every test, in one process
//   ./build/domain_tests <models dir> AREA     the tests of one area (the name of
//                                              its *_tests.cpp file: import, train...)
//
// The tests are in the *_tests.cpp files of this folder, one per area. Each
// test is given a temporary folder of its own, so none reads what another
// wrote, and an area runs alone as it runs among the others.
#include "TestSupport.hpp"

#include <exception>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

// What a test is given.
struct Given {
    fs::path tmp;      // its own folder, empty, removed at the end
    fs::path models;   // the folder of vocab.json and merges.txt
};

struct Test {
    std::string_view                  area;
    std::string_view                  name;
    std::function<void(const Given&)> run;
};

// In the order they run. A new test: one line here, in its area.
const std::vector<Test>& tests() {
    static const std::vector<Test> all = {
        // prompt_tests.cpp
        {"prompt", "testTokenizer", [](const Given& in) { (void)in; testTokenizer(in.models); }},
        {"prompt", "testPrompt", [](const Given& in) { (void)in; testPrompt(); }},
        {"prompt", "testPromptBlocks", [](const Given& in) { (void)in; testPromptBlocks(in.models); }},
        {"prompt", "testPromptForm", [](const Given& in) { (void)in; testPromptForm(); }},
        {"prompt", "testPromptChunks", [](const Given& in) { (void)in; testPromptChunks(in.models); }},
        {"prompt", "testTextReuse", [](const Given& in) { (void)in; testTextReuse(); }},
        // sampling_tests.cpp
        {"sampling", "testNoise", [](const Given& in) { (void)in; testNoise(); }},
        {"sampling", "testScheduler", [](const Given& in) { (void)in; testScheduler(); }},
        {"sampling", "testRunStepCount", [](const Given& in) { (void)in; testRunStepCount(); }},
        {"sampling", "testImageSize", [](const Given& in) { (void)in; testImageSize(); }},
        {"sampling", "testRunPlan", [](const Given& in) { (void)in; testRunPlan(); }},
        {"sampling", "testLatentPreview", [](const Given& in) { (void)in; testLatentPreview(); }},
        {"sampling", "testSamplers", [](const Given& in) { (void)in; testSamplers(); }},
        // lora_tests.cpp
        {"lora", "testSafetensors", [](const Given& in) { (void)in; testSafetensors(in.tmp); }},
        {"lora", "testSafetensorsInspect", [](const Given& in) { (void)in; testSafetensorsInspect(in.tmp); }},
        {"lora", "testLoraCatalog", [](const Given& in) { (void)in; testLoraCatalog(in.tmp); }},
        {"lora", "testLoraPicks", [](const Given& in) { (void)in; testLoraPicks(); }},
        {"lora", "testLoraMath", [](const Given& in) { (void)in; testLoraMath(); }},
        {"lora", "testLoraMatching", [](const Given& in) { (void)in; testLoraMatching(); }},
        {"lora", "testLoraParity", [](const Given&) { testLoraParity(); }},
        // import_tests.cpp
        {"import", "testImportPlan", [](const Given& in) { (void)in; testImportPlan(in.tmp); }},
        {"import", "testSourceHash", [](const Given& in) { (void)in; testSourceHash(in.tmp); }},
        {"import", "testImporterEndState", [](const Given& in) { (void)in; testImporterEndState(in.tmp); }},
        {"import", "testWindowsQuoting", [](const Given& in) { (void)in; testWindowsQuoting(); }},
        {"import", "testPythonEnvPlan", [](const Given& in) { (void)in; testPythonEnvPlan(); }},
        {"import", "testPythonEnvRow", [](const Given& in) { (void)in; testPythonEnvRow(); }},
#ifndef _WIN32
        {"import", "testPythonEnvReady", [](const Given& in) { (void)in; testPythonEnvReady(in.tmp); }},
        {"import", "testPythonEnvSetup", [](const Given& in) { (void)in; testPythonEnvSetup(in.tmp); }},
        {"import", "testSubprocessCancel", [](const Given& in) { (void)in; testSubprocessCancel(); }},
        {"import", "testRunToCompletion", [](const Given& in) { (void)in; testRunToCompletion(in.tmp); }},
        {"import", "testImporterCancel", [](const Given& in) { (void)in; testImporterCancel(in.tmp); }},
        {"import", "testPythonEnvSwitch", [](const Given& in) { (void)in; testPythonEnvSwitch(in.tmp); }},
#endif
        {"import", "testRegistry", [](const Given& in) { (void)in; testRegistry(in.tmp); }},
        {"import", "testImportView", [](const Given&) { testImportView(); }},
        {"import", "testModelStoreRepair", [](const Given& in) { (void)in; testModelStoreRepair(in.tmp); }},
        {"import", "testRegistryOrder", [](const Given& in) { (void)in; testRegistryOrder(in.tmp); }},
        // gallery_tests.cpp
        {"gallery", "testGallery", [](const Given& in) { (void)in; testGallery(in.tmp); }},
        {"gallery", "testTrash", [](const Given& in) { (void)in; testTrash(in.tmp); }},
        {"gallery", "testThumbCache", [](const Given& in) { (void)in; testThumbCache(in.tmp); }},
        {"gallery", "testFavourites", [](const Given& in) { testFavourites(in.tmp); }},
        {"gallery", "testLibraryList", [](const Given& in) { (void)in; testLibraryList(in.tmp); }},
        {"gallery", "testLibraryFilter", [](const Given&) { testLibraryFilter(); }},
        {"gallery", "testLibrarySelection", [](const Given&) { testLibrarySelection(); }},
        {"gallery", "testLibraryCompare", [](const Given&) { testLibraryCompare(); }},
        {"gallery", "testImageZoom", [](const Given&) { testImageZoom(); }},
        {"gallery", "testTrashRestore", [](const Given& in) { testTrashRestore(in.tmp); }},
        {"gallery", "testImageFile", [](const Given& in) { (void)in; testImageFile(in.tmp); }},
        {"gallery", "testImageMetadata", [](const Given& in) { (void)in; testImageMetadata(in.tmp); }},
        {"gallery", "testParametersText", [](const Given& in) { (void)in; testParametersText(in.tmp); }},
        {"gallery", "testRecordHistory", [](const Given& in) { (void)in; testRecordHistory(); }},
        {"gallery", "testRecordedSettings", [](const Given& in) { (void)in; testRecordedSettings(); }},
        {"gallery", "testOutputDirProblem", [](const Given& in) { (void)in; testOutputDirProblem(in.tmp); }},
        // train_tests.cpp
        {"train", "testTrainDataset", [](const Given& in) { (void)in; testTrainDataset(in.tmp); }},
        {"train", "testTrainScreen", [](const Given& in) { (void)in; testTrainScreen(in.tmp); }},
        {"train", "testTrainCaptioning", [](const Given&) { testTrainCaptioning(); }},
        {"train", "testTrainStep", [](const Given&) { testTrainStep(); }},
        {"train", "testPickStep", [](const Given&) { testPickStep(); }},
        {"train", "testTrainIncoming", [](const Given& in) { (void)in; testTrainIncoming(in.tmp); }},
        {"train", "testTrainImageFacts", [](const Given& in) { (void)in; testTrainImageFacts(in.tmp); }},
        {"train", "testTrainChecks", [](const Given& in) { (void)in; testTrainChecks(); }},
        {"train", "testTrainCheckpointFile", [](const Given& in) { (void)in; testTrainCheckpointFile(in.tmp); }},
        {"train", "testTrainRun", [](const Given& in) { (void)in; testTrainRun(); }},
        {"train", "testEpochSheet", [](const Given& in) { (void)in; testEpochSheet(in.tmp); }},
        {"train", "testTrainHistory", [](const Given& in) { (void)in; testTrainHistory(in.tmp); }},
        {"train", "testLoraTrainer", [](const Given& in) { (void)in; testLoraTrainer(in.tmp); }},
        // platform_tests.cpp
        {"platform", "testSystemMemory", [](const Given& in) { (void)in; testSystemMemory(); }},
        {"platform", "testScriptProtocol", [](const Given& in) { (void)in; testScriptProtocol(); }},
        {"platform", "testDialogStartFolder", [](const Given& in) { (void)in; testDialogStartFolder(in.tmp); }},
        {"platform", "testExclusiveLock", [](const Given& in) { (void)in; testExclusiveLock(in.tmp); }},
        {"platform", "testCrashLine", [](const Given& in) { (void)in; testCrashLine(); }},
        {"platform", "testLogRetention", [](const Given& in) { (void)in; testLogRetention(in.tmp); }},
        {"platform", "testLoggerCrashLine", [](const Given& in) { (void)in; testLoggerCrashLine(in.tmp); }},
        // text_llm_tests.cpp
        {"text_llm", "testEnhancementApply", [](const Given& in) { (void)in; testEnhancementApply(); }},
        {"text_llm", "testEnhanceRequest", [](const Given& in) { (void)in; testEnhanceRequest(); }},
        {"text_llm", "testLlmAnswer", [](const Given& in) { (void)in; testLlmAnswer(); }},
        {"text_llm", "testEnhancerSession", [](const Given& in) { (void)in; testEnhancerSession(); }},
        // config_tests.cpp
        {"config", "testAppConfig", [](const Given& in) { (void)in; testAppConfig(in.tmp); }},
        {"config", "testSettingsStore", [](const Given& in) { (void)in; testSettingsStore(in.tmp); }},
        {"config", "testCatalogWatcher", [](const Given& in) { (void)in; testCatalogWatcher(in.tmp); }},
        {"config", "testUpscalePlan", [](const Given& in) { (void)in; testUpscalePlan(in.tmp); }},
        {"config", "testGpuMemory", [](const Given& in) { (void)in; testGpuMemory(); }},
        {"config", "testModelConfig", [](const Given& in) { (void)in; testModelConfig(in.tmp); }},
        // controlnet_tests.cpp
        {"controlnet", "testControlImageSpec", [](const Given& in) { (void)in; testControlImageSpec(in.tmp); }},
        {"controlnet", "testControlNetInfo", [](const Given& in) { (void)in; testControlNetInfo(in.tmp); }},
        {"controlnet", "testControlNetCatalog", [](const Given& in) { (void)in; testControlNetCatalog(in.tmp); }},
        {"controlnet", "testControlCardState", [](const Given& in) { (void)in; testControlCardState(in.tmp); }},
        // detect_tests.cpp
        {"detect", "testDetection", [](const Given& in) { (void)in; testDetection(in.tmp); }},
        {"detect", "testDetailPlan", [](const Given& in) { (void)in; testDetailPlan(); }},
        // onnx_tests.cpp
        {"onnx", "testOnnxTextLength", [](const Given& in) { (void)in; testOnnxTextLength(); }},
        {"onnx", "testOnnxControlInputs", [](const Given& in) { (void)in; testOnnxControlInputs(); }},
        {"onnx", "testExecutionPlan", [](const Given& in) { (void)in; testExecutionPlan(); }},
        {"onnx", "testOrtFailure", [](const Given& in) { (void)in; testOrtFailure(); }},
        {"onnx", "testOnnxParser", [](const Given& in) { (void)in; testOnnxParser(in.tmp); }},
        {"sampling", "testSamplingParity", [](const Given&) { testSamplingParity(); }},
        // inpaint_tests.cpp
        {"inpaint", "testInpaintMask", [](const Given& in) { (void)in; testInpaintMask(); }},
        {"inpaint", "testMaskFill", [](const Given& in) { (void)in; testMaskFill(); }},
        {"inpaint", "testOutpaintPlan", [](const Given& in) { (void)in; testOutpaintPlan(); }},
        {"inpaint", "testRecolour", [](const Given& in) { (void)in; testRecolour(); }},
        {"inpaint", "testMaskCanvas", [](const Given& in) { (void)in; testMaskCanvas(); }},
        {"inpaint", "testEditSession", [](const Given& in) { (void)in; testEditSession(in.tmp); }},
        {"inpaint", "testToolbox", [](const Given& in) { (void)in; testToolbox(in.tmp); }},
        // region_tests.cpp
        {"region", "testRegionPlan", [](const Given&) { testRegionPlan(); }},
        {"region", "testRegionBoxes", [](const Given&) { testRegionBoxes(); }},
        // headless_tests.cpp
        {"headless", "testSheetLayout", [](const Given& in) { (void)in; testSheetLayout(); }},
        {"headless", "testHeadlessArgs", [](const Given& in) { (void)in; testHeadlessArgs(); }},
        {"headless", "testListOutput", [](const Given&) { testListOutput(); }},
        {"headless", "testSameJobBothWays", [](const Given& in) { (void)in; testSameJobBothWays(in.tmp); }},
        {"headless", "testRecordNamesAndThenUpscale", [](const Given& in) { (void)in; testRecordNamesAndThenUpscale(in.tmp); }},
        // models_tests.cpp
        {"models", "testModelSelection", [](const Given& in) { (void)in; testModelSelection(in.tmp); }},
        {"models", "testModelsPage", [](const Given& in) { testModelsPage(in.tmp); }},
        // job_tests.cpp
        {"job", "testJobBuilder", [](const Given& in) { (void)in; testJobBuilder(); }},
        {"job", "testDetailRequest", [](const Given& in) { (void)in; testDetailRequest(); }},
        {"job", "testJobStatus", [](const Given& in) { (void)in; testJobStatus(); }},
        {"job", "testFailure", [](const Given& in) { (void)in; testFailure(); }},
        {"job", "testRunJob", [](const Given& in) { (void)in; testRunJob(); }},
        {"job", "testJobRunner", [](const Given& in) { (void)in; testJobRunner(); }},
        {"job", "testTask", [](const Given& in) { (void)in; testTask(); }},
        {"job", "testNotices", [](const Given& in) { (void)in; testNotices(); }},
        {"job", "testColourPick", [](const Given& in) { (void)in; testColourPick(); }},
        {"job", "testSliderValue", [](const Given& in) { (void)in; testSliderValue(); }},
        {"job", "testCommands", [](const Given& in) { (void)in; testCommands(); }},
        {"job", "testRunChoices", [](const Given& in) { (void)in; testRunChoices(); }},
        {"job", "testOpenedImage", [](const Given&) { testOpenedImage(); }},
        {"job", "testSharpenRequest", [](const Given& in) { (void)in; testSharpenRequest(); }},
        {"job", "testRunProgress", [](const Given& in) { (void)in; testRunProgress(); }},
        {"job", "testImageStrip", [](const Given& in) { (void)in; testImageStrip(); }},
        {"job", "testWaitingLine", [](const Given& in) { (void)in; testWaitingLine(); }},
        {"job", "testVaryRequest", [](const Given& in) { (void)in; testVaryRequest(); }},
        // engine_tests.cpp
        {"engine", "testEngineMessages", [](const Given& in) { testEngineMessages(in.tmp); }},
        {"engine", "testEngineJob", [](const Given& in) { testEngineJob(in.tmp); }},
        {"engine", "testSubprocessTalking", [](const Given&) { testSubprocessTalking(); }},
        {"engine", "testEngineClient", [](const Given& in) { testEngineClient(in.tmp); }},
    };
    return all;
}

} // namespace

int main(int argc, char** argv) {
    const fs::path         modelsDir = argc > 1 ? fs::path(argv[1]) : fs::path("models");
    const std::string_view area      = argc > 2 ? std::string_view(argv[2]) : std::string_view();
    // After a wanted change of a schedule or a sampler: `domain_tests models
    // sampling --debug-write-parity` writes tests/engine/sampling_parity.json
    // again; of a LoRA's reading or maths: `domain_tests models lora
    // --debug-write-parity`, tests/engine/lora_parity.json.
    g_writeParity = argc > 3 && std::string_view(argv[3]) == "--debug-write-parity";

    std::set<std::string_view> areas;
    for (const Test& test : tests()) areas.insert(test.area);
    if (!area.empty() && !areas.contains(area)) {
        std::cerr << "no test area named " << area << "; the areas:";
        for (const std::string_view a : areas) std::cerr << " " << a;
        std::cerr << "\n";
        return 2;
    }

    // The process id in the name: the areas run side by side under `ctest -j`.
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const fs::path root = fs::temp_directory_path() / ("imggen_domain_tests_" + std::to_string(pid));

    for (const Test& test : tests()) {
        if (!area.empty() && test.area != area) continue;
        const Given given{root / test.name, modelsDir};
        const int   failedBefore = g_failed;
        try {
            fs::create_directories(given.tmp);
            test.run(given);
        } catch (const std::exception& e) {
            ++g_failed;
            std::cerr << "FAIL uncaught exception: " << e.what() << "\n";
        }
        // Which test a failure is in: the CHECK lines above say the file and the line.
        if (g_failed != failedBefore) std::cerr << "FAILED in " << test.area << ": " << test.name << "\n";
    }

    std::error_code ec;
    fs::remove_all(root, ec);

    std::cout << (g_failed ? "FAILED" : "OK") << ": " << (g_checks - g_failed) << "/" << g_checks
              << " checks passed" << (area.empty() ? "" : " (" + std::string(area) + ")") << "\n";
    return g_failed ? 1 : 0;
}
