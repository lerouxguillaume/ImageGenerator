// Tests of the runtime: the real loader, model cache and pipeline, on ONNX
// Runtime's CPU provider, with toy models (make_toy_models.py: the files an
// SD 1.5 export has, a few kB, a run in milliseconds). No card, no real model.
// They check the path of a run, not its image: a toy model's pixels mean
// nothing and are compared only with each other.
//
//   ctest --test-dir build                         every area, one ctest entry each
//   ./build/runtime_tests <toy models dir>         every test, in one process
//   ./build/runtime_tests <toy models dir> AREA    the tests of one area (the name
//                                                  of its *_tests.cpp file: cache, run...)
//
// Each test is given a temporary folder of its own and makes its own
// sd::Pipeline or ModelManager: none reads what another left.
#include "RuntimeTests.hpp"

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

struct Test {
    std::string_view                  area;
    std::string_view                  name;
    std::function<void(const Given&)> run;
};

// In the order they run. A new test: one line here, in its area.
const std::vector<Test>& tests() {
    static const std::vector<Test> all = {
        // cache_tests.cpp
        {"cache", "testModelCache", testModelCache},
        // run_tests.cpp
        {"run", "testRun", testRun},
        {"run", "testRunStopped", testRunStopped},
        {"run", "testRunRefused", testRunRefused},
        {"run", "testPipelines", testPipelines},
        // edit_tests.cpp
        {"edit", "testEdit", testEdit},
        {"edit", "testInpainting", testInpainting},
        {"edit", "testHires", testHires},
        // lora_tests.cpp
        {"lora", "testLoraMerge", testLoraMerge},
        {"lora", "testUnetNaN", testUnetNaN},
        {"lora", "testCardFull", testCardFull},
        // job_tests.cpp
        {"job", "testJobDone", testJobDone},
        {"job", "testJobStopped", testJobStopped},
        {"job", "testJobFailed", testJobFailed},
        {"job", "testSheetAndRecolour", testSheetAndRecolour},
        // engine_tests.cpp
        {"engine", "testEngineRun", testEngineRun},
    };
    return all;
}

} // namespace

int main(int argc, char** argv) {
    const fs::path         toyDir = argc > 1 ? fs::path(argv[1]) : fs::path("tests/runtime/models");
    const std::string_view area   = argc > 2 ? std::string_view(argv[2]) : std::string_view();

    std::set<std::string_view> areas;
    for (const Test& test : tests()) areas.insert(test.area);
    if (!area.empty() && !areas.contains(area)) {
        std::cerr << "no test area named " << area << "; the areas:";
        for (const std::string_view a : areas) std::cerr << " " << a;
        std::cerr << "\n";
        return 2;
    }
    if (!fs::exists(toyDir / "toy_sd15" / "unet.onnx")) {
        std::cerr << "no toy model in " << toyDir.string() << " (tests/runtime/make_toy_models.py makes them)\n";
        return 2;
    }

    // The process id in the name: the areas run side by side under `ctest -j`.
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const fs::path root = fs::temp_directory_path() / ("imggen_runtime_tests_" + std::to_string(pid));

    for (const Test& test : tests()) {
        if (!area.empty() && test.area != area) continue;
        const Given given{root / test.name, toyDir / "toy_sd15"};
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
