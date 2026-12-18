#pragma once
// What the files of the runtime tests share: the CHECK macro and its counters
// (the domain tests' own), and the list of the tests.
#include "TestSupport.hpp"

// What a test is given.
struct Given {
    fs::path tmp;   // its own folder, empty, removed at the end
    fs::path toy;   // the toy SD 1.5 model (tests/runtime/models/toy_sd15)
};

// A copy of the toy model in `to`: another folder is another model to the cache.
inline fs::path copyOfToy(const Given& in, const fs::path& to) {
    fs::create_directories(to);
    fs::copy(in.toy, to, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    return to;
}

// cache_tests.cpp
void testModelCache(const Given& in);
// run_tests.cpp
void testRun(const Given& in);
void testRunStopped(const Given& in);
void testRunRefused(const Given& in);
void testPipelines(const Given& in);
// edit_tests.cpp
void testEdit(const Given& in);
void testInpainting(const Given& in);
void testHires(const Given& in);
// lora_tests.cpp
void testLoraMerge(const Given& in);
void testUnetNaN(const Given& in);
void testCardFull(const Given& in);
// job_tests.cpp
void testJobDone(const Given& in);
void testJobStopped(const Given& in);
void testJobFailed(const Given& in);
void testSheetAndRecolour(const Given& in);
// engine_tests.cpp
void testEngineRun(const Given& in);
