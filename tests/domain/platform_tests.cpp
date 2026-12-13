#include "TestSupport.hpp"

#include "job/DialogTask.hpp"
#include "managers/Logger.hpp"
#include "platform/ExclusiveLock.hpp"
#include "platform/ExecutablePath.hpp"
#include "platform/ScriptProtocol.hpp"
#include "import/ImportPlan.hpp"
#include "platform/ZenityCommand.hpp"

#include <atomic>
#include <chrono>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// An OS dialog off the UI thread: one at a time, the answer taken once, and
// nothing waits for a dialog that is still open.
void testDialogTask() {
    const auto waitFor = [](const auto& done) {
        for (int i = 0; i < 4000 && !done(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return done();
    };
    DialogTask<std::string> dialog;
    CHECK(!dialog.open() && !dialog.poll());

    auto release = std::make_shared<std::atomic<bool>>(false);
    CHECK(dialog.start([release] {
        while (!release->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return std::string("picked.png");
    }));
    CHECK(dialog.open());
    CHECK(!dialog.poll());                                        // still open: no answer, no wait
    CHECK(!dialog.start([] { return std::string("second"); }));   // one at a time
    release->store(true);
    // waitFor asks once more after a yes: the answer taken is kept.
    std::optional<std::string> answer;
    const auto taken = [&] {
        if (auto a = dialog.poll()) answer = std::move(a);
        return answer.has_value();
    };
    CHECK(waitFor(taken));
    CHECK(answer && *answer == "picked.png");
    CHECK(!dialog.open() && !dialog.poll());                      // taken once

    // A dialog closed without a choice, and one that throws: an empty answer.
    answer.reset();
    CHECK(dialog.start([] { return std::string("x").substr(1); }));
    CHECK(waitFor(taken) && answer->empty());
    answer.reset();
    CHECK(dialog.start([]() -> std::string { throw std::runtime_error("no dialog"); }));
    CHECK(waitFor(taken) && answer->empty());

    // Destroyed with its dialog open: returns at once, the thread ends later.
    auto held = std::make_shared<std::atomic<bool>>(false);
    auto ended = std::make_shared<std::atomic<bool>>(false);
    {
        DialogTask<int> open;
        CHECK(open.start([held, ended] {
            while (!held->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ended->store(true);
            return 1;
        }));
    }
    CHECK(!ended->load());
    held->store(true);
    CHECK(waitFor([&] { return ended->load(); }));
}

// The Linux file chooser: zenity as an argument vector (no shell, so no
// quoting), and its answer picked out of what it wrote.
// The lines a script prints for the app (ScriptProtocol.hpp), and the steps
// of the import's script.
void testScriptProtocol() {
    using script_protocol::Kind;
    using script_protocol::parse;
    const auto is = [](std::string_view line, Kind kind, std::string_view rest) {
        const script_protocol::Line parsed = parse(line);
        return parsed.kind == kind && parsed.rest == rest;
    };
    CHECK(is("PROGRESS:analyzing", Kind::Progress, "analyzing"));
    CHECK(is("PROGRESS:training:50/2300\r\n", Kind::Progress, "training:50/2300"));
    CHECK(is("PROGRESS:", Kind::Progress, ""));
    CHECK(is("VERIFY:warn:capability:only 3/8 UNet base weights match", Kind::Verify,
             "warn:capability:only 3/8 UNet base weights match"));
    CHECK(is("VERIFY:done", Kind::Verify, "done"));
    CHECK(is("ERROR:Could not read C:\\models\\a.safetensors: [Errno 2]\r", Kind::Error,
             "Could not read C:\\models\\a.safetensors: [Errno 2]"));
    CHECK(is("ERROR:", Kind::Error, ""));
    // A tag counts at the start of the line, as it is written.
    CHECK(is(" PROGRESS:done", Kind::Text, " PROGRESS:done"));
    CHECK(is("pip: ERROR: No matching distribution", Kind::Text, "pip: ERROR: No matching distribution"));
    CHECK(is("error:lower case", Kind::Text, "error:lower case"));
    CHECK(is("Exporting unet 2/5\r", Kind::Text, "Exporting unet 2/5"));
    CHECK(is("", Kind::Text, "") && is("\r\n", Kind::Text, ""));
    // pip's own "ERROR: ..." lines begin with the tag too: they are errors, with their space.
    CHECK(is("ERROR: Could not find a version", Kind::Error, " Could not find a version"));

    CHECK(script_protocol::errorOf("ERROR:no caption file") == "no caption file");
    CHECK(script_protocol::errorOf("PROGRESS:done").empty() && script_protocol::errorOf("a line").empty());

    using import_plan::ScriptStep;
    using import_plan::scriptStepOf;
    CHECK(scriptStepOf("analyzing") == ScriptStep::Analyzing);
    CHECK(scriptStepOf("exporting_sd15") == ScriptStep::Exporting && scriptStepOf("exporting_sdxl") == ScriptStep::Exporting
          && scriptStepOf("exporting_controlnet") == ScriptStep::Exporting);
    CHECK(scriptStepOf("validating") == ScriptStep::Validating && scriptStepOf("verifying") == ScriptStep::Verifying);
    CHECK(scriptStepOf("done") == ScriptStep::Other && scriptStepOf("") == ScriptStep::Other
          && scriptStepOf("sampling") == ScriptStep::Other);
}

void testZenityCommand() {
    using platform::zenityArgs;
    using platform::chosenPath;
    using Args = std::vector<std::string>;

    CHECK((zenityArgs("Add images", false, {"Images", {"*.png", "*.jpg"}}, "/data", true) ==
           Args{"zenity", "--file-selection", "--multiple", "--separator=\n", "--title=Add images",
                "--file-filter=Images | *.png *.jpg", "--filename=/data/"}));
    {
        const auto exists = [](const std::string& p) { return p.rfind("/there/", 0) == 0; };
        CHECK((platform::chosenPaths({"Gtk-WARNING: something", "/there/a.png\n", "/there/b c.png\r\n", "",
                                      "/gone/x.png", "/there/a.png"}, exists)
               == Args{"/there/a.png", "/there/b c.png"}));
        CHECK(platform::chosenPaths({}, exists).empty());
    }
    CHECK((zenityArgs("Select folder", true, {}, "") ==
           Args{"zenity", "--file-selection", "--directory", "--title=Select folder"}));
    CHECK((zenityArgs("Select the control image", false,
                      {"Images", {"*.png", "*.jpg"}}, "") ==
           Args{"zenity", "--file-selection", "--title=Select the control image",
                "--file-filter=Images | *.png *.jpg"}));
    // The start folder is one argument whatever it holds, with one slash at its end.
    CHECK((zenityArgs("t", true, {}, "/home/o'brien/my images").back() == "--filename=/home/o'brien/my images/"));
    CHECK((zenityArgs("t", true, {}, "/a/b/").back() == "--filename=/a/b/"));
    CHECK((zenityArgs("t", false, {"Safetensors files", {"*.safetensors"}}, "/m; rm -rf $HOME") ==
           Args{"zenity", "--file-selection", "--title=t",
                "--file-filter=Safetensors files | *.safetensors", "--filename=/m; rm -rf $HOME/"}));

    const auto exists = [](const std::string& p) { return p == "/out/a.png" || p == "/out/it's here"; };
    CHECK(chosenPath({"/out/a.png"}, exists) == "/out/a.png");
    CHECK(chosenPath({"/out/it's here\r"}, exists) == "/out/it's here");
    // GTK warnings before and after the answer, and empty lines.
    CHECK(chosenPath({"Gtk-Message: 12:00:00.000: GtkDialog mapped without a transient parent.",
                      "/out/a.png", "", "(zenity:42): Gtk-WARNING **: something"}, exists) == "/out/a.png");
    // Closed without a choice: nothing that exists.
    CHECK(chosenPath({}, exists).empty());
    CHECK(chosenPath({"(zenity:42): Gtk-WARNING **: cannot open display"}, exists).empty());
}

// Where the folder chooser of a settings field opens.
void testDialogStartFolder(const fs::path& tmp) {
    using platform::dialogStartFolder;
    const fs::path base = tmp / "start_folder";
    fs::create_directories(base / "loras" / "sdxl");
    const auto native = [](fs::path p) { return p.make_preferred().string(); };

    CHECK(dialogStartFolder("", base).empty());
    // A relative field is taken from the app's folder; an absolute one as it is.
    CHECK(dialogStartFolder("loras", base) == native(base / "loras"));
    CHECK(dialogStartFolder("loras/sdxl", base) == native(base / "loras" / "sdxl"));
    CHECK(dialogStartFolder((base / "loras").string(), tmp / "elsewhere") == native(base / "loras"));
    // A folder that is not there yet: the nearest one above it that is.
    CHECK(dialogStartFolder("loras/new/deeper", base) == native(base / "loras"));
    CHECK(dialogStartFolder("assets/generated", base) == native(base));
    // A file where a folder is expected: its folder.
    { std::ofstream(base / "loras" / "a.safetensors") << "x"; }
    CHECK(dialogStartFolder("loras/a.safetensors", base) == native(base / "loras"));
}

// The lock other processes of the app see (the instance claim, the model
// store's import lock). A second take in the same process is refused too, as
// one from another process: the same answer on Linux (flock) and Windows (a
// named mutex).
void testExclusiveLock(const fs::path& tmp) {
    using platform::ExclusiveLock;
    const fs::path key = tmp / "locks" / "deeper" / "a.lock";   // its folders are made
    {
        ExclusiveLock first = ExclusiveLock::tryTake(key);
        CHECK(first.taken());
        CHECK(ExclusiveLock::tryTake(key).state() == ExclusiveLock::State::Held);
        // Another key is another lock.
        CHECK(ExclusiveLock::tryTake(tmp / "locks" / "b.lock").taken());
        // Moved, it is still held; the lock moved from holds nothing.
        ExclusiveLock moved = std::move(first);
        CHECK(moved.taken() && first.state() == ExclusiveLock::State::Failed);   // NOLINT(bugprone-use-after-move)
        CHECK(ExclusiveLock::tryTake(key).state() == ExclusiveLock::State::Held);
        // A relative key and its absolute path are the same lock.
        const fs::path before = fs::current_path();
        fs::current_path(tmp);
        CHECK(ExclusiveLock::tryTake(fs::path("locks") / "deeper" / "a.lock").state() == ExclusiveLock::State::Held);
        fs::current_path(before);
    }
    // Let go with its object: taken again.
    CHECK(ExclusiveLock::tryTake(key).taken());
}

// The line a signal handler writes: in the log file, after what the stream
// wrote, with no lock taken. Starts the logger on a file of the temporary
// folder (the last test to run: what follows would log there).
void testLoggerCrashLine(const fs::path& tmp) {
    CHECK(Logger::isPrimaryInstance());
    Logger::crashLine("before init");   // no file yet: standard error only, no crash

    const fs::path log = tmp / "crash_test.log";
    Logger::setBuildLine("image_generator abc1234, a test build");
    Logger::init(log.string());
    Logger::setBuildLine("");   // for this file only
    CHECK(Logger::isPrimaryInstance());
    Logger::info("a line of the stream");
    Logger::crashLine("SIGSEGV");
    Logger::info("and one after");
    // A thread with a tag: its lines carry it after the level, a tag inside
    // another gives way to it and comes back, and the thread that started it
    // keeps none.
    std::thread([] {
        const Logger::ThreadTag job("job 3");
        Logger::info("from the job");
        {
            const Logger::ThreadTag inner("inner");
            Logger::warn("from inside");
        }
        Logger::error("the job again");
    }).join();
    Logger::info("untagged again");

    const std::string text = slurp(log);
    // The build's line is the second one, under the header.
    {
        const auto firstEnd = text.find('\n');
        CHECK(firstEnd != std::string::npos && text.find("=== Image generation log") < firstEnd);
        if (firstEnd != std::string::npos)
            CHECK(text.compare(firstEnd + 1, 39, "image_generator abc1234, a test build\n[") == 0);
    }
    // The time of a line has its milliseconds: "[YYYY-MM-DD HH:MM:SS.mmm][INFO] ".
    {
        const auto at = text.find("][INFO] a line of the stream");
        CHECK(at != std::string::npos && at >= 24);
        if (at != std::string::npos && at >= 24) {
            const std::string stamp = text.substr(at - 24, 25);   // "[2026-12-11 14:06:46.123]"
            CHECK(stamp[0] == '[' && stamp[11] == ' ' && stamp[20] == '.' && stamp[24] == ']');
            for (const int i : {21, 22, 23}) CHECK(stamp[static_cast<std::size_t>(i)] >= '0' && stamp[static_cast<std::size_t>(i)] <= '9');
        }
    }
    CHECK(text.find("][INFO][job 3] from the job\n") != std::string::npos);
    CHECK(text.find("][WARN][inner] from inside\n") != std::string::npos);
    CHECK(text.find("][ERROR][job 3] the job again\n") != std::string::npos);
    CHECK(text.find("][INFO] untagged again\n") != std::string::npos);
    const auto stream = text.find("[INFO] a line of the stream");
    const auto crash  = text.find("[CRASH] SIGSEGV\n");
    const auto after  = text.find("[INFO] and one after");
    CHECK(stream != std::string::npos && crash != std::string::npos && after != std::string::npos);
    CHECK(stream < crash && crash < after);
    CHECK(text.find("before init") == std::string::npos);

    // Not the first instance (main()'s claim, held by another): the log is
    // "<stem>.<pid><ext>" beside the first one's, which is not touched.
    Logger::setPrimaryInstance(false);
    CHECK(!Logger::isPrimaryInstance());
    const fs::path second = tmp / "second.log";
    Logger::init(second.string());
    Logger::info("a line of the second");
    CHECK(!fs::exists(second));
    fs::path written;
    for (const auto& entry : fs::directory_iterator(tmp)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("second.") && name != "second.log" && name.ends_with(".log")) written = entry.path();
    }
    CHECK(!written.empty());
    if (!written.empty()) {
        const std::string secondText = slurp(written);
        CHECK(secondText.find("Another instance is running and writes " + second.string()) != std::string::npos);
        CHECK(secondText.find("a line of the second") != std::string::npos);
    }
    Logger::setPrimaryInstance(true);
}

// ── The system memory still to take ───────────────────────────────────────────
#include "platform/SystemMemory.hpp"
void testSystemMemory() {
    using platform::memAvailableMbFromMeminfo;
    CHECK(memAvailableMbFromMeminfo("MemTotal:       20420000 kB\nMemFree:  1024 kB\n"
                                    "MemAvailable:   14680064 kB\nBuffers: 1 kB\n") == 14336);
    CHECK(memAvailableMbFromMeminfo("MemAvailable:\t2048 kB") == 2);
    CHECK(memAvailableMbFromMeminfo("MemTotal: 5 kB\n") == -1 && memAvailableMbFromMeminfo("") == -1);
    CHECK(memAvailableMbFromMeminfo("MemAvailable: lots kB\n") == -1);
    CHECK(memAvailableMbFromMeminfo("XMemAvailable: 4096 kB\nMemAvailable: 8192 kB\n") == 8);
#ifndef _WIN32
    CHECK(platform::availableSystemMemoryMb() > 0);   // this computer's own
#endif
}
