#include "TestSupport.hpp"

#include "job/DialogTask.hpp"
#include "managers/Logger.hpp"
#include "log/LogRetention.hpp"
#include "platform/CrashTrace.hpp"
#include "platform/ExclusiveLock.hpp"
#include "platform/ExecutablePath.hpp"
#include "platform/ScriptProtocol.hpp"
#include "import/ImportPlan.hpp"
#include "platform/ZenityCommand.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <ctime>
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

    Logger::setBuildLine("image_generator abc1234, a test build");
    {
        Logger::Run run;
        run.dir  = (tmp / "logs_crash").string();
        run.kind = "test";
        Logger::open(run);
    }
    Logger::setBuildLine("");   // for this file only
    // The run's file: `<start>_test_<pid>.log` in its folder.
    const fs::path log = Logger::currentPath();
    CHECK(log.parent_path() == tmp / "logs_crash" && fs::exists(log));
    {
        const auto run = logfiles::runOf(log.filename().string());
        CHECK(run.has_value() && log.filename().string() == *run + ".log");
        CHECK(log.filename().string().find("_test_") == 19);
    }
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

    // Not the first instance (main()'s claim, held by another): the header
    // says so; the file is its own as any run's.
    Logger::setPrimaryInstance(false);
    CHECK(!Logger::isPrimaryInstance());
    {
        Logger::Run run;
        run.dir = (tmp / "logs_second").string();
        Logger::open(run);
    }
    Logger::info("a line of the second");
    {
        const std::string secondText = slurp(Logger::currentPath());
        CHECK(secondText.find("Another Image Generator of this folder is running beside this one") != std::string::npos);
        CHECK(secondText.find("a line of the second") != std::string::npos);
    }
    Logger::setPrimaryInstance(true);

    // A command's run: no file until its first line, then named by the command.
    {
        const fs::path dir = tmp / "logs_lazy";
        Logger::Run run;
        run.dir = dir.string();
        Logger::openAtFirstLine(run);
        Logger::nameRun("train start");
        CHECK(!fs::exists(dir));
        Logger::crashLine("SIGABRT");   // before the first line: standard error only
        Logger::info("the command's first line");
        const fs::path path = Logger::currentPath();
        CHECK(path.parent_path() == dir && path.filename().string().find("_train-start_") == 19);
        const std::string lazyText = slurp(path);
        CHECK(lazyText.find("the command's first line") != std::string::npos
              && lazyText.find("[CRASH]") == std::string::npos);
    }

    // The files of the versions before the logs folder go when a run opens.
    {
        const fs::path app = tmp / "old_app";
        fs::create_directories(app);
        for (const char* name : {"Image_generator.log", "Image_generator.log.lock", "Image_generator.4242.log",
                                 "Image_generator.notes.log", "other.log"})
            std::ofstream(app / name) << "x";
        Logger::Run run;
        run.dir         = (app / "logs").string();
        run.oldNamesDir = app.string();
        Logger::open(run);
        CHECK(!fs::exists(app / "Image_generator.log") && !fs::exists(app / "Image_generator.log.lock")
              && !fs::exists(app / "Image_generator.4242.log"));
        CHECK(fs::exists(app / "Image_generator.notes.log") && fs::exists(app / "other.log"));
        CHECK(slurp(Logger::currentPath()).find("Removed 3 log file(s) of the versions before") != std::string::npos);
    }

    // A run past its size: the log keeps its start, the tail its end, emptied
    // when it is full; the crash line goes to the file being written.
    {
        Logger::Run run;
        run.dir = (tmp / "logs_cap").string();
        run.cap = 2000;
        Logger::open(run);
        const fs::path head = Logger::currentPath();
        const fs::path tail = head.parent_path() / (head.stem().string() + ".tail.log");
        Logger::info("the start of the run");
        for (int i = 0; i < 200; ++i) Logger::info("line " + std::to_string(i) + " of a long run, with some words");
        Logger::crashLine("SIGSEGV");
        Logger::info("the last line");
        CHECK(Logger::currentPath() == head.string());
        const std::string headText = slurp(head), tailText = slurp(tail);
        CHECK(headText.find("the start of the run") != std::string::npos);
        CHECK(headText.find("line 199 ") == std::string::npos);
        CHECK(fs::file_size(head) < 2000 + 200);
        CHECK(fs::file_size(tail) < 2000 + 200);
        CHECK(tailText.find("earlier lines dropped") != std::string::npos);
        CHECK(tailText.find("the start of the run is in " + head.filename().string()) != std::string::npos);
        CHECK(tailText.find("line 0 ") == std::string::npos);
        const auto crashAt = tailText.find("[CRASH] SIGSEGV\n"), last = tailText.find("the last line");
        CHECK(crashAt != std::string::npos && last != std::string::npos && crashAt < last);
    }
}

// The [CRASH] line of the Windows filter, made without allocating.
void testCrashLine() {
    char line[256];
    crashtrace::Seen seen;
    seen.code          = 0xC0000005u;
    seen.accessKind    = 1;
    seen.accessAddress = 0;
    seen.module        = "nvcuda64.dll";
    seen.offset        = 0x1A2B3C;
    seen.thread        = 4321;
    seen.dumpName      = "2026-12-13_18-09-48_window_42.dmp";
    CHECK(crashtrace::formatLine(seen, line, sizeof(line)) == std::strlen(line));
    CHECK(std::string(line) == "exception 0xC0000005 (access violation, writing 0x0) in nvcuda64.dll+0x1a2b3c, "
                               "thread 4321; minidump 2026-12-13_18-09-48_window_42.dmp");
    // Reading, an address; no module known, no dump.
    seen.accessKind    = 0;
    seen.accessAddress = 0xFFFFFFFFFFFFFFFFull;
    seen.module        = {};
    seen.dumpName      = {};
    crashtrace::formatLine(seen, line, sizeof(line));
    CHECK(std::string(line) == "exception 0xC0000005 (access violation, reading 0xffffffffffffffff), thread 4321");
    // A code with a name and no address; one without a name.
    seen.code = 0xC00000FDu;
    crashtrace::formatLine(seen, line, sizeof(line));
    CHECK(std::string(line) == "exception 0xC00000FD (stack overflow), thread 4321");
    seen.code = 0xE06D7363u;
    crashtrace::formatLine(seen, line, sizeof(line));
    CHECK(std::string(line) == "exception 0xE06D7363, thread 4321");
    // A buffer too small: cut, always ended.
    char small[12];
    CHECK(crashtrace::formatLine(seen, small, sizeof(small)) == 11 && std::string(small) == "exception 0");
}

// The runs' files: their names, and which go when a run starts.
void testLogRetention(const fs::path& tmp) {
    using logfiles::Seen;
    // Names.
    {
        std::tm tm{};
        tm.tm_year = 126; tm.tm_mon = 11; tm.tm_mday = 3; tm.tm_hour = 7; tm.tm_min = 5; tm.tm_sec = 9;
        CHECK(logfiles::runName(tm, "generate", 42) == "2026-12-03_07-05-09_generate_42");
        CHECK(logfiles::runName(tm, "train start", 7) == "2026-12-03_07-05-09_train-start_7");
        CHECK(logfiles::kindOf("Train  Start!") == "train-start" && logfiles::kindOf("--") == "command");
        CHECK(logfiles::runOf("2026-12-03_07-05-09_generate_42.log") == "2026-12-03_07-05-09_generate_42");
        CHECK(logfiles::runOf("2026-12-03_07-05-09_generate_42.tail.log") == "2026-12-03_07-05-09_generate_42");
        CHECK(logfiles::runOf("2026-12-03_07-05-09_generate_42.dmp") == "2026-12-03_07-05-09_generate_42");
        for (const char* stranger : {"Image_generator.log", "2026-12-03_07-05-09_generate_42.txt",
                                     "2026-12-03_07-05-09__42.log", "2026-12-03_07-05-09_generate_.log",
                                     "2026-12-03_07-05-09_Generate_42.log", "2026-12-3_07-05-09_generate_42.log",
                                     "notes.log"})
            CHECK(!logfiles::runOf(stranger));
        const auto start = logfiles::startOf("2026-12-03_07-05-09_generate_42");
        CHECK(start.has_value());
        if (start) {
            std::tm back{};
#if defined(_WIN32)
            localtime_s(&back, &*start);
#else
            localtime_r(&*start, &back);
#endif
            CHECK(back.tm_mday == 3 && back.tm_hour == 7 && back.tm_min == 5 && back.tm_sec == 9);
        }
    }

    // The rule. Runs a day apart, the newest today.
    const std::time_t now = *logfiles::startOf("2026-12-20_12-00-00_window_1");
    const auto dayRun = [](int day, const char* kind = "generate") {
        char name[64];
        std::snprintf(name, sizeof(name), "2026-12-%02d_12-00-00_%s_%d", day, kind, day);
        return std::string(name);
    };
    const auto has = [](const std::vector<std::string>& v, const std::string& name) {
        return std::find(v.begin(), v.end(), name) != v.end();
    };
    {
        // Twenty days of runs, one a day, small: past 14 days they go, the
        // tail and the dump of a run with it; a stranger file is not looked at.
        std::vector<Seen> files{{"notes.log", 1}};
        for (int day = 1; day <= 20; ++day) files.push_back({dayRun(day) + ".log", 100});
        files.push_back({dayRun(3) + ".tail.log", 100});
        files.push_back({dayRun(3) + ".dmp", 100});
        const auto gone = logfiles::filesToRemove(files, {}, now);
        CHECK(gone.size() == 5 + 2);   // days 1 to 5 (more than 14 days before the 20th, at noon)
        CHECK(has(gone, dayRun(5) + ".log") && !has(gone, dayRun(6) + ".log"));
        CHECK(has(gone, dayRun(3) + ".tail.log") && has(gone, dayRun(3) + ".dmp"));
        CHECK(!has(gone, "notes.log"));
        // A run in use stays, however old.
        const auto inUse = logfiles::filesToRemove(files, {dayRun(2)}, now);
        CHECK(!has(inUse, dayRun(2) + ".log") && has(inUse, dayRun(1) + ".log"));
    }
    {
        // The five newest stay whatever their age (a month away).
        std::vector<Seen> files;
        for (int day = 1; day <= 8; ++day) files.push_back({dayRun(day) + ".log", 100});
        const auto gone = logfiles::filesToRemove(files, {}, now + std::time_t{60} * 24 * 3600);
        CHECK(gone.size() == 3 && has(gone, dayRun(3) + ".log") && !has(gone, dayRun(4) + ".log"));
    }
    {
        // More than 30 runs of today: the oldest go, the newest 30 stay.
        std::vector<Seen> files;
        for (int i = 0; i < 35; ++i) {
            char name[64];
            std::snprintf(name, sizeof(name), "2026-12-20_10-%02d-00_generate_%d.log", i, i);
            files.push_back({name, 100});
        }
        const auto gone = logfiles::filesToRemove(files, {}, now);
        CHECK(gone.size() == 5 && has(gone, "2026-12-20_10-00-00_generate_0.log")
              && has(gone, "2026-12-20_10-04-00_generate_4.log") && !has(gone, "2026-12-20_10-05-00_generate_5.log"));
    }
    {
        // Too heavy: the oldest go until 200 MB, never one of the newest five
        // (days 14 to 18 here: 300 MB stay).
        const std::uintmax_t mb = 1024ull * 1024;
        std::vector<Seen> files;
        for (int day = 11; day <= 18; ++day) files.push_back({dayRun(day) + ".log", 60 * mb});
        const auto gone = logfiles::filesToRemove(files, {}, now);
        CHECK(gone.size() == 3 && has(gone, dayRun(13) + ".log") && !has(gone, dayRun(14) + ".log"));
        // Lighter: they go until the limit is met, not one more.
        for (Seen& f : files) f.size = 40 * mb;
        const auto lighter = logfiles::filesToRemove(files, {}, now);
        CHECK(lighter.size() == 3 && has(lighter, dayRun(13) + ".log"));   // 320 -> 200 MB
        // All heavy and new: the five newest stay above the limit.
        std::vector<Seen> five(files.end() - 5, files.end());
        CHECK(logfiles::filesToRemove(five, {}, now).empty());
    }

    // On a folder: a run whose process holds its log's lock is in use.
    {
        const fs::path dir = tmp / "logs_prune";
        fs::create_directories(dir);
        for (int day = 1; day <= 8; ++day) std::ofstream(dir / (dayRun(day) + ".log")) << "a line\n";
        std::ofstream(dir / "notes.txt") << "mine";
        const platform::ExclusiveLock alive = platform::ExclusiveLock::tryTake(dir / (dayRun(1) + ".log"));
        CHECK(alive.taken());
        const logfiles::Pruned pruned = logfiles::prune(dir, now);
        CHECK(pruned.files == 2 && pruned.bytes == 14);   // days 2 and 3; day 1 is in use
        CHECK(fs::exists(dir / (dayRun(1) + ".log")) && !fs::exists(dir / (dayRun(2) + ".log"))
              && !fs::exists(dir / (dayRun(3) + ".log")) && fs::exists(dir / (dayRun(4) + ".log")));
        CHECK(fs::exists(dir / "notes.txt"));
    }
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
