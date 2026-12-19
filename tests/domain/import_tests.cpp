#include "TestSupport.hpp"

#include "import/ImportPlan.hpp"
#include "import/ImportView.hpp"
#include "import/ImportedModelRegistry.hpp"
#include "import/ModelImporter.hpp"
#include "import/ModelStore.hpp"
#include "import/PythonEnvManager.hpp"
#include "import/PythonEnvSwitch.hpp"
#include "import/Sha256.hpp"
#include "prompt/PromptJson.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#include <sys/types.h>
#endif

// A folder the registry lists: a model of the engine's format (a bare folder,
// or one of an ONNX export, is "outdated" and left out).
static void engineFolder(const fs::path& dir, const std::string& type = "sd15") {
    fs::create_directories(dir);
    std::ofstream(dir / "model.json") << R"({"format":2,"type":")" + type + R"(","capabilities":{}})";
}

// ── Imported-model registry: display order ────────────────────────────────────
void testRegistryOrder(const fs::path& tmp) {
    const fs::path dir = tmp / "order";
    nlohmann::json j;
    j["models"] = nlohmann::json::array();
    const std::pair<const char*, const char*> entries[] = {
        {"old", "2026-07-07T12:10:12Z"}, {"undatedA", ""}, {"new", "2026-12-01T19:05:12Z"},
        {"mid", "2026-12-01T14:25:46Z"}, {"undatedB", ""}};
    for (const auto& [id, at] : entries) {
        engineFolder(dir / id);
        nlohmann::json e = {{"id", id}, {"name", id}, {"arch", "sd15"}, {"onnxPath", (dir / id).string()}};
        if (*at) e["importedAt"] = at;
        j["models"].push_back(e);
    }
    { std::ofstream(dir / "registry.json") << j.dump(); }

    ImportedModelRegistry reg(dir / "registry.json");
    const auto sorted = reg.listNewestFirst();
    CHECK(sorted.size() == 5);
    if (sorted.size() == 5) {
        CHECK(sorted[0].id == "new" && sorted[1].id == "mid" && sorted[2].id == "old");
        CHECK(sorted[3].id == "undatedA" && sorted[4].id == "undatedB");   // registry order kept
    }
    CHECK(reg.list().size() == 5 && reg.list()[0].id == "old");            // list() itself untouched

    // add() dates the entry in memory, so a later save cannot re-date it.
    ImportedModel m;
    m.id = "undatedA"; m.name = "undatedA"; m.arch = "sd15"; m.onnxPath = dir / "undatedA";
    reg.add(m);
    std::string stampedAt;
    for (const auto& e : reg.list()) if (e.id == "undatedA") stampedAt = e.importedAt;
    CHECK(!stampedAt.empty());
    CHECK(reg.listNewestFirst()[0].id == "undatedA" || stampedAt <= "2026-12-01T19:05:12Z");
    const auto saved = nlohmann::json::parse(std::ifstream(dir / "registry.json"));
    for (const auto& e : saved["models"])
        if (e["id"] == "undatedA") CHECK(e["importedAt"] == stampedAt);
}

// ── The hash of a source file, and what it decides in the import plan ─────────
void testSourceHash(const fs::path& tmp) {
    using namespace import_plan;
    // Published values (FIPS 180-4 examples): nothing, one block, two blocks,
    // a million bytes.
    CHECK(sha256::ofBytes("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256::ofBytes("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256::ofBytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
          == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const std::string million(1000000, 'a');
    CHECK(sha256::ofBytes(million) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    // Fed in pieces of any size: the same value.
    {
        sha256::Hasher pieces;
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(million.data());
        for (std::size_t at = 0, step = 1; at < million.size(); at += step, step = step % 131 + 1)
            pieces.update(bytes + at, std::min(step, million.size() - at));
        CHECK(pieces.hex() == sha256::ofBytes(million));
    }

    const fs::path managed = tmp / "hash_managed";
    const fs::path srcDir  = tmp / "hash_src";
    fs::create_directories(managed);
    fs::create_directories(srcDir);
    const auto writeFile = [](const fs::path& p, const std::string& body) {
        std::ofstream(p, std::ios::binary) << body;
    };
    // A file larger than one read (4 MiB): the same value as its bytes; the
    // progress ends on the whole size; a stop gives nothing.
    {
        const std::string body = std::string(5u << 20, 'x') + "tail";
        const fs::path big = srcDir / "big.bin";
        writeFile(big, body);
        std::uintmax_t last = 0, total = 0;
        int calls = 0;
        const auto hash = sha256::ofFile(big, [&](std::uintmax_t done, std::uintmax_t all) {
            last = done; total = all; ++calls;
            return true;
        }).orThrow();
        CHECK(hash && *hash == sha256::ofBytes(body));
        CHECK(calls == 2 && last == body.size() && total == body.size());
        CHECK(!sha256::ofFile(big, [](std::uintmax_t, std::uintmax_t) { return false; }).orThrow());
        CHECK(sha256::ofFile(big).orThrow() == hash);
        CHECK(!sha256::ofFile(srcDir / "absent.bin"));
        fs::remove(big);
    }

    // The fingerprint as the importer makes it: stat, then the hash.
    const auto hashed = [](const fs::path& src) {
        SourceFingerprint fp = fingerprintOf(src);
        fp.sha256 = *sha256::ofFile(src).orThrow();
        return fp;
    };
    const fs::path a = srcDir / "model.safetensors";
    const fs::path b = srcDir / "twin.safetensors";      // the same size, other bytes
    writeFile(a, "AAAAAAAA");
    writeFile(b, "BBBBBBBB");
    fs::last_write_time(b, fs::last_write_time(a));     // and the same date
    const SourceFingerprint fa = hashed(a), fb = hashed(b);

    // With a hash on both sides the date does not count, in either direction.
    {
        SourceFingerprint later = fa;
        later.mtime += 3600;                             // the hour of summer time
        CHECK(fa.sameSource(later) && later.sameSource(fa));
        CHECK(fa.mtime == fb.mtime && fa.size == fb.size && !fa.sameSource(fb));
        SourceFingerprint longer = fa;
        longer.size += 1;
        CHECK(!fa.sameSource(longer));
    }
    // A side without a hash (a record of before, a fingerprint not hashed):
    // size and date, as before.
    {
        SourceFingerprint old = fa;
        old.sha256.clear();
        CHECK(old.sameSource(fa) && fa.sameSource(old));
        CHECK(old.sameSource(fb));                       // what the date alone cannot tell
        old.mtime += 3600;
        CHECK(!old.sameSource(fa) && !fa.sameSource(old));
    }
    // The record: the hash is kept; an old record reads back without one and
    // is written back without the key.
    {
        const fs::path dir = managed / "roundtrip";
        fs::create_directories(dir);
        writeFingerprint(dir, fa).orThrow();
        const auto back = readFingerprint(dir);
        CHECK(back && back->sha256 == fa.sha256 && back->size == fa.size && back->mtime == fa.mtime);
        writeFile(dir / kFingerprintFile, R"({"size": 8, "mtime": 5, "path": "x"})");
        const auto old = readFingerprint(dir);
        CHECK(old && old->sha256.empty() && old->size == 8 && old->mtime == 5);
        writeFingerprint(dir, *old).orThrow();
        std::ifstream f(dir / kFingerprintFile);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(text.find("sha256") == std::string::npos);
        // A hash that is not a text: read as absent, the record still usable.
        writeFile(dir / kFingerprintFile, R"({"size": 8, "mtime": 5, "sha256": 12})");
        CHECK(readFingerprint(dir) && readFingerprint(dir)->sha256.empty());
        fs::remove_all(dir);
    }

    const auto plan = [&](const fs::path& src, const SourceFingerprint& fp,
                          const std::vector<std::string>& reg = {}) {
        return planImport(managed, src, fp, reg);
    };
    const auto finished = [&](const fs::path& dir) {
        writeFile(dir / "model.json", R"({"format": 2, "type": "sd15", "capabilities": {}})");
    };

    // The same file with another date: the same model, no `_2` (on Windows the
    // date read moves by an hour across a change of summer time).
    fs::create_directories(managed / "model");
    writeFingerprint(managed / "model", fa).orThrow();
    finished(managed / "model");
    {
        SourceFingerprint summer = fa;
        summer.mtime += 3600;
        const Plan p = plan(a, summer, {"model"});
        CHECK(p.id == "model" && p.mode == Mode::Reimport);
        // Without the hash, as before this rule: another model.
        summer.sha256.clear();
        CHECK(plan(a, summer, {"model"}).id == "model_2");
    }
    // A file of the same name, size and date with other bytes is another model.
    {
        fs::create_directories(srcDir / "elsewhere");
        const fs::path other = srcDir / "elsewhere" / "model.safetensors";
        writeFile(other, "CCCCCCCC");
        fs::last_write_time(other, fs::last_write_time(a));
        const Plan p = plan(other, hashed(other), {"model"});
        CHECK(p.id == "model_2" && p.mode == Mode::Fresh);
    }

    // A model exported from the command line into a folder of another name
    // (a '.' the dialog would turn into '_'), with the script's record: found
    // by its hash. Not in the registry: registered as it is, not exported.
    const fs::path cli = srcDir / "Noob-XL-v1.1.safetensors";
    writeFile(cli, "command line import");
    const SourceFingerprint fc = hashed(cli);
    {
        const fs::path dir = managed / "Noob-XL-v1.1";
        fs::create_directories(dir);
        SourceFingerprint script = fc;
        script.mtime = 1234;                             // the script's clock is not the app's
        writeFingerprint(dir, script).orThrow();
        finished(dir);
        CHECK(sanitizeId(cli.stem().string()) == "Noob-XL-v1_1");
        const Plan unlisted = plan(cli, fc);
        CHECK(unlisted.id == "Noob-XL-v1.1" && unlisted.mode == Mode::AlreadyExported);
        CHECK(unlisted.outDir == dir && unlisted.exportDir == dir);
        // In the registry: a re-import of that model, in a staging folder beside it.
        const Plan listed = plan(cli, fc, {"Noob-XL-v1.1"});
        CHECK(listed.id == "Noob-XL-v1.1" && listed.mode == Mode::Reimport);
        CHECK(listed.exportDir == managed / "Noob-XL-v1.1.staging");
        // Renamed since: still found.
        const fs::path renamed = srcDir / "renamed.safetensors";
        fs::copy_file(cli, renamed);
        CHECK(plan(renamed, hashed(renamed)).id == "Noob-XL-v1.1");
        // Without the hash nothing is searched: the name decides, as before.
        CHECK(plan(cli, fingerprintOf(cli)).id == "Noob-XL-v1_1");
    }
    // The folders an import leaves beside a model are not models: a staging
    // folder with this hash is not the one taken.
    {
        const fs::path solo = srcDir / "solo.safetensors";
        writeFile(solo, "only in staging");
        const SourceFingerprint fs_ = hashed(solo);
        fs::create_directories(managed / "zzz.staging");
        writeFingerprint(managed / "zzz.staging", fs_).orThrow();
        fs::create_directories(managed / "zzz.old");
        writeFingerprint(managed / "zzz.old", fs_).orThrow();
        const Plan p = plan(solo, fs_);
        CHECK(p.id == "solo" && p.mode == Mode::Fresh);
    }
    // Two folders of the same checkpoint: the first by name. An unfinished one
    // found by its hash is resumed.
    {
        const fs::path twice = srcDir / "twice.safetensors";
        writeFile(twice, "two folders");
        const SourceFingerprint ft = hashed(twice);
        fs::create_directories(managed / "copy_b");
        writeFingerprint(managed / "copy_b", ft).orThrow();
        finished(managed / "copy_b");
        fs::create_directories(managed / "copy_a");
        writeFingerprint(managed / "copy_a", ft).orThrow();
        const Plan p = plan(twice, ft);
        CHECK(p.id == "copy_a" && p.mode == Mode::Resume && p.resume);
    }
}

// ── Import plan: model id, resume and collision rules ─────────────────────────
void testImportPlan(const fs::path& tmp) {
    // A step of the export, as its script announces it: the numbers and the name.
    {
        using import_plan::exportStepOf;
        const auto unet = exportStepOf("[2/4  UNet]");
        CHECK(unet && unet->step == 2 && unet->total == 4 && unet->name == "UNet");
        const auto clip = exportStepOf("  [1/5  Text encoder (CLIP-L)]  ");
        CHECK(clip && clip->step == 1 && clip->total == 5 && clip->name == "Text encoder (CLIP-L)");
        const auto bare = exportStepOf("3/4");
        CHECK(bare && bare->step == 3 && bare->total == 4 && bare->name.empty());
        // Not a step: a ratio elsewhere in a line, a total that is no count of
        // steps, a step past its total, a line of text.
        CHECK(!exportStepOf("  Done in 3/4 of the time") && !exportStepOf("[2/40  UNet]"));
        CHECK(!exportStepOf("[5/4  UNet]") && !exportStepOf("[0/0]") && !exportStepOf("Exporting") && !exportStepOf(""));
    }
    using namespace import_plan;
    const fs::path managed = tmp / "plan_managed";
    const fs::path srcDir  = tmp / "plan_src";
    fs::create_directories(managed);
    fs::create_directories(srcDir / "other");
    const auto writeFile = [](const fs::path& p, const std::string& body) {
        std::ofstream(p, std::ios::binary) << body;
    };
    const auto plan = [&](const fs::path& src, const std::vector<std::string>& reg = {}) {
        return planImport(managed, src, fingerprintOf(src), reg);
    };

    // The fingerprint is written whole, through a temporary file (audit C3):
    // read back, written over, nothing left beside it; a folder that is not
    // there is an error.
    {
        const fs::path dir = tmp / "plan_fp";
        fs::create_directories(dir);
        SourceFingerprint fp;
        fp.size = 12; fp.mtime = 34; fp.path = "a.safetensors"; fp.sha256 = "ab";
        writeFingerprint(dir, fp).orThrow();
        fp.size = 56;
        writeFingerprint(dir, fp).orThrow();
        const auto back = readFingerprint(dir);
        CHECK(back && back->size == 56 && back->mtime == 34 && back->sha256 == "ab");
        std::size_t files = 0;
        for ([[maybe_unused]] const auto& e : fs::directory_iterator(dir)) ++files;
        CHECK(files == 1);
        CHECK(!writeFingerprint(tmp / "plan_fp_none", fp) && !fs::exists(tmp / "plan_fp_none"));
    }

    CHECK(sanitizeId("my model-v2.1") == "my_model-v2_1");
    CHECK(sanitizeId("my model") == sanitizeId("my_model"));   // why the fingerprint exists
    // Names Windows refuses as a folder, and a name long enough to pass its
    // path limit once the files of the model are under it.
    CHECK(sanitizeId("con") == "model_con" && sanitizeId("AUX") == "model_AUX");
    CHECK(sanitizeId("Nul") == "model_Nul" && sanitizeId("com1") == "model_com1");
    CHECK(sanitizeId("LPT9") == "model_LPT9");
    CHECK(sanitizeId("com0") == "com0" && sanitizeId("com10") == "com10");
    CHECK(sanitizeId("console") == "console" && sanitizeId("con_v2") == "con_v2");
    CHECK(sanitizeId(std::string(200, 'a')) == std::string(kMaxIdLength, 'a'));
    CHECK(sanitizeId(std::string(kMaxIdLength, 'b')).size() == kMaxIdLength);
    CHECK(controlNetId("aux") == "model_aux");

    // export.log is appended across runs; each run starts with this line.
    CHECK(runHeader("2026-12-03 21:04:05", "my model.safetensors", true)
          == "===== import 2026-12-03 21:04:05 | my model.safetensors | resume =====");
    CHECK(runHeader("2026-12-03 21:04:05", "a.safetensors", false)
          == "===== import 2026-12-03 21:04:05 | a.safetensors | full =====");

    // The dialog's status line skips Python warnings and the source line under them.
    CHECK(statusLine({}).empty());
    CHECK(statusLine({"[3/5  UNet]"}) == "[3/5  UNet]");
    CHECK(statusLine({"[3/5  UNet]",
                      R"(C:\env\Lib\site-packages\diffusers\unet_2d_condition.py:1109: TracerWarning: Converting a tensor)",
                      "  if dim % default_overall_up_factor != 0:",
                      "/env/lib/downsampling.py:136: UserWarning: x",
                      "  assert hidden_states.shape[1] == self.channels"}) == "[3/5  UNet]");
    // An indented line that follows no warning is a status like any other.
    CHECK(statusLine({"[3/5  UNet]", "  Saved unet.onnx  (12 MB)"}) == "  Saved unet.onnx  (12 MB)");
    CHECK(statusLine({"a.py:1: UserWarning: x", "  src"}).empty());

    // The dialog's Arch row, from the file's header (read at Browse: QA pass 20, G3).
    {
        using Info = SafetensorsInfo;
        const auto info = [](Info::ModelType t, Info::Architecture a, bool valid = true) {
            Info i; i.modelType = t; i.architecture = a; i.dtype = "F16"; i.valid = valid;
            return i;
        };
        const std::string dot = "  \xc2\xb7  ";
        const ArchRow model = archRow(info(Info::ModelType::Checkpoint, Info::Architecture::SD15));
        CHECK(model.detected && model.text == "SD 1.5" + dot + "F16   (auto-detected)");
        const ArchRow control = archRow(info(Info::ModelType::ControlNet, Info::Architecture::SDXL));
        CHECK(control.detected && control.text == "ControlNet" + dot + "SDXL" + dot + "F16   (auto-detected)");
        // A ControlNet of a family not told: still named as one.
        CHECK(archRow(info(Info::ModelType::ControlNet, Info::Architecture::Unknown)).text
              == "ControlNet" + dot + "F16   (auto-detected)");
        // A LoRA: a note, whatever its family, never the line of a model.
        const ArchRow lora = archRow(info(Info::ModelType::LoRA, Info::Architecture::SD15));
        CHECK(!lora.detected && lora.text == "LoRA" + dot + "not imported here (put it in the LoRA folder)");
        // No file yet, a file that could not be read, a family not told.
        const std::string standing = "Auto-detected from file on import";
        CHECK(!archRow(Info{}).detected && archRow(Info{}).text == standing);
        CHECK(archRow(info(Info::ModelType::Checkpoint, Info::Architecture::SD15, false)).text == standing);
        CHECK(archRow(info(Info::ModelType::Checkpoint, Info::Architecture::Unknown)).text == standing);
    }

    const fs::path a = srcDir / "my model.safetensors";
    const fs::path b = srcDir / "my_model.safetensors";        // same id, other content
    writeFile(a, "AAAA");
    writeFile(b, "BBBBBBBB");
    const SourceFingerprint fa = fingerprintOf(a), fb = fingerprintOf(b);
    CHECK(fa.size == 4 && fb.size == 8 && !fa.sameSource(fb));

    // Absent directory: plain export under the base id.
    {
        const Plan p = plan(a);
        CHECK(p.id == "my_model" && p.mode == Mode::Fresh && p.outDir == managed / "my_model");
    }

    // Unfinished export of this same file: resume. Fingerprint round-trips.
    const fs::path dirA = managed / "my_model";
    fs::create_directories(dirA);
    writeFingerprint(dirA, fa).orThrow();
    writeFile(dirA / "export.log", "x");
    {
        const auto back = readFingerprint(dirA);
        CHECK(back && back->sameSource(fa) && back->path == a.string());
        CHECK(plan(a).mode == Mode::Resume && plan(a).id == "my_model");
    }
    // Moving the checkpoint keeps it the same model (path is not compared).
    {
        const fs::path moved = srcDir / "other" / "my model.safetensors";
        fs::copy_file(a, moved);
        fs::last_write_time(moved, fs::last_write_time(a));
        CHECK(plan(moved).mode == Mode::Resume && plan(moved).id == "my_model");
    }
    // A DIFFERENT file with the same id must not resume into A's components: it
    // gets its own directory, and finds it again on its next import.
    {
        const Plan p = plan(b);
        CHECK(p.id == "my_model_2" && p.mode == Mode::Fresh);
        fs::create_directories(p.outDir);
        writeFingerprint(p.outDir, fb).orThrow();
        CHECK(plan(b).id == "my_model_2" && plan(b).mode == Mode::Resume);
        CHECK(plan(b).resume && !plan(b).staged() && plan(b).exportDir == p.outDir);
        writeFile(p.outDir / "model.json", "{}");
        CHECK(plan(b).id == "my_model_2" && plan(b).mode == Mode::Reimport);
    }
    // Finished export of the same file: the model exists, so the new export is
    // made in a staging directory next to it, never over it.
    writeFile(dirA / "model.json", "{}");
    CHECK(plan(a).id == "my_model" && plan(a).mode == Mode::Reimport);
    {
        const fs::path staging = managed / "my_model.staging";
        Plan p = plan(a);
        CHECK(p.staged() && p.outDir == dirA && p.exportDir == staging);
        CHECK(!p.resume && !p.wipeExportDir);                 // no staging yet: full export
        // Cancelled or failed re-import of this file: its staging is resumed,
        // with or without a model.json in it.
        fs::create_directories(staging);
        writeFingerprint(staging, fa).orThrow();
        p = plan(a);
        CHECK(p.mode == Mode::Reimport && p.exportDir == staging && p.resume && !p.wipeExportDir);
        writeFile(staging / "model.json", "{}");
        CHECK(plan(a).resume && !plan(a).wipeExportDir);
        // Staging left by another file, or of unknown origin: emptied first.
        writeFingerprint(staging, fb).orThrow();
        p = plan(a);
        CHECK(p.exportDir == staging && !p.resume && p.wipeExportDir);
        fs::remove(staging / kFingerprintFile);
        CHECK(!plan(a).resume && plan(a).wipeExportDir);

        // The swap: the staged export becomes the model, the old one is gone.
        writeFingerprint(staging, fa).orThrow();
        writeFile(staging / "unet.onnx", "NEW");
        writeFile(dirA / "unet.onnx", "OLD");
        writeFile(dirA / "only_in_old.txt", "x");
        fs::create_directories(managed / "my_model.old");     // left by an interrupted swap
        writeFile(managed / "my_model.old" / "junk", "x");
        writeFingerprint(managed / "my_model.old", fa).orThrow();       // a model an import made
        CHECK(swapStaged(dirA, staging).done());
        const auto read = [](const fs::path& f) {
            std::ifstream in(f, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(in), {});
        };
        CHECK(read(dirA / "unet.onnx") == "NEW" && !fs::exists(dirA / "only_in_old.txt"));
        CHECK(!fs::exists(staging) && !fs::exists(managed / "my_model.old"));
        CHECK(plan(a).mode == Mode::Reimport && !plan(a).resume && !plan(a).wipeExportDir);

        // A swap that cannot move the new export in leaves the model as it was.
        using State = Installed::State;
        Installed refused = swapStaged(dirA, managed / "no_such_staging");
        CHECK(refused.state == State::Unchanged && !refused.why.empty() && refused.heldIn.empty());
        CHECK(read(dirA / "unet.onnx") == "NEW");
        CHECK(!fs::exists(managed / "my_model.old"));
        // And one that cannot move the old model aside changes nothing.
        refused = swapStaged(managed / "no_such_model", staging);
        CHECK(refused.state == State::Unchanged && !refused.why.empty());
        // A first install whose export is not there: not done, nothing made.
        refused = installStaged(managed / "never_there", managed / "no_such_staging");
        CHECK(refused.state == State::Unchanged && !fs::exists(managed / "never_there"));

        // App start: staging directories go, models and `.old` directories stay.
        // A `.staging` directory without the fingerprint was not made by an
        // import (the ControlNet folder is a setting): it stays too.
        fs::create_directories(staging);
        writeFingerprint(staging, fa).orThrow();
        writeFile(staging / "unet.onnx", "HALF");
        fs::create_directories(managed / "other.staging" / "sub");
        writeFile(managed / "other.staging" / kFingerprintFile, "{ cut");   // present is enough
        fs::create_directories(managed / "foreign.staging" / "sub");
        writeFile(managed / "foreign.staging" / "sub" / "data", "x");
        fs::create_directories(managed / "my_model.old");
        writeFile(managed / "file.staging", "not a directory");
        const std::vector<std::string> removed = removeStagingDirs(managed);
        CHECK(removed == std::vector<std::string>({"my_model.staging", "other.staging"}));
        CHECK(!fs::exists(staging) && !fs::exists(managed / "other.staging"));
        CHECK(fs::exists(dirA / "unet.onnx") && fs::exists(managed / "my_model.old")
              && fs::exists(managed / "file.staging")
              && fs::exists(managed / "foreign.staging" / "sub" / "data"));
        fs::remove_all(managed / "my_model.old");
        fs::remove(managed / "file.staging");
        CHECK(removeStagingDirs(managed).empty());
        fs::remove_all(managed / "foreign.staging");

        // App start, the `.old` directories. A swap that died between its two
        // renames: the model is only in `<id>.old`, and comes back.
        fs::rename(dirA, managed / "my_model.old");
        ReplacedRecovery r = recoverReplaced(managed);
        CHECK(r.restored == std::vector<std::string>({"my_model"}) && r.removed.empty() && r.kept.empty());
        CHECK(read(dirA / "unet.onnx") == "NEW" && !fs::exists(managed / "my_model.old"));
        CHECK(plan(a).id == "my_model" && plan(a).mode == Mode::Reimport);
        // A swap that died before its last step: the new model is in, the old goes.
        fs::create_directories(managed / "my_model.old");
        writeFingerprint(managed / "my_model.old", fa).orThrow();
        writeFile(managed / "my_model.old" / "unet.onnx", "OLD");
        r = recoverReplaced(managed);
        CHECK(r.removed == std::vector<std::string>({"my_model"}) && r.restored.empty() && r.kept.empty());
        CHECK(read(dirA / "unet.onnx") == "NEW" && !fs::exists(managed / "my_model.old"));
        // An unfinished export where the model was: `.old` may be the only whole
        // copy, nothing is touched.
        fs::create_directories(managed / "half");
        writeFile(managed / "half" / "unet.onnx", "HALF");
        fs::create_directories(managed / "half.old");
        writeFile(managed / "half.old" / "model.json", "{}");   // a model from before fingerprints
        r = recoverReplaced(managed);
        CHECK(r.kept == std::vector<std::string>({"half"}) && r.restored.empty() && r.removed.empty());
        CHECK(fs::exists(managed / "half.old" / "model.json") && read(managed / "half" / "unet.onnx") == "HALF");
        fs::remove_all(managed / "half");
        CHECK(recoverReplaced(managed).restored == std::vector<std::string>({"half"}));
        CHECK(fs::exists(managed / "half" / "model.json"));
        fs::remove_all(managed / "half");
        // A `.old` directory that no import made is not ours: left alone at
        // start, and a swap does not delete it (it fails, the model unchanged).
        fs::create_directories(managed / "notes.old");
        writeFile(managed / "notes.old" / "todo.txt", "x");
        fs::create_directories(managed / "my_model.old");
        writeFile(managed / "my_model.old" / "todo.txt", "x");
        r = recoverReplaced(managed);
        CHECK(r.restored.empty() && r.removed.empty() && r.kept.empty());
        CHECK(fs::exists(managed / "notes.old" / "todo.txt") && !fs::exists(managed / "notes"));
        fs::create_directories(staging);
        writeFingerprint(staging, fa).orThrow();
        CHECK(swapStaged(dirA, staging).state == State::Unchanged);
        CHECK(read(dirA / "unet.onnx") == "NEW" && fs::exists(staging));
        CHECK(fs::exists(managed / "my_model.old" / "todo.txt"));
        fs::remove_all(managed / "notes.old");
        fs::remove_all(managed / "my_model.old");
        fs::remove_all(staging);
        CHECK(recoverReplaced(managed / "no_such_dir").restored.empty());
        CHECK(removeStagingDirs(managed / "no_such_dir").empty());
    }

    // An import that ran to its end (model.json of the engine's format, with
    // its capabilities block) and is not in the registry: registered as it is,
    // nothing converted again. Registered, it is a re-import like any other. A
    // model.json without the block, or of the format of before (an ONNX export,
    // whatever it holds), is not "finished": that stays a re-import.
    {
        const fs::path done = srcDir / "done.safetensors";
        writeFile(done, "DDDDD");
        const fs::path doneDir = managed / "done";
        fs::create_directories(doneDir);
        writeFingerprint(doneDir, fingerprintOf(done)).orThrow();
        writeFile(doneDir / "model.json", R"({"type":"sdxl"})");
        CHECK(!exportFinished(doneDir) && plan(done).mode == Mode::Reimport);
        writeFile(doneDir / "model.json", R"({"type":"sdxl","capabilities":{"verified":true}})");
        CHECK(modelFormat(doneDir) == 1 && !exportFinished(doneDir) && plan(done).mode == Mode::Reimport);
        writeFile(doneDir / "model.json", R"({"format":1,"type":"sdxl","capabilities":{}})");
        CHECK(modelFormat(doneDir) == 1 && !exportFinished(doneDir));
        writeFile(doneDir / "model.json", R"({"format":"2","type":"sdxl","capabilities":{}})");   // not a number
        CHECK(modelFormat(doneDir) == 1 && !exportFinished(doneDir));
        writeFile(doneDir / "model.json", R"({"format":2,"type":"sdxl"})");
        CHECK(modelFormat(doneDir) == 2 && !exportFinished(doneDir) && plan(done).mode == Mode::Reimport);
        writeFile(doneDir / "model.json", R"({"format":2,"type":"sdxl","capabilities":{}})");
        CHECK(exportFinished(doneDir));
        Plan p = plan(done);
        CHECK(p.id == "done" && p.mode == Mode::AlreadyExported);
        CHECK(p.outDir == doneDir && !p.staged() && !p.resume && !p.wipeExportDir);
        p = plan(done, {"done"});
        CHECK(p.mode == Mode::Reimport && p.staged());
        writeFile(doneDir / "model.json", R"({"format":2,"type":"sdxl","capabilities": )");   // cut
        CHECK(!exportFinished(doneDir) && plan(done).mode == Mode::Reimport);
        CHECK(!exportFinished(managed / "no_such_model") && modelFormat(managed / "no_such_model") == 1);

        // This same file, an ONNX export of before that did not end (graphs,
        // no model.json): nothing of it is kept. Emptied; replaced whole when
        // the model is in the list.
        fs::remove(doneDir / "model.json");
        CHECK(plan(done).mode == Mode::Resume);
        writeFile(doneDir / "unet.onnx", "OLD");
        {
            Plan old = plan(done);
            CHECK(old.mode == Mode::WipeAndFresh && old.wipeExportDir && !old.resume && !old.staged());
            old = plan(done, {"done"});
            CHECK(old.mode == Mode::Reimport && old.staged() && !old.resume);
        }
        fs::remove(doneDir / "unet.onnx");

        // What a lost registry is rebuilt from: finished exports an import made.
        writeFile(doneDir / "model.json", R"({"format":2,"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "done.old");                       // never a model
        writeFingerprint(managed / "done.old", fingerprintOf(done)).orThrow();
        writeFile(managed / "done.old" / "model.json", R"({"format":2,"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "done.staging");                   // never a model
        writeFile(managed / "done.staging" / "model.json", R"({"format":2,"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "nofp");                           // no fingerprint: a
        writeFile(managed / "nofp" / "model.json", R"({"format":2,"type":"sd15","capabilities":{}})");   // command-line import
        fs::create_directories(managed / "Model-v1.1");                     // a '.' of its own
        writeFile(managed / "Model-v1.1" / "model.json", R"({"format":2,"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "half-2.0");                       // did not end
        writeFile(managed / "half-2.0" / "model.json", R"({"format":2,"type":"sdxl"})");
        fs::create_directories(managed / "onnx_one");                       // an export of before the engine
        writeFile(managed / "onnx_one" / "model.json", R"({"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "odd");                            // unknown type
        writeFingerprint(managed / "odd", fingerprintOf(done)).orThrow();
        writeFile(managed / "odd" / "model.json", R"({"format":2,"type":"base","capabilities":{}})");
        const std::vector<FinishedExport> found = finishedExports(managed);
        CHECK(found.size() == 3);
        if (found.size() == 3) {
            CHECK(found[0].id == "Model-v1.1" && found[0].arch == "sdxl");
            CHECK(found[1].id == "done" && found[1].arch == "sdxl" && found[1].dir == doneDir);
            CHECK(found[2].id == "nofp" && found[2].arch == "sd15");
        }
        CHECK(finishedExports(managed / "no_such_dir").empty());
        // The family of one export, as the import registers it.
        CHECK(exportedArch(managed / "Model-v1.1") == "sdxl" && exportedArch(managed / "nofp") == "sd15");
        CHECK(exportedArch(managed / "odd").empty() && exportedArch(managed / "no_such_dir").empty());
        // What the rebuild leaves out can be named: a model's folder, not
        // `.old` / `.staging`, whatever other '.' the name has.
        {
            const std::vector<std::string> left = foldersLeftOut(managed);
            const auto has = [&](const char* id) { return std::find(left.begin(), left.end(), id) != left.end(); };
            CHECK(has("half-2.0") && has("odd") && has("onnx_one"));
            CHECK(!has("done") && !has("nofp") && !has("Model-v1.1") && !has("done.old") && !has("done.staging"));
            CHECK(std::is_sorted(left.begin(), left.end()));
        }
        CHECK(foldersLeftOut(managed / "no_such_dir").empty());
        for (const char* d : {"done", "done.old", "done.staging", "nofp", "Model-v1.1", "half-2.0", "onnx_one", "odd"})
            fs::remove_all(managed / d);
    }

    // A model imported before fingerprints existed keeps its id on re-import.
    const fs::path legacy = srcDir / "legacy.safetensors";
    writeFile(legacy, "LLL");
    fs::create_directories(managed / "legacy");
    writeFile(managed / "legacy" / "model.json", "{}");
    CHECK(plan(legacy).id == "legacy" && plan(legacy).mode == Mode::Reimport);

    // Unfinished export of unknown origin: start over — but never wipe a
    // directory the registry still lists.
    const fs::path orphan = srcDir / "orphan.safetensors";
    writeFile(orphan, "OO");
    fs::create_directories(managed / "orphan");
    writeFile(managed / "orphan" / "unet.onnx", "x");
    CHECK(plan(orphan).id == "orphan" && plan(orphan).mode == Mode::WipeAndFresh);
    CHECK(plan(orphan).wipeExportDir && !plan(orphan).staged() && !plan(orphan).resume);
    CHECK(plan(orphan, {"orphan"}).mode == Mode::Reimport);
    // A corrupt fingerprint file is "unknown origin", not a crash.
    writeFile(managed / "orphan" / kFingerprintFile, "{\"size\": \"x\"");
    CHECK(!readFingerprint(managed / "orphan"));
    CHECK(plan(orphan).mode == Mode::WipeAndFresh);

    // A suffixed directory without a matching fingerprint is never claimed:
    // "legacy_2" here could be a model imported from legacy_2.safetensors.
    const fs::path legacyB = srcDir / "other" / "legacy.safetensors";
    writeFile(legacyB, "another legacy");
    fs::create_directories(managed / "legacy");
    writeFingerprint(managed / "legacy", fingerprintOf(legacy)).orThrow();
    fs::create_directories(managed / "legacy_2");
    writeFile(managed / "legacy_2" / "model.json", "{}");
    CHECK(plan(legacyB).id == "legacy_3" && plan(legacyB).mode == Mode::Fresh);

    // An empty id would make the output directory the managed directory itself.
    {
        const Plan p = planImport(managed, fs::path(""), fa);
        CHECK(!p.id.empty() && p.outDir != managed);
    }

    // A ControlNet: its own folder, always through a staging directory, the
    // same name replaced (no `_2`), `_fp16` not part of the id.
    {
        const fs::path nets = tmp / "plan_controlnets";   // not created yet
        const fs::path cn   = srcDir / "control_v11p_sd15_canny_fp16.safetensors";
        const fs::path cnB  = srcDir / "other" / "control_v11p_sd15_canny.safetensors";
        writeFile(cn, "CCCC");
        writeFile(cnB, "another file, same ControlNet");
        const auto cplan = [&](const fs::path& src) {
            return planControlNetImport(nets, src, fingerprintOf(src));
        };
        const auto read = [](const fs::path& f) {
            std::ifstream in(f, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(in), {});
        };
        CHECK(controlNetId("control_v11p_sd15_canny_fp16") == "control_v11p_sd15_canny");
        CHECK(controlNetId("my edges") == "my_edges");
        CHECK(controlNetId("_fp16") == "_fp16" && controlNetId("") == "controlnet");

        Plan p = cplan(cn);
        CHECK(p.id == "control_v11p_sd15_canny" && p.mode == Mode::Fresh);
        CHECK(p.outDir == nets / "control_v11p_sd15_canny");
        CHECK(p.exportDir == nets / "control_v11p_sd15_canny.staging" && p.staged());
        CHECK(!p.resume && !p.wipeExportDir);

        // An export that stopped half-way: resumed for this file, emptied for another.
        fs::create_directories(p.exportDir);
        writeFingerprint(p.exportDir, fingerprintOf(cn)).orThrow();
        writeFile(p.exportDir / "controlnet.onnx", "NEW");
        CHECK(cplan(cn).resume && !cplan(cn).wipeExportDir);
        CHECK(!cplan(cnB).resume && cplan(cnB).wipeExportDir);
        CHECK(cplan(cnB).id == p.id);

        // The finished export is moved in; nothing is left of the staging.
        CHECK(installStaged(p.outDir, p.exportDir).done());
        CHECK(read(p.outDir / "controlnet.onnx") == "NEW" && !fs::exists(p.exportDir));

        // The same name again: the ControlNet is replaced, under the same id.
        p = cplan(cnB);
        CHECK(p.id == "control_v11p_sd15_canny" && p.mode == Mode::Reimport && p.staged());
        CHECK(!p.resume && !p.wipeExportDir);
        fs::create_directories(p.exportDir);
        writeFile(p.exportDir / "controlnet.onnx", "NEWER");
        CHECK(installStaged(p.outDir, p.exportDir).done());
        CHECK(read(p.outDir / "controlnet.onnx") == "NEWER");
        CHECK(!fs::exists(p.exportDir) && !fs::exists(nets / "control_v11p_sd15_canny.old"));
    }
}

// ── Subprocess: Windows command-line quoting ──────────────────────────────────
void testWindowsQuoting() {
    CHECK(windowsQuoteArg("abc") == R"("abc")");
    CHECK(windowsQuoteArg("a b") == R"("a b")");
    CHECK(windowsQuoteArg("") == R"("")");
    CHECK(windowsQuoteArg(R"(say "hi")") == R"("say \"hi\"")");
    // Backslashes inside a path are literal...
    CHECK(windowsQuoteArg(R"(C:\a\b.txt)") == R"("C:\a\b.txt")");
    // ...but a trailing one must be doubled, or it escapes the closing quote
    // and the argument swallows the next one.
    CHECK(windowsQuoteArg(R"(C:\models\)") == R"("C:\models\\")");
    CHECK(windowsQuoteArg(R"(a\\)") == R"("a\\\\")");
    // Backslashes right before a quote: doubled, plus one for the quote.
    CHECK(windowsQuoteArg(R"(a\"b)") == R"("a\\\"b")");
    CHECK(windowsQuoteArg(R"(\)") == R"("\\")");
    CHECK(windowsCommandLine({"py", R"(C:\dir\)", "x y"}) == R"("py" "C:\dir\\" "x y")");
    CHECK(windowsCommandLine({}).empty());
}

// ── Subprocess: whole-tree kill and cancellable runs ──────────────────────────
#ifndef _WIN32
void testSubprocessCancel() {
    using Clock = std::chrono::steady_clock;
    const auto secondsSince = [](Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    };

    // kill() must take down what the command started too. The background sleep
    // keeps the output pipe open: killing only `sh` would leave readLine()
    // blocked for the full 30 s.
    {
        Subprocess sub;
        CHECK(sub.start({"sh", "-c", "sleep 30 & echo started; wait"}));
        std::string line;
        CHECK(sub.readLine(line) && line == "started");
        const auto t0 = Clock::now();
        sub.kill();
        CHECK(!sub.readLine(line));
        CHECK(secondsSince(t0) < 5.0);
        CHECK(sub.wait() != 0);
    }
    // Lines out of a block read: several in one block, "\r\n", an empty line,
    // one longer than a block, and a last one with no newline at its end.
    {
        Subprocess sub;
        CHECK(sub.start({"sh", "-c",
                         "printf 'one\\ntwo\\r\\n\\n'; head -c 10000 /dev/zero | tr '\\0' 'x'; "
                         "printf '\\nlast'"}));
        std::vector<std::string> lines;
        for (std::string line; sub.readLine(line);) lines.push_back(line);
        CHECK(lines.size() == 5);
        if (lines.size() == 5) {
            CHECK(lines[0] == "one" && lines[1] == "two" && lines[2].empty());
            CHECK(lines[3] == std::string(10000, 'x') && lines[4] == "last");
        }
        std::string line;
        CHECK(!sub.readLine(line));
        CHECK(sub.wait() == 0);
    }
    // A line is given when it is written, not when a block is full.
    {
        Subprocess sub;
        CHECK(sub.start({"sh", "-c", "echo first; sleep 30"}));
        const auto t0 = Clock::now();
        std::string line;
        CHECK(sub.readLine(line) && line == "first");
        CHECK(secondsSince(t0) < 5.0);
        sub.terminateAndReap();
    }
    // kill() from another thread unblocks a readLine() in progress.
    {
        Subprocess sub;
        CHECK(sub.start({"sh", "-c", "sleep 30"}));
        const auto t0 = Clock::now();
        std::thread killer([&sub] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            sub.kill();
        });
        std::string line;
        CHECK(!sub.readLine(line));
        killer.join();
        CHECK(secondsSince(t0) < 5.0);
    }

    // runToCompletion: output, exit code, and the process handed to the owner
    // before it starts and withdrawn once it has ended.
    {
        std::vector<std::string> lines;
        int registered = 0, unregistered = 0;
        RunControl control;
        control.onProcess = [&](const std::shared_ptr<Subprocess>& p) { ++(p ? registered : unregistered); };
        const int code = runToCompletion({"sh", "-c", "echo a; echo b; exit 3"},
                                         [&](const std::string& l) { lines.push_back(l); }, control);
        CHECK(code == 3 && registered == 1 && unregistered == 1);
        CHECK((lines == std::vector<std::string>{"a", "b"}));
        CHECK(runToCompletion({"/no/such/command_xyz"}, nullptr) != 0);
    }
    // Cancel while a silent command runs (pip downloading prints nothing): the
    // owner kills the registered process, as ModelImporter::cancel() does.
    {
        std::atomic<bool> cancel{false};
        std::mutex m;
        std::shared_ptr<Subprocess> active;
        RunControl control;
        control.cancel    = &cancel;
        control.onProcess = [&](const std::shared_ptr<Subprocess>& p) {
            std::lock_guard lk(m);
            active = p;
            if (p && cancel) p->kill();
        };
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            cancel = true;
            std::lock_guard lk(m);
            if (active) active->kill();
        });
        const auto t0 = Clock::now();
        const int code = runToCompletion({"sh", "-c", "sleep 30 & sleep 30"}, nullptr, control);
        canceller.join();
        CHECK(code == kRunCancelled);
        CHECK(secondsSince(t0) < 5.0);
        CHECK(!active);

        // Already cancelled: nothing is started at all.
        bool ran = false;
        CHECK(runToCompletion({"sh", "-c", "echo ran"},
                              [&](const std::string&) { ran = true; }, control) == kRunCancelled);
        CHECK(!ran);
    }
}

#endif

// ── Python environment: the two states and the pip commands between them ──────
void testPythonEnvPlan() {
    using namespace pyenv;
    using Commands = std::vector<std::vector<std::string>>;

    CHECK(stateId(State::Light) == "light" && stateId(State::Cuda) == "cuda");
    CHECK(stateFromId("cuda") == State::Cuda && stateFromId("light") == State::Light);
    CHECK(!stateFromId("CUDA") && !stateFromId(""));
    CHECK(torchCudaIndexUrl() == "https://download.pytorch.org/whl/cu132");

    // The versions come from the pins file, whatever stands around the lines.
    const auto pins = parsePins("# torch==9.9.9 in a comment\r\ntorch==2.15.0\r\ndiffusers==0.43.0\n"
                                "  onnxruntime == 1.32.0   # CPU\nonnxruntime-gpu==7.0\nonnx==1.23.2\n");
    CHECK(pins && pins->torch == "2.15.0" && pins->onnxruntime == "1.32.0" && pins->torchvision.empty());
    // A torchvision pinned beside torch is read too; without one, none.
    const auto vision = parsePins("torch==2.15.0\ntorchvision==0.29.2\nonnxruntime==1.32.0\n");
    CHECK(vision && vision->torchvision == "0.29.2");
    CHECK(!parsePins("torch==2.15.0\n"));                           // no onnxruntime line
    CHECK(!parsePins("torch>=2.15.0\nonnxruntime==1.32.0\n"));      // not an exact pin
    CHECK(!parsePins("torch==2.15.0 ; python_version < '3.13'\nonnxruntime==1.32.0\n"));
    CHECK(!parsePins(""));

    // The sentinel: one line (before the switch) is light.
    const auto old = parseSentinel("requirements-fnv1a:abc\n");
    CHECK(old && old->signature == "requirements-fnv1a:abc" && old->installed == State::Light);
    const auto cuda = parseSentinel(sentinelText("sig", State::Cuda));
    CHECK(cuda && cuda->signature == "sig" && cuda->installed == State::Cuda);
    const auto light = parseSentinel(sentinelText("sig", State::Light));
    CHECK(light && light->installed == State::Light);
    CHECK(parseSentinel("sig\r\nstate:cuda\r\n")->installed == State::Cuda);
    CHECK(!parseSentinel("") && !parseSentinel("\nstate:cuda\n"));
    CHECK(!parseSentinel("sig\nstate:other\n") && !parseSentinel("sig\ncuda\n"));

    // The signature is of the pins alone: comments, empty lines, spaces and
    // line ends do not count; a version, a package more or the order do.
    const std::string_view reqA = "# why\ntorch==2.15.0\n\nonnxruntime==1.32.0\n";
    const std::string_view reqB = "# another reason, on two\r\n# lines\r\ntorch == 2.15.0   # the CPU one\r\nonnxruntime==1.32.0";
    CHECK(pinsSignature(reqA).starts_with("pins-fnv1a:") && pinsSignature(reqA) == pinsSignature(reqB));
    CHECK(pinsSignature(reqA) != pinsSignature("torch==2.15.1\nonnxruntime==1.32.0\n"));
    CHECK(pinsSignature(reqA) != pinsSignature("torch==2.15.0\nonnxruntime==1.32.0\nonnx==1.23.2\n"));
    CHECK(pinsSignature(reqA) != pinsSignature("onnxruntime==1.32.0\ntorch==2.15.0\n"));
    CHECK(pinsSignature("pkg==1#2\n") != pinsSignature("pkg==1\n"));   // no blank before it: not a comment
    // The form of before: the empty text's is the hash's starting value.
    CHECK(wholeFileSignature("") == "requirements-fnv1a:cbf29ce484222325");
    CHECK(wholeFileSignature(reqA) != wholeFileSignature(reqB));
    // A sentinel of before holds while the file is the one it was made from.
    CHECK(signatureCurrent(pinsSignature(reqB), reqA));
    CHECK(signatureCurrent(wholeFileSignature(reqA), reqA) && !signatureCurrent(wholeFileSignature(reqB), reqA));
    CHECK(!signatureCurrent("sig", reqA) && !signatureCurrent("", reqA));

    // The packages are the computer's: the CUDA ones on Windows with an NVIDIA
    // card, the light ones anywhere else.
    CHECK(stateOf(true, true) == State::Cuda && stateOf(false, true) == State::Light);
    CHECK(stateOf(true, false) == State::Light && stateOf(false, false) == State::Light);
    CHECK(stateOf(true) == (kWindows ? State::Cuda : State::Light));
    // The CUDA ones stay wanted for as long as the environment holds them: a
    // card that one start does not detect takes nothing away.
    CHECK(wantedFor(State::Light, std::nullopt) == State::Light && wantedFor(State::Light, State::Light) == State::Light);
    CHECK(wantedFor(State::Cuda, std::nullopt) == State::Cuda && wantedFor(State::Cuda, State::Light) == State::Cuda);
    CHECK(wantedFor(State::Light, State::Cuda) == State::Cuda && wantedFor(State::Cuda, State::Cuda) == State::Cuda);
    // What a training runs on: on Windows the CUDA packages; elsewhere the
    // light ones hold the CUDA torch.
    CHECK(forTheCard(State::Cuda, true) && !forTheCard(State::Light, true));
    CHECK(forTheCard(State::Light, false) && forTheCard(State::Cuda, false));

    const Pins        p{"2.15.0", "1.32.0", {}};
    const std::string req = "scripts/requirements_import.txt";
    const std::string cons = "scripts/constraints_import.txt";
    const std::vector<std::string> plain{"install", "-r", req, "-c", cons};
    const std::vector<std::string> clean{"uninstall", "-y", "torch", "onnxruntime", "onnxruntime-gpu"};
    const Commands swap{{"uninstall", "-y", "torch", "onnxruntime"},
                        {"install", "torch==2.15.0", "--index-url", "https://download.pytorch.org/whl/cu132"},
                        {"install", "onnxruntime-gpu==1.32.0", "-c", cons}};
    // The constraints hold every install from PyPI and pip itself; the install
    // of torch from its CUDA index (swap[1]) does not take them.
    CHECK(pipSelfCommand(cons) == (std::vector<std::string>{"install", "--upgrade", "pip", "-c", cons}));
    CHECK(pipSelfCommand("") == (std::vector<std::string>{"install", "--upgrade", "pip"}));
    {
        // Without a constraints file: the commands of before it existed.
        const Situation first{State::Cuda, std::nullopt, false, false};
        const Commands bare = pipCommands(first, p, req, "");
        CHECK(bare == (Commands{{"uninstall", "-y", "onnxruntime-gpu"},
                                {"install", "-r", req},
                                {"uninstall", "-y", "torch", "onnxruntime"},
                                swap[1],
                                {"install", "onnxruntime-gpu==1.32.0"}}));
    }
    {
        // A pinned torchvision goes wherever torch goes, in the same commands:
        // it is built for one build of torch, and the CUDA index has the pair.
        const Pins withVision{"2.15.0", "1.32.0", "0.29.2"};
        const Commands first = pipCommands(Situation{State::Cuda, std::nullopt, false, false}, withVision, req, cons);
        CHECK(first == (Commands{{"uninstall", "-y", "onnxruntime-gpu"},
                                 plain,
                                 {"uninstall", "-y", "torch", "torchvision", "onnxruntime"},
                                 {"install", "torch==2.15.0", "torchvision==0.29.2", "--index-url",
                                  "https://download.pytorch.org/whl/cu132"},
                                 swap[2]}));
        const Commands back = pipCommands(Situation{State::Light, State::Cuda, true, false}, withVision, req, cons);
        CHECK(back == (Commands{{"uninstall", "-y", "torch", "torchvision", "onnxruntime", "onnxruntime-gpu"}, plain}));
    }
    const auto plan = [&](State wanted, std::optional<State> installed, bool pinsCurrent, bool unfinished) {
        const Situation s{wanted, installed, pinsCurrent, unfinished};
        const Commands commands = pipCommands(s, p, req, cons);
        CHECK(commands.empty() == upToDate(s));
        return commands;
    };
    const auto after = [&](Commands first) {
        first.insert(first.end(), swap.begin(), swap.end());
        return first;
    };
    const Commands fullCuda = after({{"uninstall", "-y", "onnxruntime-gpu"}, plain});

    // Nothing to do: the sentinel says the wanted state, from these pins.
    CHECK(plan(State::Light, State::Light, true, false).empty());
    CHECK(plan(State::Light, State::Light, true, true).empty());
    CHECK(plan(State::Cuda, State::Cuda, true, true).empty());

    // Light, a first setup or changed pins: the one command.
    CHECK(plan(State::Light, std::nullopt, false, false) == Commands{plain});   // first setup
    CHECK(plan(State::Light, State::Light, false, false) == Commands{plain});   // changed pins
    CHECK(!swapsPackages(Commands{plain}));

    // To the CUDA state from a light one of these pins: the swap alone.
    CHECK(plan(State::Cuda, State::Light, true, true) == swap);
    CHECK(swapsPackages(swap));
    // First setup asked in the CUDA state, changed pins in either state, a swap
    // that did not finish: onnxruntime-gpu out, the plain install, the swap.
    CHECK(plan(State::Cuda, std::nullopt, false, true) == fullCuda);
    CHECK(plan(State::Cuda, State::Light, false, true) == fullCuda);
    CHECK(plan(State::Cuda, State::Cuda, false, true) == fullCuda);

    // Light over the CUDA packages, which wantedFor never asks: the three
    // packages out, then the plain install.
    CHECK(plan(State::Light, State::Cuda, true, false) == (Commands{clean, plain}));
    CHECK(plan(State::Light, State::Cuda, false, false) == (Commands{clean, plain}));
    // Light after a setup that did not finish: the packages may be of either state.
    CHECK(plan(State::Light, std::nullopt, false, true) == (Commands{clean, plain}));

    // The checks before the first uninstall: the installs of the setup as dry
    // runs that ask the index, whatever is installed or in pip's cache.
    const auto dry = [](std::vector<std::string> command) {
        command.insert(command.end(), {"--dry-run", "--ignore-installed", "--no-cache-dir"});
        return command;
    };
    const auto checksOf = [&](State wanted, std::optional<State> installed, bool pinsCurrent) {
        const Situation s{wanted, installed, pinsCurrent, true};
        return checkCommands(s, pipCommands(s, p, req, cons));
    };
    CHECK(checksOf(State::Cuda, State::Light, true) == (Commands{dry(swap[1]), dry(swap[2])}));
    CHECK(checksOf(State::Light, State::Cuda, true) == Commands{dry(plain)});
    CHECK(checksOf(State::Cuda, State::Cuda, false) == (Commands{dry(plain), dry(swap[1]), dry(swap[2])}));
    // Nothing is uninstalled, or nothing is known to work: no check.
    CHECK(checksOf(State::Light, State::Light, false).empty());
    CHECK(checksOf(State::Light, State::Light, true).empty());
    CHECK(checksOf(State::Cuda, std::nullopt, false).empty());
    CHECK(checksOf(State::Light, std::nullopt, false).empty());

    // What pip leaves behind: a name that starts with `~`, and nothing else.
    CHECK(isPipLeftover("~orch") && isPipLeftover("~-rch") && isPipLeftover("~orch-2.15.0.dist-info"));
    CHECK(!isPipLeftover("torch") && !isPipLeftover("~") && !isPipLeftover("") && !isPipLeftover("a~b"));
    CHECK(!isPipLeftover(".~orch") && !isPipLeftover("_distutils_hack"));
}

// ── Python venv readiness ─────────────────────────────────────────────────────
// A venv outlives the Python it was built from; the sentinel alone must not make
// it "ready". Stand-in interpreters (shell scripts / links) keep this headless.
#ifndef _WIN32
void testPythonEnvReady(const fs::path& tmp) {
    const fs::path base = tmp / "pyenv";
    const fs::path bin  = base / "python_env" / "bin";
    const fs::path py   = bin / "python3";
    const fs::path req  = base / "requirements.txt";
    fs::create_directories(bin);
    { std::ofstream(req) << "torch>=2.0.0\n"; }
    // On a computer without a card, and on one with it.
    const PythonEnvManager env(base, req, pyenv::State::Light);
    const PythonEnvManager card(base, req, pyenv::State::Cuda);
    CHECK(env.pythonPath() == py);

    // The system Pythons a venv is built from: the same on every platform.
    CHECK(PythonEnvManager::supportedVersion(3, 11) && PythonEnvManager::supportedVersion(3, 12));
    CHECK(!PythonEnvManager::supportedVersion(3, 10) && !PythonEnvManager::supportedVersion(3, 13));
    CHECK(!PythonEnvManager::supportedVersion(2, 7) && !PythonEnvManager::supportedVersion(4, 11));

    const auto fakePython = [&](const char* body) {
        std::error_code ec;
        fs::remove(py, ec);
        { std::ofstream(py) << "#!/bin/sh\n" << body << "\n"; }
        fs::permissions(py, fs::perms::owner_all);
    };
    const auto sentinel = [&](const std::string& firstLine) {
        std::ofstream(base / "python_env" / ".setup_complete") << firstLine << "\n";
    };

    fakePython("exit 0");
    CHECK(!env.isReady());                       // never set up: no sentinel
    sentinel("requirements-fnv1a:0");
    CHECK(!env.isReady());                       // set up for other requirements
    sentinel(env.requirementsSignature());
    CHECK(env.isReady());                        // healthy

    // The packages are the computer's, and a sentinel of one line says light.
    CHECK(env.wantedState() == pyenv::State::Light && env.installedState() == pyenv::State::Light);
    CHECK(card.wantedState() == pyenv::State::Cuda && !card.isReady());   // light installed, a card: CUDA is due
    // The choice an earlier version kept in the folder is read by nothing.
    { std::ofstream(base / "python_env" / ".state") << "cuda\n"; }
    CHECK(env.wantedState() == pyenv::State::Light && env.isReady());
    sentinel(env.requirementsSignature() + "\nstate:cuda");
    CHECK(card.isReady() && card.installedState() == pyenv::State::Cuda);
    // The CUDA packages, the card not detected: they stay, nothing is due.
    CHECK(env.wantedState() == pyenv::State::Cuda && env.isReady());
    sentinel("requirements-fnv1a:0\nstate:cuda");
    CHECK(!card.isReady() && !env.isReady());    // cuda, from other requirements
    sentinel(env.requirementsSignature() + "\nstate:light");
    CHECK(env.isReady() && !card.isReady());
    CHECK(!env.situation().unfinished);
    fs::remove(base / "python_env" / ".setup_complete");
    CHECK(!env.isReady() && !env.installedState());   // a swap removed the sentinel
    CHECK(!env.situation().unfinished);          // no pyvenv.cfg: no environment yet
    { std::ofstream(base / "python_env" / "pyvenv.cfg") << ""; }
    CHECK(env.situation().unfinished);           // an environment, and nothing says what it holds
    sentinel(env.requirementsSignature());
    CHECK(env.isReady());

    fakePython("exit 1");
    CHECK(!env.isReady());                       // starts, but packages not visible
    fs::remove(py);
    CHECK(!env.isReady());                       // interpreter gone
    fs::create_symlink(base / "no_such_python", py);
    CHECK(!env.isReady());                       // dangling link (base Python removed)
    fs::remove(py);
    { std::ofstream(py) << "not an executable"; }
    CHECK(!env.isReady());                       // present but cannot be started
}

#endif

#ifndef _WIN32
// ── Python environment setup: the commands that run, the files it leaves ──────
// A stand-in system Python on PATH makes the venv (a folder with pyvenv.cfg and
// a stand-in interpreter that writes each pip command to a file).
void testPythonEnvSetup(const fs::path& tmp) {
    const fs::path base    = tmp / "pyenv_setup";
    const fs::path fakeBin = base / "fakebin";
    const fs::path venv    = base / "python_env";
    const fs::path req     = base / "requirements.txt";
    const fs::path calls   = base / "pip_calls.txt";
    const fs::path failOn  = base / "fail_on.txt";
    fs::create_directories(fakeBin);
    { std::ofstream(req) << "torch==2.15.0\nonnxruntime==1.32.0\n"; }
    {
        // The venv's interpreter: answers the probes, records pip, and fails on
        // the command that fail_on.txt names.
        std::ofstream(base / "venv_python")
            << "#!/bin/sh\n"
            << "[ \"$1\" = \"-c\" ] && exit 0\n"
            << "shift 2\n"
            << "echo \"$*\" >> '" << calls.string() << "'\n"
            << "if [ -f '" << failOn.string() << "' ] && grep -qxF \"$*\" '" << failOn.string() << "'; then exit 1; fi\n"
            << "exit 0\n";
        // The system Python: its version, and `-m venv [--clear] DIR`.
        std::ofstream(fakeBin / "python3")
            << "#!/bin/sh\n"
            << "[ \"$1\" = \"--version\" ] && { echo 'Python 3.12.3'; exit 0; }\n"
            << "for last; do :; done\n"
            << "[ \"$3\" = \"--clear\" ] && rm -rf \"$last\"\n"
            << "mkdir -p \"$last/bin\" && : > \"$last/pyvenv.cfg\"\n"
            << "cp '" << (base / "venv_python").string() << "' \"$last/bin/python3\"\n"
            << "chmod +x \"$last/bin/python3\"\n";
    }
    fs::permissions(fakeBin / "python3", fs::perms::owner_all);
    const std::string oldPath = ::getenv("PATH") ? ::getenv("PATH") : "";
    ::setenv("PATH", (fakeBin.string() + ":" + oldPath).c_str(), 1);

    // The same environment on a computer without a card, and on one with it.
    PythonEnvManager env(base, req, pyenv::State::Light);
    PythonEnvManager card(base, req, pyenv::State::Cuda);
    const std::string sig = env.requirementsSignature();
    const auto pipCalls = [&] {
        std::vector<std::string> lines;
        std::ifstream f(calls);
        for (std::string line; std::getline(f, line);)
            if (line != "install --upgrade pip") lines.push_back(line);
        f.close();
        fs::remove(calls);
        return lines;
    };
    const auto sentinelText = [&] {
        std::ifstream f(venv / ".setup_complete");
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    };
    using Lines = std::vector<std::string>;
    const std::string plain = "install -r " + req.string();
    const Lines swap{"uninstall -y torch onnxruntime",
                     "install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132",
                     "install onnxruntime-gpu==1.32.0"};
    // The check of an install, run before the first uninstall.
    const auto dry = [](const std::string& install) {
        return install + " --dry-run --ignore-installed --no-cache-dir";
    };
    const auto joined = [](Lines first, const Lines& then) {
        first.insert(first.end(), then.begin(), then.end());
        return first;
    };

    // First setup, no card: the one command, a light sentinel.
    CHECK(env.setup(nullptr));
    CHECK(pipCalls() == Lines{plain});
    CHECK(sentinelText() == sig + "\nstate:light\n");
    CHECK(env.isReady() && env.installedState() == pyenv::State::Light);
    CHECK(env.setup(nullptr) && pipCalls().empty());          // ready: nothing runs

    // The same environment with a card: the CUDA packages are due, the swap alone.
    CHECK(!card.isReady());
    CHECK(card.setup(nullptr));
    CHECK(pipCalls() == joined({dry(swap[1]), dry(swap[2])}, swap));
    CHECK(sentinelText() == sig + "\nstate:cuda\n" && card.isReady());
    // The card not detected at a later start: nothing is due, nothing goes back.
    CHECK(env.isReady() && env.setup(nullptr) && pipCalls().empty());

    // The pins file changes, and pip cannot get the packages (QA pass 28): the
    // check fails, nothing is uninstalled, the packages are those of before.
    { std::ofstream(req) << "torch==2.16.0\nonnxruntime==1.33.0\n"; }
    const Lines changed{"uninstall -y onnxruntime-gpu", plain, "uninstall -y torch onnxruntime",
                        "install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132",
                        "install onnxruntime-gpu==1.33.0"};
    CHECK(!card.isReady());
    { std::ofstream(failOn) << dry(plain) << "\n"; }
    {
        std::vector<std::string> log;
        CHECK(!card.setup([&](const std::string& l) { log.push_back(l); }));
        CHECK(pipCalls() == Lines{dry(plain)});
        CHECK(std::count(log.begin(), log.end(),
                         "ERROR:Nothing was changed: pip could not get the packages (see python_env_setup.log).") == 1);
    }
    CHECK(sentinelText() == sig + "\nstate:cuda\n" && card.installedState() == pyenv::State::Cuda);

    // An install that fails after its check passed: no sentinel is left, and
    // the next setup starts again.
    { std::ofstream(failOn) << plain << "\n"; }
    // What pip left behind (QA pass 29) is there meanwhile, with things that
    // only look like it: a file, a link to a folder, a folder one level down.
    const fs::path site    = venv / "lib" / "python3.12" / "site-packages";
    const fs::path outside = base / "outside";
    fs::create_directories(site / "~orch" / "nn");
    fs::create_directories(site / "~-rch-2.15.0.dist-info");
    fs::create_directories(site / "torch" / "~inner");
    fs::create_directories(outside);
    { std::ofstream(site / "~orch" / "nn" / "functional.py") << "x"; }
    { std::ofstream(site / "torch" / "__init__.py") << "x"; }
    { std::ofstream(site / "~file.txt") << "x"; }
    { std::ofstream(outside / "kept.txt") << "x"; }
    fs::create_directory_symlink(outside, site / "~link");
    CHECK(!card.setup(nullptr));
    CHECK(pipCalls() == (Lines{dry(plain), dry(changed[3]), dry(changed[4]), changed[0], plain}));
    CHECK(!fs::exists(venv / ".setup_complete") && !card.isReady() && !card.installedState());
    CHECK(card.situation().unfinished);
    // A setup that failed deletes nothing: pip may not be done with its copy.
    CHECK(fs::exists(site / "~orch" / "nn" / "functional.py"));
    fs::remove(failOn);
    // The next one: nothing is known to work, so no check; every command again.
    CHECK(card.setup(nullptr));
    CHECK(pipCalls() == changed);
    CHECK(sentinelText() == card.requirementsSignature() + "\nstate:cuda\n" && card.isReady());
    // The setup ended well: the two folders pip left are gone, the rest stays.
    CHECK(!fs::exists(site / "~orch") && !fs::exists(site / "~-rch-2.15.0.dist-info"));
    CHECK(fs::exists(site / "torch" / "__init__.py") && fs::exists(site / "torch" / "~inner"));
    CHECK(fs::exists(site / "~file.txt"));
    CHECK(fs::is_symlink(site / "~link") && fs::exists(outside / "kept.txt"));
    CHECK(card.removePipLeftovers().empty());
    // Without pyvenv.cfg the folder is no environment: nothing is looked at.
    fs::create_directories(site / "~orch");
    fs::rename(venv / "pyvenv.cfg", venv / "pyvenv.cfg.away");
    CHECK(card.removePipLeftovers().empty() && fs::exists(site / "~orch"));
    fs::rename(venv / "pyvenv.cfg.away", venv / "pyvenv.cfg");
    CHECK(card.removePipLeftovers() == Lines{"~orch"} && !fs::exists(site / "~orch"));

    // The CUDA packages without exact pins: refused before anything is touched.
    { std::ofstream(req) << "torch>=2.16.0\nonnxruntime==1.33.0\n"; }
    CHECK(!card.setup(nullptr) && pipCalls().empty());
    CHECK(fs::exists(venv / ".setup_complete"));
    { std::ofstream(req) << "torch==2.16.0\nonnxruntime==1.33.0\n"; }
    CHECK(card.isReady());

    // A broken environment is rebuilt from an empty folder, and the setup is
    // a first one, of the computer's packages.
    { std::ofstream(venv / "bin" / "python3") << "not an executable"; }
    CHECK(!card.isReady());
    CHECK(card.setup(nullptr));
    CHECK(pipCalls() == changed);
    CHECK(card.isReady() && card.installedState() == pyenv::State::Cuda);
    // ...the light ones where no card is detected: what was installed went
    // with the folder.
    { std::ofstream(venv / "bin" / "python3") << "not an executable"; }
    CHECK(env.setup(nullptr));
    CHECK(pipCalls() == Lines{plain});
    CHECK(env.isReady() && env.installedState() == pyenv::State::Light);

    // A setup that did not finish, no card: the packages may be of either
    // kind, so the three are taken out first. That is no broken environment.
    fs::remove(venv / ".setup_complete");
    std::vector<std::string> log;
    CHECK(env.setup([&](const std::string& l) { log.push_back(l); }));
    CHECK(pipCalls() == (Lines{"uninstall -y torch onnxruntime onnxruntime-gpu", plain}));
    CHECK(std::none_of(log.begin(), log.end(),
                       [](const std::string& l) { return l.find("broken") != std::string::npos; }));
    CHECK(env.wantedState() == pyenv::State::Light && env.isReady());
    // No folder at all: a first setup.
    fs::remove_all(venv);
    CHECK(env.setup(nullptr) && pipCalls() == Lines{plain});

    ::setenv("PATH", oldPath.c_str(), 1);
    fs::remove(base / "python_env_setup.log");
}

// ── Running a command: folder, launch report ──────────────────────────────────
void testRunToCompletion(const fs::path& tmp) {
    const fs::path dir = tmp / "run_dir";
    fs::create_directories(dir);
    std::vector<std::string> lines;
    const auto collect = [&](const std::string& l) { lines.push_back(l); };

    RunReport report;
    CHECK(runToCompletion({"sh", "-c", "pwd; exit 3"}, collect, {}, dir, &report) == 3);
    CHECK(report.started && report.launchError == 0);
    CHECK(lines.size() == 1 && fs::equivalent(lines[0], dir));
    // A process that itself ends on -1 (255 for the shell) is not a launch failure.
    CHECK(runToCompletion({"sh", "-c", "exit 255"}, nullptr, {}, {}, &report) == 255 && report.started);
    // Nothing to run: not started, and the report says so.
    CHECK(runToCompletion({}, nullptr, {}, {}, &report) == kRunLaunchFailed && !report.started);
    // Arguments reach the command as they are (they are prepared before the fork).
    lines.clear();
    CHECK(runToCompletion({"sh", "-c", "printf '%s|%s\\n' \"$1\" \"$2\"", "sh", "a b", "c'd"}, collect) == 0);
    CHECK(lines == std::vector<std::string>({"a b|c'd"}));
    // Every child has PYTHONUTF8=1 on top of the app's environment, and its own children too.
    lines.clear();
    CHECK(runToCompletion({"sh", "-c", "echo \"$PYTHONUTF8|${HOME:+home}\"; sh -c 'echo \"$PYTHONUTF8\"'"}, collect) == 0);
    CHECK(lines == std::vector<std::string>({std::getenv("HOME") ? "1|home" : "1|", "1"}));
}

// ── Importer: a cancel during the export waits for the process ────────────────
// A stand-in venv (a shell script as its Python) keeps this headless: asked for
// `-c ...` it answers the readiness probes, asked for the export script it
// writes its pid and stays.
void testImporterCancel(const fs::path& tmp) {
    using State = ModelImporter::State;
    const fs::path dir     = tmp / "importer_cancel";
    const fs::path scripts = dir / "scripts";
    const fs::path bin     = dir / "venv" / "python_env" / "bin";
    const fs::path pidFile = dir / "export.pid";
    fs::create_directories(scripts);
    fs::create_directories(bin);
    fs::create_directories(dir / "models");
    { std::ofstream(scripts / "requirements_import.txt") << "torch\n"; }
    { std::ofstream(scripts / "import_model.py") << "# stand-in\n"; }
    {
        std::ofstream(bin / "python3")
            << "#!/bin/sh\n"
            << "[ \"$1\" = \"-c\" ] && exit 0\n"
            << "echo $$ > '" << pidFile.string() << "'\n"
            << "echo 'PROGRESS:exporting_sd15'\n"
            // The hard case: it goes on printing (the old loop left on the
            // first line read after a cancel, without waiting) and ignores the
            // polite signal (a plain wait would never end).
            << "trap '' TERM\n"
            << "while :; do echo working; sleep 0.02; done\n";
    }
    fs::permissions(bin / "python3", fs::perms::owner_all);
    {
        const PythonEnvManager env(dir / "venv", scripts / "requirements_import.txt");
        std::ofstream(dir / "venv" / "python_env" / ".setup_complete")
            << env.requirementsSignature() << "\n";
        CHECK(env.isReady());
    }

    const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
    const fs::path ckpt = dir / "to_cancel.safetensors";
    writeSafetensors(ckpt, R"({"model.diffusion_model.input_blocks.0.0.weight")" + t
                           + R"(,"model.diffusion_model.out.2.weight")" + t
                           + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t + "}",
                     "xx");

    ModelImporter importer(scripts, dir / "models", dir / "venv");
    importer.start(ckpt, "auto");
    for (int i = 0; i < 500 && !fs::exists(pidFile); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the pid is written
    long pid = 0;
    { std::ifstream(pidFile) >> pid; }
    CHECK(pid > 0 && importer.getState() == State::Exporting);

    const auto t0 = std::chrono::steady_clock::now();
    importer.cancel();
    for (int i = 0; i < 1000 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(importer.getState() == State::Cancelled);
    CHECK(importer.getStoppedPhase() == State::Exporting);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
    // The state says Cancelled only once the process has ended and been waited
    // for: no such pid any more (it used to stay, as a zombie, until the next
    // import), and the export folder no longer changes.
    if (pid > 0) CHECK(::kill(static_cast<pid_t>(pid), 0) != 0);
    CHECK(fs::exists(dir / "models" / "to_cancel" / "import_source.json"));

    // The same file again at once: a resume of that folder, cancelled the same way.
    fs::remove(pidFile);
    importer.reset();
    importer.start(ckpt, "auto");
    for (int i = 0; i < 500 && !fs::exists(pidFile); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(fs::exists(pidFile));
    importer.cancel();
    for (int i = 0; i < 1000 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(importer.getState() == State::Cancelled);

    // While the Python packages are being changed (Settings) an import waits:
    // nothing of it runs, and it goes on when the environment is given back.
    fs::remove(pidFile);
    importer.reset();
    {
        std::optional<PythonEnvUse> change = PythonEnvUse::tryAcquire();
        CHECK(change && change->held());
        importer.start(ckpt, "auto");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(importer.getState() == State::SettingUpPython && !fs::exists(pidFile));
        CHECK(importer.getStatusMsg().find("Waiting for the Python packages") != std::string::npos);
    }
    for (int i = 0; i < 500 && !fs::exists(pidFile); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(fs::exists(pidFile));
    // The import has the environment now: a change is refused.
    CHECK(!PythonEnvUse::tryAcquire());
    importer.cancel();
    for (int i = 0; i < 1000 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(importer.getState() == State::Cancelled);
    // ...and gives it back when it ends.
    CHECK(PythonEnvUse::tryAcquire().has_value());

    // A cancel while waiting ends the import, which never had the environment.
    fs::remove(pidFile);
    importer.reset();
    {
        std::optional<PythonEnvUse> change = PythonEnvUse::tryAcquire();
        importer.start(ckpt, "auto");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        importer.cancel();
        for (int i = 0; i < 500 && importer.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(importer.getState() == State::Cancelled && !fs::exists(pidFile));
        CHECK(change && change->held());
    }
}

// ── The change of the environment's state asked from the window ───────────────
// Stand-in Pythons as in testPythonEnvSetup; the venv's one stays on the torch
// install while hang.txt is there.
void testPythonEnvSwitch(const fs::path& tmp) {
    using S = PythonEnvSwitch::State;
    const fs::path base    = tmp / "pyenv_switch";
    const fs::path fakeBin = base / "fakebin";
    const fs::path venv    = base / "python_env";
    const fs::path req     = base / "requirements.txt";
    const fs::path calls   = base / "pip_calls.txt";
    const fs::path hang    = base / "hang.txt";
    const fs::path noNetwork = base / "no_network.txt";
    fs::create_directories(fakeBin);
    { std::ofstream(req) << "torch==2.15.0\nonnxruntime==1.32.0\n"; }
    {
        std::ofstream(base / "venv_python")
            << "#!/bin/sh\n"
            << "[ \"$1\" = \"-c\" ] && exit 0\n"
            << "shift 2\n"
            << "echo \"$*\" >> '" << calls.string() << "'\n"
            // The checks before the first uninstall: silent, and they pass
            // unless no_network is there.
            << "case \"$*\" in *--dry-run*) [ -f '" << noNetwork.string() << "' ] && exit 1; exit 0;; esac\n"
            << "echo \"pip says: $1 $2\"\n"
            << "case \"$*\" in *index-url*) while [ -f '" << hang.string() << "' ]; do sleep 0.02; done;; esac\n"
            << "[ \"$2\" = \"onnxruntime-gpu==0\" ] && exit 1\n"
            << "exit 0\n";
        std::ofstream(fakeBin / "python3")
            << "#!/bin/sh\n"
            << "[ \"$1\" = \"--version\" ] && { echo 'Python 3.12.3'; exit 0; }\n"
            << "for last; do :; done\n"
            << "mkdir -p \"$last/bin\" && : > \"$last/pyvenv.cfg\"\n"
            << "cp '" << (base / "venv_python").string() << "' \"$last/bin/python3\"\n"
            << "chmod +x \"$last/bin/python3\"\n";
    }
    fs::permissions(fakeBin / "python3", fs::perms::owner_all);
    const std::string oldPath = ::getenv("PATH") ? ::getenv("PATH") : "";
    ::setenv("PATH", (fakeBin.string() + ":" + oldPath).c_str(), 1);

    const auto wait = [](const PythonEnvSwitch& sw) {
        for (int i = 0; i < 1000 && sw.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return sw.state();
    };
    const auto pipCalls = [&] {
        std::vector<std::string> lines;
        std::ifstream f(calls);
        for (std::string line; std::getline(f, line);)
            if (line != "install --upgrade pip") lines.push_back(line);
        f.close();
        fs::remove(calls);
        return lines;
    };
    // A computer with a card: its packages are the CUDA ones.
    const PythonEnvManager env(base, req, pyenv::State::Cuda);
    {
        PythonEnvSwitch sw(base, req, pyenv::State::Cuda);
        CHECK(sw.state() == S::Idle && !sw.isRunning());
        sw.refresh();
        CHECK(!sw.situation().installed && !sw.situation().unfinished && sw.situation().wanted == pyenv::State::Cuda);

        // From nothing: the whole setup, then what the files say.
        CHECK(sw.start());
        CHECK(wait(sw) == S::Done);
        CHECK(pipCalls().size() == 5);
        CHECK(sw.situation().installed == pyenv::State::Cuda && pyenv::upToDate(sw.situation()));
        CHECK(env.isReady());
        CHECK(PythonEnvUse::tryAcquire().has_value());          // the environment was given back

        // Other pins, and the install stopped on the way: pip is killed, and
        // no sentinel says the environment is whole.
        { std::ofstream(req) << "torch==2.16.0\nonnxruntime==1.32.0\n"; }
        { std::ofstream(hang) << "x"; }
        CHECK(sw.start());
        for (int i = 0; i < 500 && sw.lastLine() != "pip says: install torch==2.16.0"; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(sw.isRunning() && sw.lastLine() == "pip says: install torch==2.16.0");
        CHECK(!sw.start() && sw.isRunning());   // one install at a time
        const auto t0 = std::chrono::steady_clock::now();
        sw.cancel();
        CHECK(wait(sw) == S::Cancelled && sw.lastLine() == "Cancelled.");
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
        CHECK(!fs::exists(venv / ".setup_complete"));
        CHECK(!sw.situation().installed && sw.situation().unfinished);
        fs::remove(hang);
        pipCalls();

        // An import has the environment: refused, nothing run.
        {
            std::optional<PythonEnvUse> import = PythonEnvUse::tryAcquire();
            CHECK(!sw.start() && sw.state() == S::Refused);
            CHECK(sw.lastLine().find("An import is running") != std::string::npos);
            CHECK(pipCalls().empty());
        }

        // Started again, it finishes.
        CHECK(sw.start());
        CHECK(wait(sw) == S::Done && env.isReady() && env.installedState() == pyenv::State::Cuda);

        // Other pins again, and pip cannot get the packages (QA pass 28):
        // Failed with the reason, nothing uninstalled, the packages of before.
        pipCalls();
        { std::ofstream(req) << "torch==2.17.0\nonnxruntime==1.32.0\n"; }
        { std::ofstream(noNetwork) << "x"; }
        CHECK(sw.start());
        CHECK(wait(sw) == S::Failed);
        CHECK(sw.lastLine() == "Nothing was changed: pip could not get the packages (see python_env_setup.log).");
        CHECK(pipCalls().size() == 1);
        CHECK(sw.situation().installed == pyenv::State::Cuda && !sw.situation().pinsCurrent);
        CHECK(fs::exists(venv / ".setup_complete"));
        fs::remove(noNetwork);

        // A command that fails: Failed, with the error line.
        { std::ofstream(req) << "torch==2.17.0\nonnxruntime==0\n"; }
        CHECK(sw.start());
        CHECK(wait(sw) == S::Failed);
        CHECK(sw.lastLine() == "Package installation failed (see python_env_setup.log).");
        CHECK(!sw.situation().installed);

        // Destroyed while an install runs: it is cancelled and waited for.
        { std::ofstream(req) << "torch==2.15.0\nonnxruntime==1.32.0\n"; }
        { std::ofstream(hang) << "x"; }
        CHECK(sw.start());
        for (int i = 0; i < 500 && sw.lastLine() != "pip says: install torch==2.15.0"; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(PythonEnvUse::tryAcquire().has_value());
    fs::remove(hang);
    ::setenv("PATH", oldPath.c_str(), 1);
}

#endif

// ── The Settings row of the Python packages ───────────────────────────────────
void testPythonEnvRow() {
    using namespace pyenv;
    using S = PythonEnvSwitch::State;
    const Situation light{State::Light, State::Light, true, false};
    const Situation cuda{State::Cuda, State::Cuda, true, false};
    const Situation fresh{};
    const Situation freshCard{State::Cuda, std::nullopt, false, false};
    const Situation unfinished{State::Cuda, std::nullopt, false, true};
    const Situation lightWithCard{State::Cuda, State::Light, true, false};
    const Situation otherPins{State::Light, State::Light, false, false};

    // The packages are the app's: a status line, no button.
    PackagesRow row = packagesRow(S::Idle, "", light);
    CHECK(row.text == "installed" && row.note.empty() && row.button.empty() && row.action == RowAction::None);
    row = packagesRow(S::Done, "Python environment ready (cuda state).", cuda);
    CHECK(row.text == "installed, with CUDA for the graphics card" && row.note.empty() && row.button.empty());

    // An install that runs: pip's last line and Cancel, whatever else is true.
    row = packagesRow(S::Running, "Downloading torch (2108.4 MB)", light);
    CHECK(row.text == "installing..." && row.note == "Downloading torch (2108.4 MB)");
    CHECK(row.button == "Cancel" && row.action == RowAction::Cancel);

    // Never set up: the first import installs them, or the button; a card's
    // download is said.
    row = packagesRow(S::Idle, "", fresh);
    CHECK(row.text == "not installed yet" && row.note == "The first import installs them.");
    CHECK(row.button == "Install" && row.action == RowAction::Install);
    row = packagesRow(S::Idle, "", freshCard);
    CHECK(row.note.find("The first import installs them.") == 0 && row.note.find("2.1 GB to download") != std::string::npos);

    // Stopped on the way, or failed: what happened, and the button again.
    row = packagesRow(S::Cancelled, "Cancelled.", unfinished);
    CHECK(row.text == "install not finished" && row.note == "Cancelled. The next import finishes it.");
    CHECK(row.button == "Install" && row.action == RowAction::Install);
    CHECK(packagesRow(S::Idle, "", unfinished).note == "The next import finishes it.");

    // Other versions than the app's, or the light packages where a card is.
    row = packagesRow(S::Idle, "", otherPins);
    CHECK(row.text == "to update" && row.note == "The next import updates them.");
    CHECK(row.button == "Update" && row.action == RowAction::Install);
    row = packagesRow(S::Idle, "", lightWithCard);
    CHECK(row.text == "to update" && row.note.find("2.1 GB to download") != std::string::npos && row.button == "Update");
    row = packagesRow(S::Failed, "Nothing was changed: pip could not get the packages.", otherPins);
    CHECK(row.text == "to update" && row.note == "Nothing was changed: pip could not get the packages.");

    // Refused during an import: the packages are whole, the reason is shown.
    row = packagesRow(S::Refused, "An import is running: it installs the packages itself.", cuda);
    CHECK(row.text.find("installed") == 0 && row.note.find("An import is running") == 0 && row.button.empty());
}

// ── Imported-model registry ───────────────────────────────────────────────────
// ── Importer end states: a failure names the phase it stopped in ──────────────
void testImporterEndState(const fs::path& tmp) {
    using State = ModelImporter::State;
    const fs::path dir = tmp / "importer_end_state";
    fs::create_directories(dir / "models");

    ModelImporter importer(dir / "scripts", dir / "models", dir / "venv");
    CHECK(importer.getState() == State::Idle);
    CHECK(importer.getStoppedPhase() == State::Idle);

    // Not a safetensors file: the run fails while analyzing, before any Python.
    const fs::path bogus = dir / "bogus.safetensors";
    { std::ofstream(bogus) << "not a safetensors file"; }
    importer.start(bogus);
    for (int i = 0; i < 500 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

    CHECK(!importer.isRunning());
    CHECK(importer.getState() == State::Failed);
    // The dialog marks this step; it used to guess "Export ONNX" for any failure.
    CHECK(importer.getStoppedPhase() == State::Analyzing);
    CHECK(!importer.getStatusMsg().empty());
    CHECK(importer.getExportLogPath().empty());

    // reset() gives a clean Idle importer, ready for another file.
    importer.reset();
    CHECK(importer.getState() == State::Idle);
    CHECK(importer.getStoppedPhase() == State::Idle);
    CHECK(importer.getStatusMsg().empty());

    // A checkpoint whose export is finished on disk and not registered: Done at
    // once, with the id and the folder to register, and no Python (there is no
    // scripts folder here: an export would fail).
    {
        const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
        const fs::path ckpt = dir / "kept model.safetensors";
        writeSafetensors(ckpt, R"({"model.diffusion_model.input_blocks.0.0.weight")" + t
                               + R"(,"model.diffusion_model.out.2.weight")" + t
                               + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t + "}",
                         "xx");
        const fs::path out = dir / "models" / "kept_model";
        fs::create_directories(out);
        import_plan::writeFingerprint(out, import_plan::fingerprintOf(ckpt)).orThrow();
        { std::ofstream(out / "model.json") << R"({"format":2,"type":"sd15","capabilities":{}})"; }

        // (The registered case is a re-import, which starts the Python setup:
        // covered by the plan's own test, not run here.)
        importer.start(ckpt, "auto");
        for (int i = 0; i < 500 && importer.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(importer.getState() == State::Done);
        CHECK(importer.getModelId() == "kept_model" && importer.getOutputDir() == out);
        CHECK(importer.getStatusMsg().find("already converted") != std::string::npos);
        CHECK(std::string(importer.getInspectionResult().archArg()) == "sd15");
        CHECK(!fs::exists(dir / "venv"));                 // no Python environment was touched
        // Done means in the model list: the import added it, with the export's
        // own family and folder.
        {
            const ImportedModelRegistry registry(dir / "models" / "registry.json");
            CHECK(registry.list().size() == 1);
            if (registry.list().size() == 1) {
                const ImportedModel& m = registry.list()[0];
                CHECK(m.id == "kept_model" && m.name == "kept_model" && m.arch == "sd15");
                CHECK(fs::equivalent(m.onnxPath, out));
            }
        }
        importer.reset();

        // The list cannot be written: Failed, said, and the export is kept for
        // the same file imported again.
        const fs::path ckpt2 = dir / "second.safetensors";
        fs::copy_file(ckpt, ckpt2);
        const fs::path out2 = dir / "models" / "second";
        fs::create_directories(out2);
        import_plan::writeFingerprint(out2, import_plan::fingerprintOf(ckpt2)).orThrow();
        { std::ofstream(out2 / "model.json") << R"({"format":2,"type":"sdxl","capabilities":{}})"; }
        const auto writable = fs::status(dir / "models").permissions();
        fs::permissions(dir / "models", fs::perms::owner_read | fs::perms::owner_exec);
        importer.start(ckpt2, "auto");
        for (int i = 0; i < 500 && importer.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        fs::permissions(dir / "models", writable);
        CHECK(importer.getState() == State::Failed);
        CHECK(importer.getStatusMsg().find("could not be added to the model list") != std::string::npos);
        CHECK(importer.getStatusMsg().find("Import the same file again") != std::string::npos);
        CHECK(fs::exists(out2 / "model.json"));
        CHECK(!ImportedModelRegistry(dir / "models" / "registry.json").exists("second"));
        importer.reset();
        // ...which then adds it.
        importer.start(ckpt2, "auto");
        for (int i = 0; i < 500 && importer.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(importer.getState() == State::Done);
        {
            const ImportedModelRegistry registry(dir / "models" / "registry.json");
            CHECK(registry.exists("second") && registry.exists("kept_model"));
            for (const ImportedModel& m : registry.list())
                if (m.id == "second") CHECK(m.arch == "sdxl");
        }
        importer.reset();
    }
}

void testRegistry(const fs::path& tmp) {
    const fs::path regPath = tmp / "registry.json";
    const fs::path good    = tmp / "good_model";
    fs::create_directories(good);
    { std::ofstream(good / "model.json")
          << R"({"format":2,"capabilities":{"lora_compatible":false,"hires_capable":true}})"; }
    // Two of before the engine: an ONNX export, and a folder with no model.json.
    const fs::path onnxModel = tmp / "onnx_model";
    fs::create_directories(onnxModel);
    { std::ofstream(onnxModel / "model.json") << R"({"type":"sdxl","capabilities":{"hires_capable":true}})"; }
    fs::create_directories(tmp / "bare_model");

    nlohmann::json j;
    j["models"] = nlohmann::json::array({
        {{"id", 5}, {"name", nullptr}},                                              // malformed
        {{"id", "onnx"}, {"name", "Onnx one"}, {"arch", "sdxl"}, {"onnxPath", onnxModel.string()}},
        {{"id", "bare"}, {"arch", "sd15"}, {"onnxPath", (tmp / "bare_model").string()}},
        {{"id", "gone"}, {"name", "Gone"}, {"arch", "sdxl"}, {"onnxPath", (tmp / "gone").string()}},
        {{"id", "good"}, {"name", "Good"}, {"arch", "sd15"}, {"onnxPath", good.string()}},
        {{"id", "good"}, {"name", "Dup"},  {"arch", "sd15"}, {"onnxPath", good.string()}},
    });
    { std::ofstream(regPath) << j.dump(); }

    {
        ImportedModelRegistry reg(regPath);
        // The malformed entry in front must not hide the valid one after it.
        CHECK(reg.list().size() == 1);
        CHECK(reg.exists("good") && !reg.exists("gone"));
        // The model whose folder is missing is reported, not just dropped. The
        // malformed entry and the duplicate are not "missing models".
        CHECK(reg.missing().size() == 1);
        if (reg.missing().size() == 1) {
            const auto& m = reg.missing()[0];
            CHECK(m.id == "gone" && m.name == "Gone" && m.path == tmp / "gone");
        }
        if (!reg.list().empty()) {
            const auto& c = reg.list()[0].capabilities;
            CHECK(!c.loraCompatible && c.hiresCapable && !c.pixelHiresCapable);
            CHECK(c.vaeEncoderAvailable);    // as model.json says (absent: true); no file is looked for
        }
        // The models of before the engine: not listed, not missing, said apart,
        // never forgotten (their folders are there).
        CHECK(!reg.exists("onnx") && !reg.exists("bare") && reg.outdated().size() == 2);
        if (reg.outdated().size() == 2) {
            CHECK(reg.outdated()[0].id == "onnx" && reg.outdated()[0].name == "Onnx one"
                  && reg.outdated()[0].path == onnxModel);
            CHECK(reg.outdated()[1].id == "bare" && reg.outdated()[1].name == "bare");
        }
        CHECK(!reg.forget("onnx"));

        // Adding a model must not erase the entry whose directory is merely missing.
        const fs::path second = tmp / "second_model";
        engineFolder(second, "sdxl");
        ImportedModel m;
        m.id = "second"; m.name = "Second"; m.arch = "sdxl"; m.onnxPath = second;
        reg.add(m);
    }
    {
        const auto saved = nlohmann::json::parse(std::ifstream(regPath));
        bool hasGone = false, hasOnnx = false;
        for (const auto& e : saved["models"]) {
            if (e.contains("id") && e["id"].is_string() && e["id"] == "gone") hasGone = true;
            if (e.contains("id") && e["id"].is_string() && e["id"] == "onnx") hasOnnx = true;
        }
        CHECK(hasGone && hasOnnx);   // an add() keeps both in the file

        engineFolder(tmp / "gone", "sdxl");            // the share comes back
        ImportedModelRegistry reg(regPath);
        CHECK(reg.exists("gone") && reg.exists("good") && reg.exists("second"));
        CHECK(reg.missing().empty() && reg.outdated().size() == 2);
        // Its file imported again: the folder is the engine's, the entry
        // written over, and it is a model of the list under the same id.
        { std::ofstream(onnxModel / "model.json") << R"({"format":2,"type":"sdxl","capabilities":{}})"; }
        ImportedModel again;
        again.id = "onnx"; again.name = "onnx"; again.arch = "sdxl"; again.onnxPath = onnxModel;
        reg.add(again);
        CHECK(reg.exists("onnx") && reg.outdated().size() == 1 && reg.outdated()[0].id == "bare");
        const ImportedModelRegistry reread(regPath);
        CHECK(reread.exists("onnx") && reread.outdated().size() == 1);
        int onnxEntries = 0;
        const auto savedAgain = nlohmann::json::parse(std::ifstream(regPath));
        for (const auto& e : savedAgain["models"])
            if (e.contains("id") && e["id"].is_string() && e["id"] == "onnx") ++onnxEntries;
        CHECK(onnxEntries == 1);
    }

    // Paths under the registry directory are stored relative to it, so the
    // whole folder can move (other drive letter, other mount point, other OS).
    {
        const auto saved = nlohmann::json::parse(std::ifstream(regPath));
        for (const auto& e : saved["models"])
            if (e.contains("id") && e["id"].is_string() && e["id"] == "second")
                CHECK(e["onnxPath"] == "second_model");

        const fs::path moved = tmp / "moved";
        fs::create_directories(moved);
        fs::copy(tmp / "second_model", moved / "second_model", fs::copy_options::recursive);
        fs::copy(tmp / "good_model",   moved / "good_model",   fs::copy_options::recursive);

        // Legacy registry: absolute paths written elsewhere (here: a Windows
        // drive path and a stale POSIX path) fall back to the sibling directory.
        nlohmann::json legacy;
        legacy["models"] = nlohmann::json::array({
            {{"id", "second"}, {"name", "Second"}, {"arch", "sdxl"}, {"onnxPath", "second_model"}},
            {{"id", "good"},   {"name", "Good"},   {"arch", "sd15"},
             {"onnxPath", "C:\\old\\place\\models\\imported\\good_model"}},
            {{"id", "lost"},   {"name", "Lost"},   {"arch", "sd15"}, {"onnxPath", "/nowhere/else/lost_model/"}},
        });
        { std::ofstream(moved / "registry.json") << legacy.dump(); }

        ImportedModelRegistry reg(moved / "registry.json");
        CHECK(reg.exists("second") && reg.exists("good") && !reg.exists("lost"));
        for (const auto& m : reg.list()) {
            CHECK(fs::is_directory(m.onnxPath));
            CHECK(fs::equivalent(m.onnxPath.parent_path(), moved));
        }

        // A model outside the registry directory keeps its absolute path.
        const fs::path outside = tmp / "outside_model";
        engineFolder(outside);
        ImportedModel m;
        m.id = "outside"; m.name = "Outside"; m.arch = "sd15"; m.onnxPath = outside;
        reg.add(m);
        const auto saved2 = nlohmann::json::parse(std::ifstream(moved / "registry.json"));
        bool sawOutside = false, sawLost = false;
        for (const auto& e : saved2["models"]) {
            if (e["id"] == "outside") { sawOutside = true; CHECK(fs::path(e["onnxPath"].get<std::string>()).is_absolute()); }
            if (e["id"] == "good")    CHECK(e["onnxPath"] == "good_model");   // migrated on save
            if (e["id"] == "lost")    sawLost = true;                          // still preserved
        }
        CHECK(sawOutside && sawLost);
    }

    // Garbage / truncated registry: empty list, no throw, and the file is kept
    // as `.corrupt`: the next add() writes a registry with one model over it.
    const fs::path corrupt = tmp / "registry.json.corrupt";
    const std::string truncated = R"({"models": [ {"id": "x", )";
    { std::ofstream(regPath) << truncated; }
    CHECK(!throws([&] {
        ImportedModelRegistry reg(regPath);
        CHECK(reg.list().empty() && reg.unreadable());
        CHECK(slurp(corrupt) == truncated);
        ImportedModel m;
        m.id = "good"; m.name = "Good"; m.arch = "sd15"; m.onnxPath = good;
        reg.add(m);
    }));
    CHECK(slurp(corrupt) == truncated);
    {
        ImportedModelRegistry reg(regPath);            // what add() wrote reads back
        CHECK(reg.exists("good") && !reg.unreadable());
    }
    { std::ofstream(regPath) << R"([1, 2, 3])"; }
    CHECK(!throws([&] {
        ImportedModelRegistry reg(regPath);
        CHECK(reg.list().empty() && reg.unreadable());
    }));
    // The copy of the repair before is not replaced (QA pass 17, I4).
    CHECK(slurp(corrupt) == truncated);
    CHECK(slurp(corrupt.string() + ".2") == "[1, 2, 3]");
    // No file at all is a first start: nothing unreadable, nothing kept.
    fs::remove(regPath);
    fs::remove(corrupt);
    {
        ImportedModelRegistry reg(regPath);
        CHECK(reg.list().empty() && !reg.unreadable() && !fs::exists(corrupt));
    }

    // Two instances of the app, each with its own copy of the list: a model
    // registered by one is still there after the other registers one.
    {
        const fs::path shared = tmp / "shared_registry";
        engineFolder(shared / "one");
        engineFolder(shared / "two");
        engineFolder(shared / "three");
        const auto model = [&](const std::string& id) {
            ImportedModel m;
            m.id = id; m.name = id; m.arch = "sd15"; m.onnxPath = shared / id;
            return m;
        };
        ImportedModelRegistry a(shared / "registry.json");
        ImportedModelRegistry b(shared / "registry.json");
        a.add(model("one"));
        b.add(model("two"));
        CHECK(b.exists("one") && b.exists("two"));
        a.add(model("three"));
        CHECK(a.list().size() == 3);
        CHECK(ImportedModelRegistry(shared / "registry.json").list().size() == 3);
        // The file damaged meanwhile: what is in memory is saved, not an empty list.
        { std::ofstream(shared / "registry.json") << "{ cut"; }
        a.add(model("one"));
        CHECK(ImportedModelRegistry(shared / "registry.json").list().size() == 3);
    }

    // A lost registry is rebuilt from the finished exports next to it: the
    // folders an import made and ended, under their folder name.
    {
        const fs::path lost = tmp / "lost_registry";
        const auto exported = [&](const std::string& id, const std::string& modelJson) {
            fs::create_directories(lost / id);
            import_plan::writeFingerprint(lost / id, {4, 1, "x.safetensors", {}}).orThrow();
            std::ofstream(lost / id / "model.json") << modelJson;
        };
        exported("xl_one",   R"({"format":2,"type":"sdxl","capabilities":{"lora_compatible":false}})");
        exported("sd_two",   R"({"format":2,"type":"sd15","capabilities":{}})");
        exported("halfway",  R"({"format":2,"type":"sd15"})");      // the import did not end
        exported("of_before", R"({"type":"sd15","capabilities":{}})");   // an ONNX export: not listed again
        // Imported from the command line: no fingerprint, a '.' in its name.
        fs::create_directories(lost / "cli-v1.1");
        std::ofstream(lost / "cli-v1.1" / "model.json") << R"({"format":2,"type":"sdxl","capabilities":{}})";
        { std::ofstream(lost / "registry.json") << "{ cut"; }

        ImportedModelRegistry reg(lost / "registry.json");
        CHECK(reg.unreadable() && reg.list().empty());
        CHECK(reg.rebuildFromFolders() == std::vector<std::string>({"cli-v1.1", "sd_two", "xl_one"}));
        CHECK(reg.exists("xl_one") && reg.exists("sd_two") && reg.exists("cli-v1.1") && !reg.exists("halfway"));
        CHECK(!reg.exists("of_before") && reg.outdated().empty());
        for (const auto& m : reg.list()) {
            CHECK(m.arch == (m.id == "sd_two" ? "sd15" : "sdxl") && m.name == m.id);
            CHECK(!m.importedAt.empty() && m.capabilities.loraCompatible == (m.id != "xl_one"));
        }
        CHECK(slurp(lost / "registry.json.corrupt") == "{ cut");
        // It was saved, with relative paths, and a second call finds nothing new.
        ImportedModelRegistry again(lost / "registry.json");
        CHECK(!again.unreadable() && again.list().size() == 3 && again.exists("cli-v1.1"));
        CHECK(again.rebuildFromFolders().empty());
        const auto saved = nlohmann::json::parse(std::ifstream(lost / "registry.json"));
        for (const auto& e : saved["models"]) CHECK(e["onnxPath"] == e["id"]);
    }
}

// ── The start of a process: what earlier imports left, the lost model list ────
// (model_store::repairAtStart, run by the window and by the commands that read
// the list.)
void testModelStoreRepair(const fs::path& tmp) {
    const fs::path managed = tmp / "store_repair";
    const fs::path cnets   = tmp / "store_repair_cn";
    fs::create_directories(managed);
    fs::create_directories(cnets);
    const auto finished = [](const fs::path& dir, const char* type) {
        fs::create_directories(dir);
        std::ofstream(dir / "model.json") << R"({"format":2,"type":")" << type << R"(","capabilities":{}})";
    };
    finished(managed / "alpha", "sd15");
    // A replacement that died between its two renames: the model is only in
    // `beta.old` (a folder an import made: it has its record), and comes back.
    finished(managed / "beta.old", "sdxl");
    {
        const fs::path src = tmp / "store_repair_src.safetensors";
        std::ofstream(src) << "x";
        import_plan::writeFingerprint(managed / "beta.old", import_plan::fingerprintOf(src)).orThrow();
    }
    // What a cancelled re-import left: removed.
    fs::create_directories(managed / "alpha.staging");
    import_plan::writeFingerprint(managed / "alpha.staging", import_plan::fingerprintOf(managed / "alpha" / "model.json")).orThrow();
    fs::create_directories(cnets / "canny.staging");
    import_plan::writeFingerprint(cnets / "canny.staging", import_plan::fingerprintOf(managed / "alpha" / "model.json")).orThrow();
    // An export that did not end: not registered.
    fs::create_directories(managed / "half");
    { std::ofstream(managed / "half" / "model.json") << R"({"type":"sd15"})"; }

    // After a stopped import command: the staging folders go, nothing else is
    // touched (no registry is made, an unfinished new model stays for the resume).
    {
        const fs::path m = tmp / "store_stop", c = tmp / "store_stop_cn";
        finished(m / "alpha", "sd15");
        fs::create_directories(m / "alpha.staging");
        import_plan::writeFingerprint(m / "alpha.staging", import_plan::fingerprintOf(m / "alpha" / "model.json")).orThrow();
        fs::create_directories(c / "canny.staging");
        import_plan::writeFingerprint(c / "canny.staging", import_plan::fingerprintOf(m / "alpha" / "model.json")).orThrow();
        fs::create_directories(m / "half");
        { std::ofstream(m / "half" / "model.json") << R"({"type":"sd15"})"; }
        model_store::removeUnfinishedImports(m, c);
        CHECK(!fs::exists(m / "alpha.staging") && !fs::exists(c / "canny.staging"));
        CHECK(fs::exists(m / "alpha" / "model.json") && fs::exists(m / "half" / "model.json"));
        CHECK(!fs::exists(m / "registry.json"));
    }

    // While an import runs (its lock held, here or in another process),
    // nothing it may own is touched: not the staging folders, not `<id>.old`.
    {
        const fs::path m = tmp / "store_busy", c = tmp / "store_busy_cn";
        finished(m / "alpha", "sd15");
        finished(m / "gamma.old", "sd15");
        import_plan::writeFingerprint(m / "gamma.old", import_plan::fingerprintOf(m / "alpha" / "model.json")).orThrow();
        fs::create_directories(m / "alpha.staging");
        import_plan::writeFingerprint(m / "alpha.staging", import_plan::fingerprintOf(m / "alpha" / "model.json")).orThrow();
        fs::create_directories(c / "canny.staging");
        import_plan::writeFingerprint(c / "canny.staging", import_plan::fingerprintOf(m / "alpha" / "model.json")).orThrow();
        const auto untouched = [&] {
            return fs::exists(m / "alpha.staging") && fs::exists(c / "canny.staging") && fs::exists(m / "gamma.old")
                && !fs::exists(m / "gamma");
        };
        {
            const platform::ExclusiveLock importing = model_store::importLock(m);
            CHECK(importing.taken());
            model_store::removeUnfinishedImports(m, c);
            CHECK(untouched());
            model_store::repairAtStart(m, c);
            CHECK(untouched());
        }
        // The lock file is no model, and the cleanup let its own lock go.
        CHECK(fs::exists(m / ".import.lock"));
        model_store::removeUnfinishedImports(m, c);
        CHECK(!fs::exists(m / "alpha.staging") && !fs::exists(c / "canny.staging"));
        CHECK(fs::exists(m / "gamma" / "model.json") && !fs::exists(m / "gamma.old"));
        CHECK(model_store::importLock(m).taken());
    }

    // No registry: the finished exports are registered again.
    model_store::repairAtStart(managed, cnets);
    CHECK(fs::exists(managed / "beta" / "model.json") && !fs::exists(managed / "beta.old"));
    CHECK(!fs::exists(managed / "alpha.staging") && !fs::exists(cnets / "canny.staging"));
    {
        const ImportedModelRegistry registry(managed / "registry.json");
        CHECK(registry.list().size() == 2);
        CHECK(registry.exists("alpha") && registry.exists("beta") && !registry.exists("half"));
        for (const ImportedModel& m : registry.list())
            CHECK((m.id == "alpha" && m.arch == "sd15") || (m.id == "beta" && m.arch == "sdxl"));
    }

    // A registry that is there and readable is left as it is: a model removed
    // from it by hand is not put back.
    {
        nlohmann::json j;
        j["models"] = nlohmann::json::array(
            {{{"id", "alpha"}, {"name", "Alpha"}, {"arch", "sd15"}, {"onnxPath", (managed / "alpha").string()}}});
        std::ofstream(managed / "registry.json") << j.dump();
    }
    model_store::repairAtStart(managed, cnets);
    {
        const ImportedModelRegistry registry(managed / "registry.json");
        CHECK(registry.list().size() == 1 && registry.exists("alpha") && !registry.exists("beta"));
    }

    // A registry that cannot be read: kept as `.corrupt`, and rebuilt.
    { std::ofstream(managed / "registry.json") << "not json"; }
    model_store::repairAtStart(managed, cnets);
    {
        const ImportedModelRegistry registry(managed / "registry.json");
        CHECK(!registry.unreadable() && registry.exists("alpha") && registry.exists("beta"));
        CHECK(fs::exists(managed / "registry.json.corrupt"));
    }
}

void testImportView() {
    using import_view::Facts;
    using import_view::Mark;
    using State = ModelImporter::State;
    const auto marks = [](const Facts& f) {
        std::vector<Mark> out;
        for (const import_view::Step& s : import_view::steps(f)) out.push_back(s.mark);
        return out;
    };

    // Before a run: three steps waiting (a model is converted, each part
    // checked as it is saved); four for a ControlNet (exported, then validated).
    Facts idle;
    CHECK(marks(idle) == std::vector<Mark>(3, Mark::Waiting));
    CHECK(import_view::steps(idle).back().name == "Convert");
    Facts net;
    net.controlNet = true;
    CHECK(import_view::steps(net).size() == 4 && import_view::steps(net).back().name == "Validate the files");
    CHECK(import_view::steps(net)[2].name == "Export");

    // Running: those before done, the one it is in lit, the export's step said.
    Facts exporting;
    exporting.state       = State::Exporting;
    exporting.exportStep  = 3;
    exporting.exportTotal = 4;
    exporting.exportName  = "UNet";
    CHECK((marks(exporting) == std::vector<Mark>{Mark::Done, Mark::Done, Mark::Now}));
    CHECK(import_view::steps(exporting)[2].detail == "UNet 3 of 4");
    CHECK(import_view::runningLine(exporting) == "Convert, UNet 3 of 4");
    exporting.exportTotal = 0;
    CHECK(import_view::steps(exporting)[2].detail.empty() && import_view::runningLine(exporting) == "Convert");
    exporting.controlNet = true;
    CHECK(import_view::runningLine(exporting) == "Export");
    CHECK((marks(exporting) == std::vector<Mark>{Mark::Done, Mark::Done, Mark::Now, Mark::Waiting}));
    Facts python;
    python.state = State::SettingUpPython;
    CHECK(import_view::runningLine(python) == "Set up Python" && import_view::endTitle(python).empty());

    // Done: all done; the end says where it is.
    Facts done;
    done.state = State::Done;
    CHECK(marks(done) == std::vector<Mark>(3, Mark::Done));
    CHECK(import_view::endTitle(done) == "Imported: it is in the model list" && import_view::runningLine(done).empty());
    done.controlNet = true;
    CHECK(marks(done) == std::vector<Mark>(4, Mark::Done) && import_view::endTitle(done) == "Imported: it is in the guides");

    // Failed or cancelled: the step it stopped in is marked, not guessed.
    Facts failed;
    failed.state   = State::Failed;
    failed.stopped = State::Exporting;
    CHECK((marks(failed) == std::vector<Mark>{Mark::Done, Mark::Done, Mark::Failed}));
    failed.controlNet = true;
    failed.stopped    = State::Validating;
    CHECK((marks(failed) == std::vector<Mark>{Mark::Done, Mark::Done, Mark::Done, Mark::Failed}));
    CHECK(import_view::endTitle(failed) == "The import failed");
    Facts cancelled;
    cancelled.state   = State::Cancelled;
    cancelled.stopped = State::SettingUpPython;
    CHECK((marks(cancelled) == std::vector<Mark>{Mark::Done, Mark::Cancelled, Mark::Waiting}));
    CHECK(import_view::endTitle(cancelled) == "Stopped.");   // before the export: nothing to resume
    // During the export: what the next import of the file does (QA pass 44).
    cancelled.stopped = State::Exporting;
    cancelled.leaves  = ModelImporter::Leaves::Resumed;
    CHECK(import_view::endTitle(cancelled) == "Stopped. Importing the same file again resumes.");
    cancelled.leaves   = ModelImporter::Leaves::StartsOver;
    CHECK(import_view::endTitle(cancelled) == "Stopped. Importing the file again starts over.");
    cancelled.replaces = true;
    CHECK(import_view::endTitle(cancelled)
          == "Stopped. The model is kept as it was; importing the file again starts over.");
    // Refused before any phase (another import holds the lock): the first step.
    Facts refused;
    refused.state = State::Failed;
    CHECK(marks(refused)[0] == Mark::Failed);

    // Stopped in a phase the list does not show (a model has no "Validate the
    // files"): marked on its last step, never shown as all done.
    Facts late;
    late.state   = State::Failed;
    late.stopped = State::Validating;
    CHECK((marks(late) == std::vector<Mark>{Mark::Done, Mark::Done, Mark::Failed}));

    // What a file is, and why it is not imported here.
    SafetensorsInfo xl;
    xl.valid = true; xl.modelType = SafetensorsInfo::ModelType::Checkpoint;
    xl.architecture = SafetensorsInfo::Architecture::SDXL; xl.dtype = "F16";
    CHECK(import_view::whatItIs(xl) == "SDXL \xc2\xb7 F16" && import_view::whyNotFile(true, xl).empty());
    SafetensorsInfo cn = xl;
    cn.modelType = SafetensorsInfo::ModelType::ControlNet; cn.architecture = SafetensorsInfo::Architecture::SD15;
    CHECK(import_view::whatItIs(cn) == "ControlNet \xc2\xb7 SD 1.5 \xc2\xb7 F16" && import_view::whyNotFile(true, cn).empty());
    SafetensorsInfo unknown = xl;
    unknown.architecture = SafetensorsInfo::Architecture::Unknown;
    CHECK(import_view::whatItIs(unknown).empty() && import_view::whyNotFile(true, unknown).empty());
    SafetensorsInfo lora = xl;
    lora.modelType = SafetensorsInfo::ModelType::LoRA;
    CHECK(import_view::isLora(lora) && import_view::whatItIs(lora) == "LoRA");
    CHECK(import_view::whyNotFile(true, lora) == "A LoRA is not imported: put it in the LoRA folder.");
    SafetensorsInfo broken;
    broken.error = "header too short";
    CHECK(import_view::whyNotFile(true, broken) == "This file cannot be read as a model: header too short.");
    CHECK(!import_view::isLora(broken) && import_view::whatItIs(broken).empty());
    CHECK(import_view::whyNotFile(false, SafetensorsInfo{}) == "Choose a .safetensors file first.");
}
