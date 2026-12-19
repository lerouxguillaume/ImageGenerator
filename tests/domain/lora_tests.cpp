#include "TestSupport.hpp"

#include "lora/LoraCatalog.hpp"
#include "lora/LoraPicks.hpp"
#include "import/ModelImporter.hpp"
#include "sd/core/SdLoraMatch.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// ── Safetensors loader (untrusted input) ──────────────────────────────────────
void testSafetensors(const fs::path& tmp) {
    const fs::path f = tmp / "t.safetensors";
    const std::string four(16, '\0');   // 4 × f32

    writeSafetensors(f, R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})", four);
    const auto ok = sd::loadSafetensors(f.string());
    CHECK(ok.ok() && ok.value().size() == 1 && ok.value().begin()->second.data.size() == 4);

    auto bad = [&](const std::string& header, const std::string& data, uint64_t forced = UINT64_MAX) {
        writeSafetensors(f, header, data, forced);
        const auto loaded = sd::loadSafetensors(f.string());
        return !loaded.ok() && loaded.failure().kind == failure::Kind::Input;
    };
    CHECK(bad("{}", "", uint64_t{1} << 62));                                             // absurd header length
    CHECK(bad("{}", "", 5000));                                                          // header longer than file
    CHECK(bad("{}", "", sd::kSafetensorsMaxHeaderBytes + 1));                            // over the shared limit
    CHECK(bad("not json at all", ""));
    CHECK(bad(R"([1,2,3])", ""));                                                        // not an object
    CHECK(bad(R"({"w":{"shape":[2,2],"data_offsets":[0,16]}})", four));                  // no dtype
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0]}})", four));       // 1 offset
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[16,0]}})", four));    // reversed
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,4096]}})", four));  // past EOF
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,15]}})", four));    // not a multiple of 4
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[4,4],"data_offsets":[0,16]}})", four));    // shape != data
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[-1,4],"data_offsets":[0,16]}})", four));   // negative dim
    CHECK(!sd::loadSafetensors((tmp / "missing.safetensors").string()).ok());

    // A value of the wrong JSON type is the same malformed entry, and every
    // error names the file.
    const auto message = [&](const std::string& header, const std::string& data) {
        writeSafetensors(f, header, data);
        const auto loaded = sd::loadSafetensors(f.string());
        return loaded.ok() ? std::string() : loaded.failure().userText;
    };
    for (const char* header : {
             R"({"w":{"dtype":7,"shape":[2,2],"data_offsets":[0,16]}})",
             R"({"w":{"dtype":"F32","shape":"2x2","data_offsets":[0,16]}})",
             R"({"w":{"dtype":"F32","shape":[2,"2"],"data_offsets":[0,16]}})",
             R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,-16]}})",
             R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":{"a":0}}})",
             "not json at all"}) {
        const std::string what = message(header, four);
        CHECK(what.find("t.safetensors") != std::string::npos);
    }

    // The values: float32 as stored, float16 and bfloat16 widened; an integer
    // tensor is passed over.
    {
        const float    floats[2] = {1.5f, -0.25f};
        const uint16_t halves[2] = {0x3C00, 0xC000};   // 1, -2
        const uint16_t brains[2] = {0x3FC0, 0xBE80};   // 1.5, -0.25
        std::string data(reinterpret_cast<const char*>(floats), sizeof floats);
        data.append(reinterpret_cast<const char*>(halves), sizeof halves);
        data.append(reinterpret_cast<const char*>(brains), sizeof brains);
        data.append(8, '\0');
        writeSafetensors(f, R"({"__metadata__":{"dtype":"x"},)"
                            R"("a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                            R"("b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},)"
                            R"("c":{"dtype":"BF16","shape":[1,2],"data_offsets":[12,16]},)"
                            R"("d":{"dtype":"I64","shape":[1],"data_offsets":[16,24]}})", data);
        const auto loaded = sd::loadSafetensors(f.string()).orThrow();
        CHECK(loaded.size() == 3);
        if (loaded.size() == 3) {
            CHECK(loaded.at("a").data == (std::vector<float>{1.5f, -0.25f}));
            CHECK(loaded.at("b").data == (std::vector<float>{1.0f, -2.0f}));
            CHECK(loaded.at("c").data == (std::vector<float>{1.5f, -0.25f}));
            CHECK(loaded.at("c").shape == (std::vector<int64_t>{1, 2}));
        }

        // The same file read tensor by tensor: the header lists what the whole
        // read gives, each tensor read alone has the same values in any order
        // and more than once, and a name that is not there is refused.
        sd::SafetensorsFile file = sd::SafetensorsFile::open(f.string()).orThrow();
        CHECK(file.entries().size() == 3 && file.has("b") && !file.has("d") && !file.has("e"));
        CHECK(file.entries().at("c").shape == (std::vector<int64_t>{1, 2}));
        CHECK(file.read("c").orThrow() == (std::vector<float>{1.5f, -0.25f}));
        CHECK(file.read("a").orThrow() == (std::vector<float>{1.5f, -0.25f}));
        CHECK(file.read("b").orThrow() == (std::vector<float>{1.0f, -2.0f}));
        CHECK(file.read("b").orThrow() == (std::vector<float>{1.0f, -2.0f}));
        // A name the file does not list is the caller's mistake, not the file's.
        CHECK(throwsLogicError([&] { (void)file.read("d"); }));
        CHECK(throwsLogicError([&] { (void)file.read("e"); }));
        CHECK(file.read("a").orThrow() == (std::vector<float>{1.5f, -0.25f}));   // still readable after a refusal

        // A filter keeps the tensors it names; the header is checked whole
        // either way, so a broken entry it would leave out still refuses the file.
        const auto onlyB = sd::loadSafetensors(f.string(), [](const std::string& n) { return n == "b"; }).orThrow();
        CHECK(onlyB.size() == 1 && onlyB.count("b") == 1
              && onlyB.at("b").data == (std::vector<float>{1.0f, -2.0f}));
        writeSafetensors(f, R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                            R"("z":{"dtype":"F32","shape":[2],"data_offsets":[8,4096]}})", data);
        CHECK(!sd::loadSafetensors(f.string(), [](const std::string& n) { return n == "a"; }).ok());
        CHECK(!sd::SafetensorsFile::open(f.string()).ok());
    }
}

// ── LoRA folder: which files the list offers ──────────────────────────────────
// ── lora_catalog::Picks ───────────────────────────────────────────────────────
void testLoraPicks() {
    using namespace lora_catalog;
    const auto catalogOf = [](std::vector<Entry> loras) {
        Catalog c;
        c.loras = std::move(loras);
        return c;
    };
    Words words;
    words.exact = true;
    words.words = {{"mira", 0}};
    const Entry a{"loras/a_sd15.safetensors", Family::Sd15, {}};
    const Entry b{"loras/b_sdxl.safetensors", Family::Sdxl, words};
    const Entry c{"loras/c_any.safetensors", Family::Unknown, {}};
    const Entry d{"loras/d_sd15.safetensors", Family::Sd15, {}};

    Picks picks;
    CHECK(picks.empty() && picks.forRun().empty() && picks.tickedCount() == 0);
    // Rows that are not there: nothing, and no change.
    CHECK(!picks.shown(0) && !picks.ticked(0) && picks.strength(0) == 1.0f && picks.strengthText(0) == "1");
    CHECK(picks.path(0).empty() && picks.name(0).empty() && picks.words(0).empty());
    picks.toggle(3);
    picks.setStrengthText(3, "2");
    CHECK(picks.empty());

    unsigned revision = picks.revision();
    picks.refill(catalogOf({a, b, c}));
    CHECK(picks.revision() != revision);
    CHECK(picks.size() == 3 && picks.name(1) == "b_sdxl" && picks.path(1) == "loras/b_sdxl.safetensors");
    CHECK(picks.words(1).words.size() == 1 && picks.words(0).empty());
    CHECK((picks.files() == std::vector<std::string>{a.path, b.path, c.path}));
    // A new file: unticked, at 1.
    for (std::size_t i = 0; i < 3; ++i)
        CHECK(!picks.ticked(i) && picks.strength(i) == 1.0f && picks.strengthText(i) == "1");

    // No model: every file is shown. A family: its own and those not known.
    CHECK(picks.shown(0) && picks.shown(1) && picks.shown(2));
    picks.setFamily(Family::Sd15);
    CHECK(picks.shown(0) && !picks.shown(1) && picks.shown(2));
    picks.setFamily(Family::Sdxl);
    CHECK(!picks.shown(0) && picks.shown(1) && picks.shown(2));

    // Ticks and typed strengths. What is not a number yet counts as 0 and is
    // kept as typed; typing does not move the revision, a tick does.
    picks.setFamily(Family::Sd15);
    revision = picks.revision();
    picks.setStrengthText(0, "0.");
    CHECK(picks.strength(0) == 0.0f && picks.strengthText(0) == "0.");
    picks.setStrengthText(0, "0.8");
    CHECK(picks.strength(0) == 0.8f && picks.strengthText(0) == "0.8" && picks.revision() == revision);
    picks.setStrengthText(2, "");
    CHECK(picks.strength(2) == 0.0f && picks.strengthText(2).empty());
    picks.setStrengthText(2, ".");
    CHECK(picks.strength(2) == 0.0f);
    picks.setStrengthText(2, "1.25");
    CHECK(Picks::strengthOf("-0.5") == -0.5f && Picks::strengthOf("x") == 0.0f);
    picks.toggle(0);
    CHECK(picks.revision() != revision);
    picks.toggle(2);
    picks.toggle(2);
    picks.toggle(2);
    CHECK(picks.ticked(0) && picks.ticked(2) && picks.tickedCount() == 2);
    CHECK((picks.forRun() == std::vector<LoraEntry>{{a.path, 0.8f}, {c.path, 1.25f}}));

    // A tick on the other family's LoRA is kept and does not count: not in
    // the count, not in the run, until a model of its family is selected.
    picks.setFamily(Family::Sdxl);
    picks.toggle(1);
    CHECK(picks.tickedCount() == 2);
    CHECK((picks.forRun() == std::vector<LoraEntry>{{b.path, 1.0f}, {c.path, 1.25f}}));
    picks.setFamily(Family::Sd15);
    CHECK(picks.ticked(1) && picks.tickedCount() == 2);
    CHECK((picks.forRun() == std::vector<LoraEntry>{{a.path, 0.8f}, {c.path, 1.25f}}));

    // The folder read again: a tick and a strength follow their file, the
    // typed text with them; a file that left takes its tick away, and comes
    // back unticked at 1.
    picks.refill(catalogOf({a, c, d}));
    CHECK(picks.size() == 3 && picks.ticked(0) && picks.strengthText(0) == "0.8");
    CHECK(picks.ticked(1) && picks.strength(1) == 1.25f && picks.path(1) == c.path);
    CHECK(!picks.ticked(2) && picks.strength(2) == 1.0f);
    picks.refill(catalogOf({a, b, c, d}));
    CHECK(!picks.ticked(1) && picks.strengthText(1) == "1" && picks.ticked(2) && picks.strength(2) == 1.25f);

    // An image reused: its LoRAs replace the ticks of the shown rows, with
    // their strengths written the one way; the other family's tick stays.
    picks.setFamily(Family::Sdxl);
    picks.toggle(1);
    picks.setFamily(Family::Sd15);
    revision = picks.revision();
    picks.replaceShown({{3, 0.65f}, {9, 1.0f}});
    CHECK(picks.revision() != revision);
    CHECK(!picks.ticked(0) && !picks.ticked(2) && picks.ticked(3) && picks.ticked(1));
    CHECK(picks.strength(3) == 0.65f && picks.strengthText(3) == "0.65");
    CHECK(picks.strengthText(0) == "0.8");        // an unticked row keeps its strength
    CHECK((picks.forRun() == std::vector<LoraEntry>{{d.path, 0.65f}}));
    picks.replaceShown({});
    CHECK(picks.tickedCount() == 0 && picks.ticked(1));
    CHECK(Picks::textOf(1.0f) == "1" && Picks::textOf(0.8f) == "0.8" && Picks::textOf(1.25f) == "1.25"
          && Picks::textOf(-0.5f) == "-0.5");

    // "Try it": the file of that name ticked at 1, whatever folder it is
    // named with, the other ticks kept; a file that is not there changes
    // nothing.
    picks.toggle(0);
    revision = picks.revision();
    CHECK(picks.tickByName(R"(D:\loras\d_sd15.safetensors)"));
    CHECK(picks.revision() != revision);
    CHECK(picks.ticked(3) && picks.strength(3) == 1.0f && picks.strengthText(3) == "1" && picks.ticked(0));
    revision = picks.revision();
    CHECK(!picks.tickByName("missing.safetensors") && picks.revision() == revision);
    CHECK((picks.forRun() == std::vector<LoraEntry>{{a.path, 0.8f}, {d.path, 1.0f}}));

    // What a command names: the file, its family; a strength as FILE=0.8.
    CHECK(picks.file(3) == "d_sd15.safetensors" && picks.file(99).empty());
    CHECK(picks.family(1) == Family::Sdxl && picks.family(99) == Family::Unknown);
    CHECK(familyOf(ModelType::SD15) == Family::Sd15 && familyOf(ModelType::SDXL) == Family::Sdxl);
    const auto asked = strengthAsked("a=b.safetensors=0.8");
    CHECK(asked && asked->file == "a=b.safetensors" && asked->strength == 0.8);
    CHECK(strengthAsked("a=-0.5")->strength == -0.5 && strengthAsked("a=9")->strength == 2.0);
    CHECK(!strengthAsked("a") && !strengthAsked("=1") && !strengthAsked("a=") && !strengthAsked("a=x"));

    // An empty folder.
    picks.refill({});
    CHECK(picks.empty() && picks.forRun().empty());
}

void testLoraCatalog(const fs::path& tmp) {
    using namespace lora_catalog;
    // A LoRA of a list found by its file name, whatever the folders and the slashes.
    {
        const std::vector<std::string> files{"/loras/style.safetensors", "C:\\loras\\goblin.safetensors",
                                             "sub/goblin.safetensors", "plain.safetensors"};
        CHECK(findByName(files, "style.safetensors") == 0 && findByName(files, "goblin.safetensors") == 1);
        CHECK(findByName(files, "/other/place/plain.safetensors") == 3);
        CHECK(findByName(files, "D:\\x\\style.safetensors") == 0);
        CHECK(findByName(files, "Style.safetensors") == -1 && findByName(files, "style") == -1);
        CHECK(findByName(files, "") == -1 && findByName(files, "folder/") == -1 && findByName({}, "a") == -1);
    }
    const fs::path dir = tmp / "lora_folder";
    fs::create_directories(dir / "folder.safetensors");            // a directory, not a file
    const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
    std::string loraKeys;
    for (int i = 0; i < 6; ++i) {
        const std::string k = "\"lora_te_text_model_encoder_layers_" + std::to_string(i) + "_mlp_fc1.";
        loraKeys += (i ? "," : "") + k + "lora_down.weight\"" + t + "," + k + "lora_up.weight\"" + t;
    }
    const std::string checkpoint = R"("model.diffusion_model.input_blocks.0.0.weight")" + t
                                 + R"(,"model.diffusion_model.out.2.weight")" + t
                                 + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t;

    writeSafetensors(dir / "b_style.safetensors", "{" + loraKeys + "}", "xx");
    writeSafetensors(dir / "A_UPPER.SAFETENSORS", "{" + loraKeys + "}", "xx");     // extension in capitals
    writeSafetensors(dir / "c_other.safetensors", R"({"some.tensor")" + t + "}", "xx");   // cannot be told
    { std::ofstream(dir / "d_broken.safetensors") << "not a safetensors file"; }   // unreadable header
    writeSafetensors(dir / "model.safetensors", "{" + checkpoint + "}", "xx");     // a checkpoint
    { std::ofstream(dir / "notes.txt") << "x"; }
    // A LoRA header on a file too large to be one: the size decides (the file
    // is sparse, nothing is written past the header).
    writeSafetensors(dir / "huge.safetensors", "{" + loraKeys + "}", "xx");
    std::error_code ec;
    fs::resize_file(dir / "huge.safetensors", kMaxLoraFileBytes + 1, ec);
    // A checkpoint over the size: named for what it is, not for its size (QA
    // pass 35 gave a checkpoint of 2.1 GB and read "over the 2.0 GB").
    writeSafetensors(dir / "huge_model.safetensors", "{" + checkpoint + "}", "xx");
    std::error_code ecModel;
    fs::resize_file(dir / "huge_model.safetensors", kMaxLoraFileBytes + 1, ecModel);
    if (!ecModel) CHECK(refusal(dir / "huge_model.safetensors") == "a Checkpoint, not a LoRA");
    fs::remove(dir / "huge_model.safetensors");

    const Catalog c = scan(dir);
    std::vector<std::string> names;
    for (const Entry& e : c.loras) names.push_back(fs::path(e.path).filename().string());
    CHECK(names == std::vector<std::string>({"A_UPPER.SAFETENSORS", "b_style.safetensors",
                                             "c_other.safetensors"}));
    if (c.loras.size() == 3) {
        CHECK(c.loras[0].family == Family::Sd15 && c.loras[1].family == Family::Sd15);
        CHECK(c.loras[2].family == Family::Unknown);
    }
    if (!ec) {
        CHECK(c.skipped.size() == 3);
        if (c.skipped.size() == 3) {
            CHECK(c.skipped[0].file == "d_broken.safetensors" && c.skipped[0].reason == kNotSafetensors);
            CHECK(c.skipped[1].file == "huge.safetensors"
                  && c.skipped[1].reason.find("over the 2.0 GB") != std::string::npos);
            CHECK(c.skipped[2].file == "model.safetensors"
                  && c.skipped[2].reason == "a Checkpoint, not a LoRA");
        }
        // A file given by its path: the same rules, the same words.
        CHECK(refusal(dir / "huge.safetensors") == c.skipped[1].reason);
    }
    CHECK(refusal(dir / "model.safetensors") == "a Checkpoint, not a LoRA");
    CHECK(refusal(dir / "b_style.safetensors").empty() && refusal(dir / "c_other.safetensors").empty());
    CHECK(refusal(dir / "no_such.safetensors") == kNotFound && refusal(dir) == kNotFound);
    CHECK(refusal(dir / "d_broken.safetensors") == kNotSafetensors);
    // A file exactly at the limit is still offered.
    fs::resize_file(dir / "huge.safetensors", kMaxLoraFileBytes, ec);
    if (!ec) CHECK(scan(dir).loras.size() == 4 && refusal(dir / "huge.safetensors").empty());
    fs::remove(dir / "huge.safetensors");

    const Catalog none = scan(tmp / "no_such_lora_folder");
    CHECK(none.loras.empty() && none.skipped.empty());

    // The folder's stamp: the same while nothing changes, another one when a
    // LoRA comes, grows, or goes. Other files and folders do not count.
    const std::string before = stamp(dir);
    CHECK(!before.empty() && stamp(dir) == before);
    { std::ofstream(dir / "more_notes.txt") << "x"; }
    fs::create_directories(dir / "run_epochs");
    writeSafetensors(dir / "run_epochs" / "e-000001.safetensors", "{" + loraKeys + "}", "xx");
    CHECK(stamp(dir) == before);
    { std::ofstream(dir / "new.safetensors.partial") << "half a file"; }
    CHECK(stamp(dir) == before);                       // the trainer's copy under way
    fs::rename(dir / "new.safetensors.partial", dir / "new.safetensors", ec);
    const std::string withNew = stamp(dir);
    CHECK(withNew != before);
    { std::ofstream(dir / "new.safetensors", std::ios::app) << "more"; }   // a copy that grows
    CHECK(stamp(dir) != withNew);
    fs::remove(dir / "new.safetensors");
    CHECK(stamp(dir) == before);
    CHECK(stamp(tmp / "no_such_lora_folder").empty());

    // A tick follows its file through a new scan.
    const std::vector<std::string> was = {"a", "b", "c"};
    CHECK(carriedFrom(was, {"a", "b", "c"}) == (std::vector<std::size_t>{0, 1, 2}));
    CHECK(carriedFrom(was, {"a", "aa", "c"}) == (std::vector<std::size_t>{0, kNotCarried, 2}));
    CHECK(carriedFrom(was, {"c"}) == (std::vector<std::size_t>{2}));
    CHECK(carriedFrom({}, {"x"}) == (std::vector<std::size_t>{kNotCarried}));
    CHECK(carriedFrom(was, {}).empty());

    // The words of a LoRA, from its header. One trained in the app: its word,
    // exact, whatever else the header has.
    const auto words = [](const std::string& key, const std::string& value) {
        return wordsOf({{key, value}});
    };
    const Words own = wordsOf({{"imagegen.trigger_word", " mira_tw\n"}, {"ss_tag_frequency", R"({"img":{"other":9}})"}});
    // The lists to compare with have names: written in place in a CHECK, GCC 16
    // reads each as used after its end (-Wdangling-pointer, a false alarm) and
    // a warning stops the build of the tests.
    const std::vector<Word> ownWord{{"mira_tw", 0}};
    CHECK(own.exact && !own.declared && own.words == ownWord);
    // The model spec's trigger phrase: split at the commas, each once, in its
    // order; before the tags, after the app's own word.
    const Words spec = wordsOf({{"modelspec.trigger_phrase", " mira style, red cloak,,mira style , \n"},
                                {"ss_tag_frequency", R"({"img":{"other":9}})"}});
    const std::vector<Word> phraseWords{{"mira style", 0}, {"red cloak", 0}};
    CHECK(spec.exact && spec.declared && spec.words == phraseWords);
    const Words ownFirst = wordsOf({{"imagegen.trigger_word", "mira_tw"}, {"modelspec.trigger_phrase", "other"}});
    CHECK(!ownFirst.declared && ownFirst.words == ownWord);
    const Words emptySpec = wordsOf({{"modelspec.trigger_phrase", " , "}, {"ss_tag_frequency", R"({"img":{"other":9}})"}});
    const std::vector<Word> tagWord{{"other", 9}};
    CHECK(!emptySpec.exact && emptySpec.words == tagWord);
    // One from elsewhere: the tags of its training folders, the counts added,
    // the most used first, the name between equal counts.
    const Words tags = words("ss_tag_frequency",
        R"({"5_gown":{"hc_gown":122," a woman":60,"armored":3},"5_glam":{"war_glam":72,"a woman ":50,"armored":3,"":4}})");
    const std::vector<Word> addedTags{{"hc_gown", 122}, {"a woman", 110}, {"war_glam", 72}, {"armored", 6}};
    CHECK(!tags.exact && tags.words == addedTags);
    // No more than kMaxTrainingTags of them.
    std::string many = R"({"img":{)";
    for (int i = 0; i < 30; ++i) many += (i ? "," : "") + ("\"tag" + std::to_string(i) + "\":" + std::to_string(100 - i));
    const Words cut = words("ss_tag_frequency", many + "}}");
    CHECK(cut.words.size() == kMaxTrainingTags && cut.words.front() == Word({"tag0", 100})
          && cut.words.back() == Word({"tag11", 89}));
    // Nothing to tell: no key, an empty word, a list that is not what it should be.
    CHECK(wordsOf({}).empty() && words("format", "pt").empty());
    CHECK(words("imagegen.trigger_word", "  ").empty());
    CHECK(words("ss_tag_frequency", "not json").empty() && words("ss_tag_frequency", "[1,2]").empty());
    CHECK(words("ss_tag_frequency", R"({"img":"x","b":{"t":"many","u":-3,"v":0}})").empty());

    // The scan gives each file its words.
    const fs::path wdir = tmp / "lora_words";
    fs::create_directories(wdir);
    writeSafetensors(wdir / "a_own.safetensors",
                     R"({"__metadata__":{"imagegen.trigger_word":"mira_tw"},)" + loraKeys + "}", "xx");
    writeSafetensors(wdir / "b_tags.safetensors",
                     R"({"__metadata__":{"ss_tag_frequency":"{\"10_goblin\":{\"goblin\":278,\"1girl\":239}}"},)"
                         + loraKeys + "}", "xx");
    writeSafetensors(wdir / "c_none.safetensors", "{" + loraKeys + "}", "xx");
    const Catalog withWords = scan(wdir);
    CHECK(withWords.loras.size() == 3);
    if (withWords.loras.size() == 3) {
        const std::vector<Word> goblinTags{{"goblin", 278}, {"1girl", 239}};
        CHECK(withWords.loras[0].words.exact && withWords.loras[0].words.words == ownWord);
        CHECK(!withWords.loras[1].words.exact && withWords.loras[1].words.words == goblinTags);
        CHECK(withWords.loras[2].words.empty() && withWords.loras[0].family == Family::Sd15);
    }
}

// ── Output directory / gallery rules ──────────────────────────────────────────
// ── Safetensors inspection (what kind of file the import dialog was given) ────
void testSafetensorsInspect(const fs::path& tmp) {
    using Info = SafetensorsInfo;
    const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
    const auto inspect = [&](const std::string& keys) {
        const fs::path f = tmp / "inspect.safetensors";
        writeSafetensors(f, "{" + keys + "}", "xx");
        return SafetensorsInspector::inspect(f);
    };
    std::string loraKeys;
    for (int i = 0; i < 6; ++i) {
        const std::string k = "\"lora_te_text_model_encoder_layers_" + std::to_string(i) + "_mlp_fc1.";
        loraKeys += "," + k + "lora_down.weight\"" + t + "," + k + "lora_up.weight\"" + t;
    }
    const std::string unet = R"("model.diffusion_model.input_blocks.0.0.weight")" + t
                           + R"(,"model.diffusion_model.out.2.weight")" + t;
    const std::string sd15 = unet + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t;
    const std::string sdxl = unet + R"(,"conditioner.embedders.1.model.ln_final.weight")" + t;

    {
        const Info i = inspect(sd15);
        CHECK(i.valid && i.modelType == Info::ModelType::Checkpoint
              && i.architecture == Info::Architecture::SD15 && i.dtype == "F16");
    }
    // The header limit is the loader's: one constant for both readers.
    {
        const fs::path f = tmp / "inspect_limit.safetensors";
        writeSafetensors(f, "{" + sd15 + "}", "xx", sd::kSafetensorsMaxHeaderBytes + 1);
        const Info i = SafetensorsInspector::inspect(f);
        CHECK(!i.valid && i.error.find("header size") != std::string::npos);
    }
    {
        const Info i = inspect(sdxl);
        CHECK(i.valid && i.modelType == Info::ModelType::Checkpoint
              && i.architecture == Info::Architecture::SDXL);
    }
    // A full checkpoint that also carries LoRA keys is still a checkpoint (it
    // was refused as "LoRA adapters are not supported in this import flow").
    {
        const Info i = inspect(sd15 + loraKeys);
        CHECK(i.valid && i.modelType == Info::ModelType::Checkpoint
              && i.architecture == Info::Architecture::SD15);
    }
    // A LoRA is still a LoRA, also one whose key names mention the UNet.
    CHECK(inspect(loraKeys.substr(1)).modelType == Info::ModelType::LoRA);
    {
        std::string unetLora;
        for (int i = 0; i < 6; ++i) {
            const std::string k = "\"model.diffusion_model.input_blocks.0.0.weight.l" + std::to_string(i) + ".";
            unetLora += (i ? "," : "") + k + "lora_down.weight\"" + t + "," + k + "lora_up.weight\"" + t;
        }
        CHECK(inspect(unetLora).modelType == Info::ModelType::LoRA);
    }
    // The family of a LoRA (the LoRA list of the window shows one family): the
    // text width its cross-attention reads, else the text encoders it names.
    {
        const auto down = [](const std::string& key, int width) {
            return "\"" + key + R"(":{"dtype":"F16","shape":[16,)" + std::to_string(width)
                 + R"(],"data_offsets":[0,2]})";
        };
        const std::string k = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight";
        const Info a = inspect(loraKeys.substr(1) + "," + down(k, 768));
        CHECK(a.modelType == Info::ModelType::LoRA && a.architecture == Info::Architecture::SD15);
        const Info b = inspect(loraKeys.substr(1) + "," + down(k, 2048));
        CHECK(b.modelType == Info::ModelType::LoRA && b.architecture == Info::Architecture::SDXL);
        CHECK(inspect(loraKeys.substr(1) + "," + down(k, 1024)).architecture == Info::Architecture::Unknown);
        // No cross-attention layer in the file: the second text encoder says SDXL.
        std::string te2;
        for (int i = 0; i < 3; ++i) {
            const std::string n = "\"lora_te2_text_model_encoder_layers_" + std::to_string(i) + "_mlp_fc1.";
            te2 += (i ? "," : "") + n + "lora_down.weight\"" + t + "," + n + "lora_up.weight\"" + t;
        }
        CHECK(inspect(te2).modelType == Info::ModelType::LoRA
              && inspect(te2).architecture == Info::Architecture::SDXL);
    }
    CHECK(inspect(R"("encoder.conv_in.weight")" + t + R"(,"decoder.conv_in.weight")" + t).modelType
          == Info::ModelType::VAE);
    CHECK(!SafetensorsInspector::inspect(tmp / "no_such_file.safetensors").valid);

    // A ControlNet, in the two layouts of the published files. Its family is
    // the width of the text it reads (768 = SD 1.5, 2048 = SDXL).
    const auto attn = [](const std::string& key, int width) {
        return "\"" + key + R"(":{"dtype":"F16","shape":[320,)" + std::to_string(width)
             + R"(],"data_offsets":[0,2]})";
    };
    const std::string hint = R"("control_model.input_hint_block.0.weight")" + t;
    const std::string attnKey = "control_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight";
    {
        const Info i = inspect(hint + "," + attn(attnKey, 768));
        CHECK(i.valid && i.modelType == Info::ModelType::ControlNet
              && i.architecture == Info::Architecture::SD15 && i.dtype == "F16");
        CHECK(std::string(i.modelTypeName()) == "ControlNet" && std::string(i.archArg()) == "sd15");
    }
    {
        const Info i = inspect(R"("controlnet_cond_embedding.conv_in.weight")" + t + ","
                               + attn("down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight", 2048));
        CHECK(i.modelType == Info::ModelType::ControlNet && i.architecture == Info::Architecture::SDXL);
    }
    // Another text width (SD 2), or none to read: a ControlNet of unknown family.
    CHECK(inspect(hint + "," + attn(attnKey, 1024)).architecture == Info::Architecture::Unknown);
    CHECK(inspect(hint).modelType == Info::ModelType::ControlNet);
    CHECK(inspect(hint).architecture == Info::Architecture::Unknown);
    // The first ControlNet files hold a whole model too: still a ControlNet.
    CHECK(inspect(sd15 + "," + hint + "," + attn(attnKey, 768)).modelType == Info::ModelType::ControlNet);
    // A checkpoint is not one because it has cross-attention.
    CHECK(inspect(sd15 + "," + attn("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", 768))
              .modelType == Info::ModelType::Checkpoint);

    // The rules read the tensors, not the text of the header: what a training
    // tool wrote in `__metadata__` (key lists, dtypes, a whole header as a
    // string) decides nothing. Each of these was mislabelled by the text search.
    {
        const std::string other = R"("some.tensor")" + t;
        std::string names;
        for (int i = 0; i < 8; ++i)
            names += "lora_unet_x" + std::to_string(i) + ".lora_up.weight lora_unet_x"
                   + std::to_string(i) + ".lora_down.weight ";
        // LoRA key names and an SDXL name in a note: not a LoRA, no family.
        Info i = inspect(R"("__metadata__":{"ss_keys":")" + names
                         + R"(","note":"conditioner.embedders.1. model.diffusion_model."},)" + other);
        CHECK(i.valid && i.modelType == Info::ModelType::Unknown
              && i.architecture == Info::Architecture::Unknown && i.tensorCount == 1);
        // Dtypes named in the metadata do not outvote the tensors'.
        i = inspect(R"("__metadata__":{"a":"F32","b":"F32","c":"F32"},)" + other);
        CHECK(i.valid && i.dtype == "F16");
        // A real SD 1.5 LoRA whose metadata names the SDXL text encoder stays SD 1.5.
        const std::string k = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight";
        i = inspect(R"("__metadata__":{"base":"conditioner.embedders.1.model","dtype":"F32"},)"
                    + attn(k, 768) + loraKeys);
        CHECK(i.modelType == Info::ModelType::LoRA && i.architecture == Info::Architecture::SD15);
        CHECK(i.tensorCount == 13);                       // the metadata is not a tensor
        // Metadata after the tensors, and a tensor entry that is not an object.
        i = inspect(other + R"(,"odd":5,"__metadata__":{"x":"data_offsets data_offsets"})");
        CHECK(i.valid && i.tensorCount == 1);
    }
    // A header that is not JSON, or not an object: not a file to import or list
    // as known, with a reason.
    {
        const fs::path f = tmp / "inspect_bad.safetensors";
        writeSafetensors(f, R"({"some.tensor":{"dtype":"F16", )", "xx");
        Info i = SafetensorsInspector::inspect(f);
        CHECK(!i.valid && !i.error.empty());
        writeSafetensors(f, R"([1, 2, 3])", "xx");
        i = SafetensorsInspector::inspect(f);
        CHECK(!i.valid && i.error.find("JSON object") != std::string::npos);
    }
}

// ── LoRA weight change (linear, convolution, three-part convolution) ──────────
void testLoraMath() {
    const auto near = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::abs(a[i] - b[i]) > 1e-5f) return false;
        return true;
    };

    // Linear: delta = scale * up @ down.
    {
        const sd::SafeTensor down{{2, 3}, {1, 2, 3, 4, 5, 6}};
        const sd::SafeTensor up{{2, 2}, {1, 0, 2, -1}};
        sd::LoraLayer layer;
        layer.down = &down;
        layer.up   = &up;
        const sd::LoraDeltaDims d = sd::loraDeltaDims(layer);
        CHECK(d.ok && d.rank == 2 && d.outFeat == 2 && d.inFeat == 3);
        CHECK(near(sd::computeLoraDelta(layer, 0.5f), {0.5f, 1, 1.5f, -1, -0.5f, 0}));
    }

    // Plain 3x3 convolution: the kernel is in down, [rank, in, kH, kW]; the
    // result is laid out as [out, in, kH, kW].
    {
        std::vector<float> dv(1 * 2 * 3 * 3);
        for (size_t i = 0; i < dv.size(); ++i) dv[i] = static_cast<float>(i);
        const sd::SafeTensor down{{1, 2, 3, 3}, dv};
        const sd::SafeTensor up{{2, 1, 1, 1}, {1, -2}};
        sd::LoraLayer layer;
        layer.down = &down;
        layer.up   = &up;
        const sd::LoraDeltaDims d = sd::loraDeltaDims(layer);
        CHECK(d.ok && d.rank == 1 && d.outFeat == 2 && d.inFeat == 18);
        const std::vector<float> delta = sd::computeLoraDelta(layer, 1.0f);
        CHECK(delta.size() == 36 && delta[5] == 5.0f && delta[18 + 5] == -10.0f);
    }

    // Three-part convolution, against the sum written out:
    //   delta[o,i,k] = scale * sum_a sum_b up[o,a] * mid[a,b,k] * down[b,i]
    // with different sizes on every axis, so a swapped index shows.
    {
        const int64_t out = 3, ra = 2, rb = 4, in = 5, kh = 3, kw = 2, k = kh * kw;
        const auto fill = [](size_t n, float seed) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i)
                v[i] = std::sin(seed + 0.7f * static_cast<float>(i));
            return v;
        };
        const sd::SafeTensor down{{rb, in, 1, 1}, fill(static_cast<size_t>(rb * in), 1.0f)};
        const sd::SafeTensor mid{{ra, rb, kh, kw}, fill(static_cast<size_t>(ra * rb * k), 2.0f)};
        const sd::SafeTensor up{{out, ra, 1, 1}, fill(static_cast<size_t>(out * ra), 3.0f)};
        sd::LoraLayer layer;
        layer.down = &down;
        layer.mid  = &mid;
        layer.up   = &up;
        const sd::LoraDeltaDims d = sd::loraDeltaDims(layer);
        CHECK(d.ok && d.rank == rb && d.outFeat == out && d.inFeat == in * k);

        std::vector<float> expected(static_cast<size_t>(out * in * k), 0.0f);
        for (int64_t o = 0; o < out; ++o)
            for (int64_t i = 0; i < in; ++i)
                for (int64_t kk = 0; kk < k; ++kk) {
                    float sum = 0.0f;
                    for (int64_t a = 0; a < ra; ++a)
                        for (int64_t b = 0; b < rb; ++b)
                            sum += up.data[static_cast<size_t>(o * ra + a)]
                                 * mid.data[static_cast<size_t>((a * rb + b) * k + kk)]
                                 * down.data[static_cast<size_t>(b * in + i)];
                    expected[static_cast<size_t>((o * in + i) * k + kk)] = 0.25f * sum;
                }
        CHECK(near(sd::computeLoraDelta(layer, 0.25f), expected));

        // Shapes that do not fit are refused before any maths.
        sd::SafeTensor badMid = mid;
        badMid.shape = {ra, rb + 1, kh, kw};
        layer.mid = &badMid;
        CHECK(!sd::loraDeltaDims(layer).ok);
        badMid.shape = {ra, rb, kh};
        CHECK(!sd::loraDeltaDims(layer).ok);
        sd::SafeTensor shortMid = mid;
        shortMid.data.pop_back();
        layer.mid = &shortMid;
        CHECK(!sd::loraDeltaDims(layer).ok);
        layer.mid = &mid;
        sd::SafeTensor shortUp = up;
        shortUp.data.pop_back();
        layer.up = &shortUp;
        CHECK(!sd::loraDeltaDims(layer).ok);
    }

    // Untrusted shapes: empty, zero, or data that does not match.
    {
        const sd::SafeTensor empty{{}, {}};
        const sd::SafeTensor up{{2, 2}, {1, 0, 2, -1}};
        const sd::SafeTensor zero{{2, 0}, {}};
        const sd::SafeTensor wrong{{2, 3}, {1, 2, 3}};
        sd::LoraLayer layer;
        CHECK(!sd::loraDeltaDims(layer).ok);
        layer.up = &up;
        for (const sd::SafeTensor* down : {&empty, &zero, &wrong}) {
            layer.down = down;
            CHECK(!sd::loraDeltaDims(layer).ok);
        }
    }
}

// ── LoRA key matching ─────────────────────────────────────────────────────────
void testLoraMatching() {
    // kohya keys → (down, up, alpha) triplets with the prefix stripped.
    sd::SafetensorsMap lora;
    lora["lora_unet_down_blocks_0_attn1_to_q.lora_down.weight"] = {{4, 320}, std::vector<float>(4 * 320)};
    lora["lora_unet_down_blocks_0_attn1_to_q.lora_up.weight"]   = {{320, 4}, std::vector<float>(320 * 4)};
    lora["lora_unet_down_blocks_0_attn1_to_q.alpha"]            = {{}, {2.0f}};
    lora["lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"]  = {{4, 8}, std::vector<float>(32)};
    lora["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_up.weight"]   = {{8, 4}, std::vector<float>(32)};
    lora["lora_unet_orphan.alpha"]      = {{}, {}};          // empty alpha tensor: ignored value
    lora["some_other_format.weight"]    = {{1}, {1.0f}};     // unknown prefix: skipped
    // SDXL kohya naming of the first text encoder, and a UNet layer in the
    // original (LDM) block naming.
    lora["lora_te1_text_model_encoder_layers_3_mlp_fc2.lora_down.weight"] = {{4, 8}, std::vector<float>(32)};
    lora["lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q.lora_up.weight"] = {{8, 4}, std::vector<float>(32)};
    const sd::ParsedLora parsed = sd::parseLoraLayers(lora);
    CHECK(parsed.unet.count("some_other_format.weight") == 0);
    // The component of a key, by its prefix: what a loader reads of a file.
    {
        using C = sd::LoraComponent;
        size_t len = 0;
        CHECK(sd::loraKeyComponent("lora_unet_a.alpha", &len) == C::Unet && len == 10);
        CHECK(sd::loraKeyComponent("lora_te_a.alpha", &len) == C::TextEncoder && len == 8);
        CHECK(sd::loraKeyComponent("lora_te1_a.alpha", &len) == C::TextEncoder && len == 9);
        CHECK(sd::loraKeyComponent("lora_te2_a.alpha", &len) == C::TextEncoder2 && len == 9);
        CHECK(!sd::loraKeyComponent("some_other_format.weight"));
        CHECK(!sd::loraKeyComponent("xlora_unet_a") && !sd::loraKeyComponent(""));
    }
    const auto q = parsed.unet.find("down_blocks_0_attn1_to_q");
    CHECK(q != parsed.unet.end());
    if (q != parsed.unet.end())
        CHECK(q->second.down && q->second.up && q->second.alpha == 2.0f
              && q->second.down->shape == (std::vector<int64_t>{4, 320}));
    // te and te2 strip to the same base name, so each component keeps its own
    // layers: a text encoder is never offered the other encoder's keys (nor the
    // UNet's), and those keys are not counted as misses for it.
    const std::string fc1 = "text_model_encoder_layers_0_mlp_fc1";
    CHECK(parsed.textEncoder.count(fc1) == 1 && parsed.textEncoder2.count(fc1) == 1);
    if (parsed.textEncoder.count(fc1) && parsed.textEncoder2.count(fc1)) {
        CHECK(parsed.textEncoder.at(fc1).down && !parsed.textEncoder.at(fc1).up);
        CHECK(parsed.textEncoder2.at(fc1).up && !parsed.textEncoder2.at(fc1).down);
    }
    CHECK(parsed.unet.count(fc1) == 0);
    // lora_te1_ is the first text encoder (it used to be dropped).
    CHECK(parsed.textEncoder.count("text_model_encoder_layers_3_mlp_fc2") == 1);
    CHECK(parsed.textEncoder.size() == 2 && parsed.textEncoder2.size() == 1);
    CHECK(&parsed.layersFor(sd::LoraComponent::TextEncoder)  == &parsed.textEncoder);
    CHECK(&parsed.layersFor(sd::LoraComponent::TextEncoder2) == &parsed.textEncoder2);
    CHECK(&parsed.layersFor(sd::LoraComponent::Unet)         == &parsed.unet);
    // The LDM-named UNet layer is stored under its diffusers name.
    CHECK(parsed.unet.count("down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q") == 1);
    CHECK(parsed.unet.count("orphan") == 0);          // an empty alpha creates no layer

    // LDM / SGM block names -> diffusers block names (attention blocks only).
    const auto ldm = [](const char* s) { return sd::ldmUnetKeyToDiffusers(s); };
    CHECK(ldm("input_blocks_1_1_proj_in") == "down_blocks_0_attentions_0_proj_in");
    CHECK(ldm("input_blocks_2_1_transformer_blocks_0_attn2_to_k")
          == "down_blocks_0_attentions_1_transformer_blocks_0_attn2_to_k");
    CHECK(ldm("input_blocks_5_1_transformer_blocks_1_ff_net_0_proj")
          == "down_blocks_1_attentions_1_transformer_blocks_1_ff_net_0_proj");
    CHECK(ldm("input_blocks_8_1_transformer_blocks_9_attn1_to_out_0")
          == "down_blocks_2_attentions_1_transformer_blocks_9_attn1_to_out_0");
    CHECK(ldm("middle_block_1_transformer_blocks_0_ff_net_2")
          == "mid_block_attentions_0_transformer_blocks_0_ff_net_2");
    CHECK(ldm("output_blocks_0_1_proj_out") == "up_blocks_0_attentions_0_proj_out");
    CHECK(ldm("output_blocks_5_1_transformer_blocks_1_attn1_to_v")
          == "up_blocks_1_attentions_2_transformer_blocks_1_attn1_to_v");
    CHECK(ldm("output_blocks_11_1_transformer_blocks_0_attn1_to_q")
          == "up_blocks_3_attentions_2_transformer_blocks_0_attn1_to_q");
    // The layers a LoCon adds: resnet convolutions and projections, samplers.
    CHECK(ldm("input_blocks_1_0_in_layers_2")   == "down_blocks_0_resnets_0_conv1");
    CHECK(ldm("input_blocks_4_0_in_layers_2")   == "down_blocks_1_resnets_0_conv1");
    CHECK(ldm("input_blocks_5_0_out_layers_3")  == "down_blocks_1_resnets_1_conv2");
    CHECK(ldm("input_blocks_4_0_skip_connection") == "down_blocks_1_resnets_0_conv_shortcut");
    CHECK(ldm("input_blocks_11_0_emb_layers_1") == "down_blocks_3_resnets_1_time_emb_proj");
    CHECK(ldm("input_blocks_3_0_op")            == "down_blocks_0_downsamplers_0_conv");
    CHECK(ldm("input_blocks_9_0_op")            == "down_blocks_2_downsamplers_0_conv");
    CHECK(ldm("middle_block_0_in_layers_2")     == "mid_block_resnets_0_conv1");
    CHECK(ldm("middle_block_2_out_layers_3")    == "mid_block_resnets_1_conv2");
    CHECK(ldm("output_blocks_0_0_in_layers_2")  == "up_blocks_0_resnets_0_conv1");
    CHECK(ldm("output_blocks_7_0_skip_connection") == "up_blocks_2_resnets_1_conv_shortcut");
    CHECK(ldm("output_blocks_2_1_conv")         == "up_blocks_0_upsamplers_0_conv");   // no attention
    CHECK(ldm("output_blocks_5_2_conv")         == "up_blocks_1_upsamplers_0_conv");
    CHECK(ldm("input_blocks_0_0")               == "conv_in");
    CHECK(ldm("out_2")                          == "conv_out");
    // Left alone: diffusers names, layers a LoRA does not target (norms), a
    // sampler name in a slot that has none, and anything malformed.
    for (const char* same : {"down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q",
                             "input_blocks_4_0_in_layers_0", "input_blocks_4_0_op",
                             "input_blocks_3_0_in_layers_2",
                             "input_blocks_3_1_proj_in", "input_blocks_0_1_proj_in",
                             "output_blocks_1_2_conv", "output_blocks_2_3_conv",
                             "middle_block_1_in_layers_2", "middle_block_1_norm",
                             "middle_block_3_in_layers_2",
                             "input_blocks_x_1_proj_in", "input_blocks_4_1", "input_blocks_", ""})
        CHECK(ldm(same) == same);

    // LoCon layers: the three-part convolution keeps its mid tensor, and the
    // adapter types that are not applied are counted by name, per component.
    {
        sd::SafetensorsMap locon;
        const std::string conv = "lora_unet_down_blocks_0_resnets_0_conv1";
        locon[conv + ".lora_down.weight"] = {{2, 3, 1, 1}, std::vector<float>(6)};
        locon[conv + ".lora_mid.weight"]  = {{2, 2, 3, 3}, std::vector<float>(36)};
        locon[conv + ".lora_up.weight"]   = {{4, 2, 1, 1}, std::vector<float>(8)};
        locon["lora_unet_input_blocks_3_0_op.lora_down.weight"] = {{2, 3, 3, 3}, std::vector<float>(54)};
        locon["lora_unet_a.hada_w1_a"] = {{1}, {0.f}};
        locon["lora_unet_a.hada_w1_b"] = {{1}, {0.f}};
        locon["lora_unet_b.hada_w1_a"] = {{1}, {0.f}};
        locon["lora_te_c.lokr_w1"]     = {{1}, {0.f}};
        locon["lora_te_d.lokr_w1_a"]   = {{1}, {0.f}};
        locon["lora_te_d.lokr_w2_a"]   = {{1}, {0.f}};
        const sd::ParsedLora p = sd::parseLoraLayers(locon);
        const auto c = p.unet.find("down_blocks_0_resnets_0_conv1");
        CHECK(c != p.unet.end() && c->second.down && c->second.mid && c->second.up);
        CHECK(p.unet.count("down_blocks_0_downsamplers_0_conv") == 1);
        CHECK(p.unet.size() == 2 && p.textEncoder.empty());
        CHECK(p.unsupportedFor(sd::LoraComponent::Unet) == (sd::ParsedLora::Unsupported{{"LoHa", 2}}));
        CHECK(p.unsupportedFor(sd::LoraComponent::TextEncoder) == (sd::ParsedLora::Unsupported{{"LoKr", 2}}));
        CHECK(p.unsupportedFor(sd::LoraComponent::TextEncoder2).empty());
    }

    // ONNX initializer names (already normalised: '.' and '/' → '_').
    sd::OnnxExternalIndex index;
    const auto add = [&](const std::string& norm, int64_t dim) {
        index[norm] = sd::ExternalTensorMeta{norm, {dim, dim}, 10, {}, 0, 0};
    };
    add("unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q_weight", 1);
    add("unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q_weight", 2);
    add("unet_mid_block_attentions_0_proj_in_weight", 3);
    add("unet_mid_block_attentions_0_proj_in_bias", 4);
    add("unet_time_embedding_linear_1_bias", 5);
    add("a_shared_tail_weight", 6);
    add("b_shared_tail_weight", 7);
    add("weight", 8);
    const sd::OnnxExternalSuffixIndex suffix = sd::buildExternalSuffixIndex(index);

    const auto dimOf = [&](const std::string& base) -> int64_t {
        const sd::ExternalTensorMeta* m = sd::matchExternalLoraKey(suffix, base);
        return m ? m->shape[0] : 0;
    };
    // Full kohya-style name → the one tensor whose name ends with it.
    CHECK(dimOf("down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q") == 1);
    CHECK(dimOf("down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q") == 2);
    // "_weight" is preferred over "_bias" when both exist…
    CHECK(dimOf("mid_block_attentions_0_proj_in") == 3);
    // …and "_bias" is the fallback when there is no weight.
    CHECK(dimOf("time_embedding_linear_1") == 5);
    // No such layer.
    CHECK(dimOf("up_blocks_3_attentions_2_proj_out") == 0);
    CHECK(dimOf("") == 0);
    // A suffix shared by several tensors still resolves to one of them, never null.
    const int64_t tie = dimOf("shared_tail");
    CHECK(tie == 6 || tie == 7);
    const int64_t amb = dimOf("transformer_blocks_0_attn1_to_q");
    CHECK(amb == 1 || amb == 2);
    // Suffixes must start on a '_' boundary: "ocks_0_…" is not a key.
    CHECK(suffix.count("ocks_0_attentions_0_transformer_blocks_0_attn1_to_q_weight") == 0);
    // Single-segment suffixes ("weight") are not indexed — too many false matches.
    CHECK(suffix.count("weight") == 0);
}

// ── The same LoRA rules in C++ and in the engine's Python ────────────────────
// The engine has its own port of the reading of a LoRA file and of the change
// of a weight (engine/lora.py). Both are held to one file of fixed cases,
// tests/engine/lora_parity.json: this test checks the C++ against it,
// tests/engine/test_lora.py the Python. The file is written from the C++
// (`domain_tests models lora --debug-write-parity`), after a change of these
// rules that is wanted.
namespace {

using nlohmann::json;

// Fixed values with no pattern an index could hide behind: no random number,
// the same on every computer.
sd::SafeTensor parityTensor(std::vector<int64_t> shape, int salt) {
    size_t count = 1;
    for (const int64_t d : shape) count *= static_cast<size_t>(d);
    sd::SafeTensor t{std::move(shape), std::vector<float>(count)};
    for (size_t i = 0; i < count; ++i)
        t.data[i] = static_cast<float>(static_cast<int>((i * 37 + static_cast<size_t>(salt) * 101) % 199) - 99) / 64.0f;
    return t;
}

json tensorJson(const sd::SafeTensor& t) { return {{"shape", t.shape}, {"values", t.data}}; }

const char* componentId(sd::LoraComponent c) {
    switch (c) {
        case sd::LoraComponent::TextEncoder:  return "text_encoder";
        case sd::LoraComponent::TextEncoder2: return "text_encoder_2";
        default:                              return "unet";
    }
}

json loraParityCases() {
    // ── A UNet layer's name in the original code's words, in diffusers' ──────
    json names = json::array();
    for (const char* body : {
             "input_blocks_0_0", "out_2", "input_blocks_0_1_proj_in",
             "input_blocks_1_0_in_layers_2", "input_blocks_1_0_emb_layers_1", "input_blocks_2_0_out_layers_3",
             "input_blocks_4_0_skip_connection", "input_blocks_4_1_transformer_blocks_0_attn1_to_q",
             "input_blocks_5_1_proj_in", "input_blocks_8_1_transformer_blocks_9_ff_net_0_proj",
             "input_blocks_3_0_op", "input_blocks_6_0_op", "input_blocks_3_1_proj_in", "input_blocks_3_0_in_layers_2",
             "input_blocks_4_2_conv", "input_blocks_4_1_norm", "input_blocks_x_1_proj_in", "input_blocks_12345_1_proj_in",
             "input_blocks_4_", "input_blocks_4_0_in_layers_0",
             "output_blocks_0_0_in_layers_2", "output_blocks_5_0_skip_connection", "output_blocks_3_1_proj_out",
             "output_blocks_4_1_transformer_blocks_1_attn2_to_out_0", "output_blocks_2_1_conv", "output_blocks_5_2_conv",
             "output_blocks_4_2_conv", "output_blocks_8_1_conv", "output_blocks_1_1_conv", "output_blocks_2_3_conv",
             "middle_block_0_in_layers_2", "middle_block_1_transformer_blocks_0_attn1_to_k", "middle_block_1_proj_out",
             "middle_block_2_out_layers_3", "middle_block_1_norm", "middle_block_3_conv", "middle_block_0_op",
             "down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q", "mid_block_attentions_0_proj_in",
             "time_embed_0", "label_emb_0_0", ""})
        names.push_back({{"ldm", body}, {"diffusers", sd::ldmUnetKeyToDiffusers(body)}});

    // ── The tensors of a file grouped into layers ────────────────────────────
    sd::SafetensorsMap file;
    int salt = 0;
    const auto put = [&](const std::string& key, std::vector<int64_t> shape) {
        file[key] = parityTensor(std::move(shape), ++salt);
    };
    put("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight", {2, 3});
    put("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight", {3, 2});
    put("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.alpha", {1});
    put("lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight", {2, 3});
    put("lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_up.weight", {3, 2});
    put("lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.alpha", {});          // one value, no shape
    put("lora_unet_output_blocks_2_1_conv.lora_down.weight", {2, 3, 1, 1});
    put("lora_unet_output_blocks_2_1_conv.lora_mid.weight", {2, 2, 3, 3});
    put("lora_unet_output_blocks_2_1_conv.lora_up.weight", {3, 2, 1, 1});
    put("lora_unet_middle_block_1_proj_in.lora_down.weight", {2, 3});                     // no up: a layer all the same
    put("lora_unet_mid_block_resnets_0_conv1.alpha", {0});                                // an alpha with no value
    put("lora_unet_down_blocks_1_resnets_0_conv1.hada_w1_a", {2, 2});
    put("lora_unet_down_blocks_1_resnets_0_conv1.hada_w1_b", {2, 2});                     // not the marker: not counted
    put("lora_unet_down_blocks_1_resnets_1_conv1.lokr_w1", {2, 2});
    put("lora_unet_down_blocks_1_resnets_1_conv2.lokr_w1_a", {2, 2});
    put("lora_unet_time_embed_0.lora_down.weight", {2, 3});
    put("lora_unet_time_embed_0.dora_scale", {3});                                         // a tail no rule reads
    put("lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight", {2, 3});
    put("lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight", {3, 2});
    put("lora_te1_text_model_encoder_layers_1_mlp_fc1.lora_up.weight", {3, 2});
    put("lora_te1_text_model_encoder_layers_1_mlp_fc1.alpha", {1});
    put("lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight", {2, 3});
    put("lora_te2_text_model_encoder_layers_31_mlp_fc2.hada_w1_a", {2, 2});
    put("lora_te2_input_blocks_4_1_proj_in.lora_down.weight", {2, 3});                    // only the UNet's are translated
    put("lora_te3_text_model_encoder_layers_0_mlp_fc1.lora_down.weight", {2, 3});         // no such component
    put("unet.down_blocks.0.attentions.0.proj_in.lora_A.weight", {2, 3});                 // not a kohya name
    put("lora_unet_", {1});
    json tensors = json::object();
    for (const auto& [key, tensor] : file) tensors[key] = tensorJson(tensor);
    const sd::ParsedLora parsed = sd::parseLoraLayers(file);
    json layers = json::object(), notApplied = json::object();
    for (const sd::LoraComponent c : {sd::LoraComponent::Unet, sd::LoraComponent::TextEncoder, sd::LoraComponent::TextEncoder2}) {
        json of = json::object();
        for (const auto& [name, layer] : parsed.layersFor(c)) {
            json parts = json::array();
            if (layer.down) parts.push_back("down");
            if (layer.mid) parts.push_back("mid");
            if (layer.up) parts.push_back("up");
            of[name] = {{"parts", parts}, {"alpha", layer.alpha}};
        }
        layers[componentId(c)]     = of;
        notApplied[componentId(c)] = parsed.unsupportedFor(c);
    }

    // ── The change of a weight ───────────────────────────────────────────────
    // strength x alpha / rank x (up x [mid x] down); an alpha that is not
    // above 0 is the rank (LoraInjector.cpp, "The change").
    json changes = json::array();
    const auto change = [&](const char* what, const sd::SafeTensor& down, const sd::SafeTensor* mid,
                            const sd::SafeTensor& up, float alpha, float strength) {
        sd::LoraLayer layer;
        layer.down  = &down;
        layer.mid   = mid;
        layer.up    = &up;
        layer.alpha = alpha;
        const sd::LoraDeltaDims dims = sd::loraDeltaDims(layer);
        json one = {{"what", what}, {"down", tensorJson(down)}, {"up", tensorJson(up)}, {"alpha", alpha},
                    {"strength", strength}, {"why_not", dims.ok ? json(nullptr) : json(dims.error)}};
        if (mid) one["mid"] = tensorJson(*mid);
        if (dims.ok) {
            const float rank = static_cast<float>(dims.rank);
            one["out"]   = dims.outFeat;
            one["rest"]  = dims.inFeat;
            one["delta"] = sd::computeLoraDelta(layer, strength * ((alpha > 0.0f ? alpha : rank) / rank));
        }
        changes.push_back(std::move(one));
    };
    const sd::SafeTensor tuckerMid = parityTensor({2, 4, 3, 2}, 23);
    change("linear, alpha 1 of rank 2", parityTensor({2, 4}, 1), nullptr, parityTensor({3, 2}, 2), 1.0f, 0.8f);
    change("linear, no alpha", parityTensor({2, 4}, 3), nullptr, parityTensor({3, 2}, 4), 0.0f, 1.0f);
    change("linear, a negative alpha and strength", parityTensor({2, 4}, 5), nullptr, parityTensor({3, 2}, 6), -1.0f, -0.5f);
    change("linear, strength 0", parityTensor({2, 4}, 7), nullptr, parityTensor({3, 2}, 8), 2.0f, 0.0f);
    change("1x1 convolution", parityTensor({2, 3, 1, 1}, 9), nullptr, parityTensor({4, 2, 1, 1}, 10), 2.0f, 1.0f);
    change("3x3 convolution, the kernel in down", parityTensor({2, 3, 3, 3}, 11), nullptr, parityTensor({2, 2, 1, 1}, 12),
           4.0f, 0.6f);
    change("3x2 convolution in three parts", parityTensor({4, 5, 1, 1}, 13), &tuckerMid, parityTensor({3, 2, 1, 1}, 14),
           2.0f, 1.2f);
    // What cannot be a change, and why.
    const sd::SafeTensor badMid3 = parityTensor({2, 2, 3}, 24), badMidRank = parityTensor({2, 3, 3, 3}, 25);
    const sd::SafeTensor goodMid = parityTensor({2, 2, 3, 3}, 26);
    change("up of another rank", parityTensor({2, 4}, 15), nullptr, parityTensor({3, 3}, 16), 1.0f, 1.0f);
    change("down with no shape", parityTensor({}, 17), nullptr, parityTensor({3, 2}, 18), 1.0f, 1.0f);
    change("up with no shape", parityTensor({2, 4}, 19), nullptr, parityTensor({}, 20), 1.0f, 1.0f);
    change("down with an empty side", parityTensor({2, 0}, 21), nullptr, parityTensor({3, 2}, 22), 1.0f, 1.0f);
    change("mid of three sides", parityTensor({2, 3, 1, 1}, 27), &badMid3, parityTensor({3, 2, 1, 1}, 28), 1.0f, 1.0f);
    change("mid of another rank than down", parityTensor({2, 3, 1, 1}, 29), &badMidRank, parityTensor({3, 2, 1, 1}, 30),
           1.0f, 1.0f);
    change("up of another rank than mid", parityTensor({2, 3, 1, 1}, 31), &goodMid, parityTensor({3, 3, 1, 1}, 32),
           1.0f, 1.0f);

    return {{"about", "Fixed cases of the reading of a LoRA file and of the change of a weight, written from the C++ "
                      "by `domain_tests models lora --debug-write-parity`; never edited by hand."},
            {"names", names}, {"file", {{"tensors", tensors}, {"layers", layers}, {"not_applied", notApplied}}},
            {"changes", changes}};
}

// The names and the layers as they are; the numbers to the rounding of two
// ways of adding the same products up.
bool loraParityClose(const json& a, const json& b) {
    if (a.is_number_float() || b.is_number_float()) {
        if (!a.is_number() || !b.is_number()) return false;
        const double x = a.get<double>(), y = b.get<double>();
        return std::abs(x - y) <= 1e-5 * std::max({std::abs(x), std::abs(y), 1.0});
    }
    if (a.is_array() && b.is_array()) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (!loraParityClose(a[i], b[i])) return false;
        return true;
    }
    if (a.is_object() && b.is_object()) {
        if (a.size() != b.size()) return false;
        for (const auto& [key, value] : a.items())
            if (!b.contains(key) || !loraParityClose(value, b[key])) return false;
        return true;
    }
    return a == b;
}

} // namespace

void testLoraParity() {
    const fs::path file  = fs::path(ENGINE_SOURCE_DIR) / "tests" / "engine" / "lora_parity.json";
    const json     cases = loraParityCases();
    if (g_writeParity) {
        std::ofstream(file, std::ios::binary) << cases.dump(1) << "\n";
        std::cout << "written: " << file.string() << "\n";
        return;
    }
    std::ifstream in(file, std::ios::binary);
    CHECK(in.good());
    if (!in.good()) return;
    const json kept = json::parse(in, nullptr, false);
    CHECK(kept.is_object() && kept.contains("names") && kept.contains("file") && kept.contains("changes"));
    if (!kept.is_object()) return;
    for (const char* part : {"names", "file", "changes"}) {
        const bool same = kept.contains(part) && loraParityClose(kept[part], cases[part]);
        if (!same) std::cerr << "  lora_parity.json: \"" << part << "\" is not what the C++ gives\n";
        CHECK(same);
    }
}
