// The dataset of a LoRA training (src/train/): a folder of images and captions.
#include "TestSupport.hpp"

#include "import/PythonEnvManager.hpp"
#include "train/Captioning.hpp"
#include "train/EpochSheet.hpp"
#include "train/TrainRun.hpp"
#include "train/LoraTrainer.hpp"
#include "train/PickStep.hpp"
#include "train/TrainChecks.hpp"
#include "train/TrainDataset.hpp"
#include "train/TrainHistory.hpp"
#include "train/TrainImageFacts.hpp"
#include "train/TrainScreen.hpp"
#include "train/TrainSetup.hpp"
#include "train/TrainStep.hpp"

#include <chrono>
#include <functional>
#include <thread>

#ifndef _WIN32
#include <csignal>
#endif

#include <nlohmann/json.hpp>

namespace {

void put(const fs::path& file, const std::string& text) {
    std::ofstream(file, std::ios::binary) << text;
}

std::string textOf(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

} // namespace

void testTrainDataset(const fs::path& tmp) {
    using namespace train;
    const fs::path root   = tmp / "train_datasets";
    const fs::path source = tmp / "train_sources";
    fs::create_directories(root);
    fs::create_directories(source);

    // Which files are images: the script's four extensions, whatever the case.
    CHECK(isImageFile("a.png") && isImageFile("a.JPG") && isImageFile("b.jpeg") && isImageFile("c.WebP"));
    CHECK(!isImageFile("a.txt") && !isImageFile("a.gif") && !isImageFile("png") && !isImageFile("a.png.partial"));
    CHECK(captionPathOf("d/a.png") == fs::path("d/a.txt") && captionPathOf("d/a.b.jpeg") == fs::path("d/a.b.txt"));

    // A caption as the script reads it: no byte order mark, one line.
    CHECK(captionFromText("\xEF\xBB\xBFmira, red cape") == "mira, red cape");
    CHECK(captionFromText("  mira,\r\n red   cape\t\n\n") == "mira, red cape");
    CHECK(captionFromText("") == "" && captionFromText(" \r\n\t") == "" && captionFromText("\xEF\xBB\xBF\n") == "");
    CHECK(captionFromText("caf\xC3\xA9 au lait") == "caf\xC3\xA9 au lait");

    // The name of a dataset folder.
    CHECK(validDatasetName("mira") && validDatasetName("mira v2") && validDatasetName("h\xC3\xA9ro.1"));
    CHECK(!validDatasetName("") && !validDatasetName(".") && !validDatasetName(".."));
    CHECK(!validDatasetName("a/b") && !validDatasetName("a\\b") && !validDatasetName("a:b") && !validDatasetName("a?"));
    CHECK(!validDatasetName(" mira") && !validDatasetName("mira ") && !validDatasetName("mira.") && !validDatasetName("a\tb"));

    // A new dataset is an empty folder; one that is there is not taken.
    const fs::path folder = createDataset(root, "mira");
    CHECK(folder == root / "mira" && fs::is_directory(folder));
    CHECK(createDataset(root, "mira").empty() && createDataset(root, "a/b").empty());
    CHECK(readDataset(folder).images.empty() && readDataset(folder).folder == folder);
    CHECK(readDataset(root / "none").images.empty());

    // Adding copies the file, with its caption when one is given; the source stays.
    put(source / "b_run.png", "PNG-B");
    put(source / "a_idle.JPG", "JPG-A");
    put(source / "notes.txt", "not an image");
    const AddResult b = addImage(folder, source / "b_run.png", "  mira,\n running ");
    CHECK(b.ok() && b.file == folder / "b_run.png" && textOf(b.file) == "PNG-B");
    CHECK(textOf(folder / "b_run.txt") == "mira, running\n" && !fs::exists(folder / "b_run.txt.partial"));
    const AddResult a = addImage(folder, source / "a_idle.JPG");
    CHECK(a.ok() && a.file == folder / "a_idle.JPG" && !fs::exists(folder / "a_idle.txt"));
    CHECK(textOf(source / "b_run.png") == "PNG-B" && textOf(source / "a_idle.JPG") == "JPG-A");
    // What is refused, and nothing is written for it.
    CHECK(!addImage(folder, source / "notes.txt").ok() && !fs::exists(folder / "notes.txt"));
    CHECK(!addImage(folder, source / "gone.png").ok());
    CHECK(!addImage(root / "none", source / "b_run.png").ok() && !fs::exists(root / "none"));

    // The same name again takes another one: nothing is overwritten, and no
    // two images share a caption file, whatever their extension or case.
    put(source / "b_run.png", "PNG-B2");
    const AddResult b2 = addImage(folder, source / "b_run.png", "mira, again");
    CHECK(b2.ok() && b2.file == folder / "b_run_2.png" && textOf(folder / "b_run.png") == "PNG-B");
    CHECK(textOf(folder / "b_run_2.txt") == "mira, again\n" && textOf(folder / "b_run.txt") == "mira, running\n");
    fs::create_directories(source / "other");
    put(source / "other" / "B_RUN.webp", "WEBP-B");
    put(source / "other" / "a_idle.png", "PNG-A");
    CHECK(addImage(folder, source / "other" / "B_RUN.webp").file == folder / "B_RUN_3.webp");
    CHECK(addImage(folder, source / "other" / "a_idle.png").file == folder / "a_idle_2.png");
    // A caption file with no image keeps its name too.
    put(folder / "stray.txt", "left by hand");
    put(source / "stray.png", "PNG-S");
    CHECK(addImage(folder, source / "stray.png").file == folder / "stray_2.png");
    CHECK(textOf(folder / "stray.txt") == "left by hand");

    // Reading: the images of the folder itself, in the order of their names,
    // each with its caption or none.
    fs::create_directories(folder / "sub");
    put(folder / "sub" / "deep.png", "x");
    put(folder / "readme.md", "x");
    Dataset d = readDataset(folder);
    std::vector<std::string> names;
    for (const DatasetImage& image : d.images) names.push_back(image.name);
    CHECK((names == std::vector<std::string>{"B_RUN_3.webp", "a_idle.JPG", "a_idle_2.png", "b_run.png",
                                             "b_run_2.png", "stray_2.png"}));
    CHECK(d.find("b_run.png") && d.find("b_run.png")->caption == "mira, running" && d.find("b_run.png")->used());
    CHECK(d.find("a_idle.JPG") && !d.find("a_idle.JPG")->hasCaption() && !d.find("a_idle.JPG")->used());
    CHECK(!d.find("deep.png") && !d.find("stray.txt") && !d.find("b_run.PNG"));
    CHECK(d.usedCount() == 2 && d.withoutCaption() == 4);

    // A caption written afterwards; an empty one takes it away again, and the
    // file of an image is never touched.
    CHECK(writeCaption(folder / "a_idle.JPG", "\xEF\xBB\xBFmira,  standing\r\n"));
    CHECK(textOf(folder / "a_idle.txt") == "mira, standing\n");
    CHECK(readDataset(folder).find("a_idle.JPG")->caption == "mira, standing");
    CHECK(writeCaption(folder / "a_idle.JPG", "  \n"));
    CHECK(fs::exists(folder / "a_idle.txt") && textOf(folder / "a_idle.txt").empty());
    CHECK(!readDataset(folder).find("a_idle.JPG")->hasCaption() && textOf(folder / "a_idle.JPG") == "JPG-A");
    // A caption written by a Windows editor is read as the script reads it.
    put(folder / "a_idle.txt", "\xEF\xBB\xBFmira, standing\r\nby a lake\r\n");
    CHECK(readDataset(folder).find("a_idle.JPG")->caption == "mira, standing by a lake");

    // The tick: an image left out is not used, and the file says so.
    CHECK(!fs::exists(folder / kDatasetFile));
    CHECK(setLeftOut(folder, "b_run.png", true));
    d = readDataset(folder);
    CHECK(d.find("b_run.png")->leftOut && !d.find("b_run.png")->used() && d.find("b_run.png")->hasCaption());
    CHECK(d.usedCount() == 2 && !d.find("b_run_2.png")->leftOut);
    CHECK(!setLeftOut(folder, "nothing.png", true) && !setLeftOut(folder, "stray.txt", true));
    CHECK(setLeftOut(folder, "a_idle.JPG", true) && setLeftOut(folder, "b_run.png", true));
    nlohmann::json j = nlohmann::json::parse(textOf(folder / kDatasetFile));
    CHECK((j["leftOut"] == nlohmann::json::array({"a_idle.JPG", "b_run.png"})));
    CHECK(setLeftOut(folder, "b_run.png", false));
    d = readDataset(folder);
    CHECK(!d.find("b_run.png")->leftOut && d.find("a_idle.JPG")->leftOut && d.usedCount() == 2);
    CHECK(fs::exists(folder / "b_run.png") && fs::exists(folder / "a_idle.JPG"));   // a tick deletes nothing

    // The name of a file that is gone leaves the list at the next tick; what
    // else the file holds is kept; a file that cannot be read gives no tick.
    put(folder / kDatasetFile, R"({"leftOut": ["a_idle.JPG", "gone.png", 7], "note": "kept"})");
    CHECK(readDataset(folder).find("a_idle.JPG")->leftOut);
    CHECK(setLeftOut(folder, "b_run_2.png", true));
    j = nlohmann::json::parse(textOf(folder / kDatasetFile));
    CHECK((j["leftOut"] == nlohmann::json::array({"a_idle.JPG", "b_run_2.png"})) && j["note"] == "kept");
    put(folder / kDatasetFile, "{ not json");
    d = readDataset(folder);
    CHECK(d.images.size() == 6 && !d.find("a_idle.JPG")->leftOut && !d.find("b_run_2.png")->leftOut);
    put(folder / kDatasetFile, R"(["a_idle.JPG"])");
    CHECK(!readDataset(folder).find("a_idle.JPG")->leftOut);
    CHECK(setLeftOut(folder, "a_idle.JPG", true) && readDataset(folder).find("a_idle.JPG")->leftOut);
}

// ── What an image file says of itself ─────────────────────────────────────────
// The Train screen's rules (src/train/TrainScreen): which folder opens, the
// datasets opened last, the grid, the line of counts.
// ── Files given from outside: the chooser of several files, a drop ───────────
void testTrainIncoming(const fs::path& tmp) {
    using namespace train;
    const fs::path set = tmp / "incoming_set";
    const fs::path src = tmp / "incoming_src";
    const fs::path sub = src / "more";
    fs::create_directories(set);
    fs::create_directories(sub);
    put(src / "a.png", "A");
    put(src / "a.txt", "\xEF\xBB\xBFmira_tw,  standing\r\n");   // a byte order mark, blanks, a line end
    put(src / "b.JPG", "B");
    put(src / "c.webp", "C");
    put(src / "c.txt", "");                                     // an empty caption file
    put(src / "lonely.txt", "no image of this name");
    put(src / "notes.pdf", "x");
    put(sub / "a.png", "A2");                                   // the same name, another folder
    put(sub / "a.txt", "the other a");
    put(set / "old.png", "OLD");

    IncomingPlan plan = planIncoming(set, {src / "a.png", src / "a.txt", src / "b.JPG", src / "lonely.txt",
                                           src / "notes.pdf", sub, src / "missing.png", src / "a.png",
                                           set / "old.png", sub / "a.txt", sub / "a.png", src / "c.webp",
                                           src / "c.txt"});
    CHECK(plan.images.size() == 4);
    if (plan.images.size() == 4) {
        CHECK(plan.images[0] == (IncomingImage{src / "a.png", src / "a.txt"}));
        CHECK(plan.images[1] == (IncomingImage{src / "b.JPG", {}}));
        CHECK(plan.images[2] == (IncomingImage{sub / "a.png", sub / "a.txt"}));   // each a its own caption
        CHECK(plan.images[3] == (IncomingImage{src / "c.webp", src / "c.txt"}));
    }
    CHECK(plan.ignored == 3 && plan.folders == 1);   // lonely.txt, notes.pdf, the file that is not there; the folder
    CHECK(plan.alreadyThere == 1);
    CHECK(incomingNote(plan) == "3 files were not images and were left; 1 folder was left (only images are taken); "
                                "1 image is in this dataset already.");
    CHECK(incomingNote({}).empty());
    IncomingPlan one;
    one.ignored = 1;
    CHECK(incomingNote(one) == "1 file was not an image and was left.");
    one = {};
    one.alreadyThere = 2;
    CHECK(incomingNote(one) == "2 images are in this dataset already.");
    // A caption alone, the image not given: nothing.
    CHECK(planIncoming(set, {src / "a.txt"}).images.empty() && planIncoming(set, {src / "a.txt"}).ignored == 1);
    CHECK(planIncoming(set, {}).images.empty());

    const IncomingResult result = addIncoming(set, plan);
    CHECK(result.failed == 0 && result.firstError.empty());
    CHECK(result.added == (std::vector<std::string>{"a.png", "b.JPG", "a_2.png", "c.webp"}));
    CHECK(textOf(set / "a.png") == "A" && textOf(set / "a_2.png") == "A2" && textOf(set / "b.JPG") == "B");
    // The captions as the trainer reads them; none for an image given without one, nor for an empty file.
    // (writeCaption ends the file with a line end.)
    CHECK(textOf(set / "a.txt") == "mira_tw, standing\n" && textOf(set / "a_2.txt") == "the other a\n");
    CHECK(!fs::exists(set / "b.txt") && !fs::exists(set / "c.txt"));
    // The sources are as they were, and the image that was there too.
    CHECK(textOf(src / "a.png") == "A" && fs::exists(src / "a.txt") && textOf(set / "old.png") == "OLD");
    // A source that went away between the plan and the copy.
    fs::remove(src / "b.JPG");
    const IncomingResult again = addIncoming(set, planIncoming(set, {src / "c.webp"}));
    CHECK(again.added == (std::vector<std::string>{"c_2.webp"}));
    IncomingPlan gone;
    gone.images.push_back({src / "b.JPG", {}});
    const IncomingResult failed = addIncoming(set, gone);
    CHECK(failed.added.empty() && failed.failed == 1 && !failed.firstError.empty());
}

void testTrainScreen(const fs::path& tmp) {
    using namespace train;
    const fs::path root = tmp / "train_screen";
    const fs::path out  = root / "generated";
    const fs::path mira = root / "mira";
    fs::create_directories(out / "inside");
    fs::create_directories(mira);

    // The same folder written two ways.
    CHECK(sameFolder(mira, root / "mira/") && sameFolder(mira, root / "generated" / ".." / "mira"));
    CHECK(sameFolder(root / "gone", root / "gone/") && !sameFolder(mira, out));
    CHECK(!sameFolder("", "") && !sameFolder(mira, ""));

    // Any folder opens but the output folder itself; a folder inside it does.
    CHECK(openRefusal(mira, out).empty() && openRefusal(out / "inside", out).empty());
    CHECK(openRefusal(mira, "").empty());
    CHECK(openRefusal(out, out).find("output folder") != std::string::npos);
    CHECK(openRefusal(root / "generated/", out).find("output folder") != std::string::npos);
    CHECK(openRefusal(root / "gone", out).find("not there") != std::string::npos);
    CHECK(!openRefusal("", out).empty());
    // Opening wrote nothing.
    CHECK(fs::is_empty(mira));

    // The datasets opened last: the newest first, one line per folder, six kept.
    std::vector<std::string> recent;
    recent = withRecent(recent, "/d/a");
    recent = withRecent(recent, "/d/b");
    CHECK((recent == std::vector<std::string>{"/d/b", "/d/a"}));
    recent = withRecent(recent, "/d/a/");
    CHECK((recent == std::vector<std::string>{"/d/a/", "/d/b"}));
    CHECK(withRecent(recent, "") == recent);
    for (const char* f : {"/d/c", "/d/d", "/d/e", "/d/f", "/d/g"}) recent = withRecent(recent, f);
    // Seven were opened: the oldest ("/d/b") is gone.
    CHECK(recent.size() == kMaxRecentDatasets && recent.front() == "/d/g" && recent.back() == "/d/a/");

    // Under the caption field.
    CHECK(tokensLine(0) == "0 of 75 tokens" && tokensLine(75) == "75 of 75 tokens");
    CHECK(tokensLine(76) == "76 of 75 tokens: the training reads the first 75");
    CHECK(!tokensOver(75) && tokensOver(76));

    // Beside the length, and above the settings.
    {
        CheckReport r;
        CHECK(lengthNote(r) == "no image goes into the training");
        r.images = {"a.png", "b.png"}; r.steps = 2300; r.files = 10; r.seenTimes = 1150.0; r.timeText = "about 33 min";
        CHECK(lengthNote(r) == "each image is seen about 1150 times, about 33 min, 10 files");
        r.steps = 1; r.files = 1; r.seenTimes = 0.5; r.timeText = "about 31 s";
        CHECK(lengthNote(r) == "each image is seen about 1 time, about 31 s, 1 file");
        CHECK(usedLine(r, 3) == "2 of 3 images go into the training");
        CHECK(usedLine(CheckReport{}, 1) == "0 of 1 image goes into the training");
    }
    // The time of a run: what is left only once steps were made.
    CHECK(runTimeText(40.0, 0.0, 0, 2300) == aboutDuration(40.0).substr(6) + " so far");
    CHECK(runTimeText(240.0, 200.0, 230, 2300)
          == aboutDuration(240.0).substr(6) + " so far, " + aboutDuration(1800.0) + " left");
    CHECK(runTimeText(100.0, 90.0, 10, 10).find("left") == std::string::npos);

    // The line of counts: never silent about what is not used.
    CHECK(countsLine(readDataset(mira)) == "No image in this folder (.png, .jpg, .jpeg, .webp)");
    put(mira / "01.png", "x");
    put(mira / "01.txt", "mira, standing");
    CHECK(countsLine(readDataset(mira)) == "1 image: 1 used");
    put(mira / "02.png", "x");
    put(mira / "03.jpg", "x");
    put(mira / "03.txt", "mira, sitting");
    CHECK(countsLine(readDataset(mira)) == "3 images: 2 used, 1 without a caption (not used)");
    CHECK(setLeftOut(mira, "03.jpg", true));
    CHECK(countsLine(readDataset(mira)) == "3 images: 1 used, 1 without a caption (not used), 1 taken out");
    // The next image without a caption, going round; none other: kNoCell.
    {
        const Dataset d = readDataset(mira);   // 01 with, 02 without, 03 with
        CHECK(nextWithoutCaption(d, 0) == 1 && nextWithoutCaption(d, 2) == 1);
        CHECK(nextWithoutCaption(d, 1) == kNoCell);
        CHECK(nextWithoutCaption(Dataset{}, 0) == kNoCell);
    }
    // An image without a caption that is also ticked out is counted once.
    CHECK(setLeftOut(mira, "02.png", true));
    CHECK(countsLine(readDataset(mira)) == "3 images: 1 used, 1 without a caption (not used), 1 taken out");

    // What the grid says of each: 01 used, 02 without a caption (its tick out
    // does not count), 03 taken out.
    {
        const Dataset d = readDataset(mira);
        CHECK(markOf(d.images[0]) == ImageMark::Used && markOf(d.images[1]) == ImageMark::NoCaption
              && markOf(d.images[2]) == ImageMark::LeftOut);
        CHECK(captionLine(d.images[1]) == "Needs a caption");
        CHECK(captionLine(d.images[0]) == d.images[0].caption && !d.images[0].caption.empty());
    }

    // A dataset is shown by its folder's name.
    CHECK(datasetName("/d/kael") == "kael" && datasetName("/d/kael/") == "kael");
    CHECK(datasetName((root / "h\xC3\xA9ro").string()) == "h\xC3\xA9ro");

    // A new one goes beside the one opened last; none opened: nowhere yet.
    CHECK(newDatasetRoot({}).empty());
    CHECK(newDatasetRoot({mira.string(), out.string()}) == root);
    CHECK(newDatasetRoot({(root / "mira/").string()}) == root);
    // Its name: a folder that can be made, and is not there.
    CHECK(newDatasetRefusal(root, "kael").empty());
    CHECK(newDatasetRefusal(root, "mira").find("already") != std::string::npos);
    CHECK(newDatasetRefusal(root, "").find("Type a name") != std::string::npos);
    CHECK(newDatasetRefusal(root, "a/b").find("cannot be named") != std::string::npos);
    CHECK(newDatasetRefusal(root, "kael.").find("cannot be named") != std::string::npos);
    CHECK(newDatasetRefusal(root / "gone", "kael").find("no folder") != std::string::npos);
    CHECK(newDatasetRefusal({}, "kael").find("no folder") != std::string::npos);
    CHECK(datasetNameRefusal("kael").empty() && !datasetNameRefusal("a:b").empty());
    CHECK(!fs::exists(root / "kael"));   // asking makes nothing

    // After an add.
    CHECK(addedLine(3, 0, "", "kael") == "3 images added to kael");
    CHECK(addedLine(1, 0, "", "kael") == "1 image added to kael");
    CHECK(addedLine(2, 1, "it is gone", "kael") == "2 images added to kael; 1 not copied: it is gone");
    CHECK(addedLine(0, 2, "it is gone", "kael") == "0 images added to kael; 2 not copied: it is gone");
    CHECK(addedLine(0, 0, "", "kael").empty());
}

void testTrainCaptioning() {
    using namespace train;
    const auto image = [](std::string name, std::string caption) {
        DatasetImage i;
        i.file    = name;
        i.name    = std::move(name);
        i.caption = std::move(caption);
        return i;
    };
    Dataset d;
    d.images = {image("01.png", "kael, standing"), image("02.png", ""), image("03.png", "kael, sitting"),
                image("04.png", "")};

    // Where the step opens: the first without a caption, else the first.
    CHECK(firstToCaption(d) == 1);
    Dataset all = d;
    all.images[1].caption = all.images[3].caption = "x";
    CHECK(firstToCaption(all) == 0 && firstToCaption(Dataset{}) == kNoCell);
    CHECK(positionLine(2, 23) == "3 of 23");

    Captioning c;
    CHECK(!c.isOpen() && !c.changed() && c.next(d) == kNoCell && c.previous(d) == kNoCell);
    CHECK(!c.open(d, 4) && !c.isOpen());
    CHECK(c.open(d, 0) && c.name() == "01.png" && c.typed() == "kael, standing" && !c.changed());

    // The buttons: none before the first, none after the last; the next
    // without a caption goes round.
    CHECK(c.previous(d) == kNoCell && c.next(d) == 1 && c.nextWithout(d) == 1);
    CHECK(c.open(d, 3) && c.next(d) == kNoCell && c.previous(d) == 2 && c.nextWithout(d) == 1);
    CHECK(c.open(d, 1) && c.nextWithout(d) == 3);
    CHECK(c.open(all, 0) && all.images.size() == 4 && c.nextWithout(all) == kNoCell);

    // Typing: a change only when the caption read is another; what is written
    // is as the trainer reads it.
    CHECK(c.open(d, 0));
    c.type("kael, standing  ");
    CHECK(!c.changed());
    c.type("kael,\n standing, cloak ");
    CHECK(c.changed() && c.toWrite() == "kael, standing, cloak");
    // Escape: the file's caption back, then nothing to put back.
    CHECK(c.restore() && c.typed() == "kael, standing" && !c.changed() && !c.restore());
    c.type("kael, standing, cloak");
    c.written();
    CHECK(!c.changed() && c.onDisk() == "kael, standing, cloak" && !c.restore());
    // An empty field is a caption taken away.
    c.type("  ");
    CHECK(c.changed() && c.toWrite().empty());

    // The folder read again: the image found by its name where it is now.
    CHECK(c.open(d, 2));
    Dataset moved = d;
    moved.images.insert(moved.images.begin(), image("00.png", ""));
    CHECK(c.follow(moved) && c.index() == 3 && c.name() == "03.png");
    // Its caption changed on disk: taken when nothing was typed...
    moved.images[3].caption = "kael, sitting, hat";
    CHECK(c.follow(moved) && c.typed() == "kael, sitting, hat" && !c.changed());
    // ...kept as typed when something was.
    c.type("mine");
    moved.images[3].caption = "theirs";
    CHECK(c.follow(moved) && c.typed() == "mine" && c.onDisk() == "theirs" && c.changed());
    // Gone: closed.
    moved.images.erase(moved.images.begin() + 3);
    CHECK(!c.follow(moved) && !c.isOpen());
    CHECK(!c.follow(d));
}

void testPickStep() {
    using namespace train;

    // The training shown: the one asked for when it has files, else the first that has.
    std::vector<RunEntry> runs(3);
    runs[0].name = "none";  runs[0].files = 0;
    runs[1].name = "kael";  runs[1].files = 10;
    runs[2].name = "mira";  runs[2].files = 4;
    CHECK(pickedRun(runs, "") == 1 && pickedRun(runs, "mira") == 2 && pickedRun(runs, "none") == 1
          && pickedRun(runs, "gone") == 1);
    CHECK(pickedRun({}, "kael") == kNoRun && pickedRun({runs[0]}, "") == kNoRun);

    // Why the sheet cannot be made, in order.
    SheetFacts facts{"A LoRA training is using the graphics card.", 1, false, "", true, ""};
    CHECK(whyNotSheet(facts) == "A LoRA training is using the graphics card.");
    facts.cardHeld.clear();
    CHECK(whyNotSheet(facts) == "A sheet needs two files of the training or more.");
    facts.files = 10;
    CHECK(whyNotSheet(facts) == "Nothing says which model it was trained on.");
    facts.modelId = "animagine";
    CHECK(whyNotSheet(facts) == "The model it was trained on (animagine) is not in the model list.");
    facts.modelThere = true;
    CHECK(whyNotSheet(facts) == "Its sheet is being made.");
    facts.sheetGoing = false;
    CHECK(whyNotSheet(facts) == "Write the sheet's prompt first.");
    facts.prompt = " \t";
    CHECK(whyNotSheet(facts) == "Write the sheet's prompt first.");
    facts.prompt = "kael_tw, standing";
    CHECK(whyNotSheet(facts).empty());

    // Why a file cannot be put in the list.
    UseFacts use{-1, 2, true, true};
    CHECK(whyNotUse(use) == "A training is running.");
    use.training = false;
    CHECK(whyNotUse(use) == "Pick an image first.");
    use.picked = 2;
    CHECK(whyNotUse(use) == "That file is the one in the LoRA list.");
    use.picked = 3;
    CHECK(whyNotUse(use) == "A job is running: the file can be put in the LoRA list once it has ended.");
    use.jobOnCard = false;
    CHECK(whyNotUse(use).empty());
    use.kept = kNoEpoch;
    use.picked = 0;
    CHECK(whyNotUse(use).empty());

    // The words.
    const std::vector<EpochFile> epochs{{1, 3, "kael-000001.safetensors"}, {2, 3, "kael-000002.safetensors"},
                                        {3, 3, "kael.safetensors"}};
    CHECK(keptLine("kael", false, kNoEpoch, epochs) == "No LoRA named \"kael\" in the LoRA list.");
    CHECK(keptLine("kael", true, kNoEpoch, epochs) == "The LoRA kael in the LoRA list is none of these files.");
    CHECK(keptLine("kael", true, 2, epochs) == "In the LoRA list: file 3 of 3 (the last).");
    CHECK(useAsk("kael", true, 1, epochs[0]).empty() && useAsk("kael", false, kNoEpoch, epochs[0]).empty());
    CHECK(useAsk("kael", true, kNoEpoch, epochs[0])
          == "The LoRA kael in the list is none of these files: replace it with file 1 of 3?");
    CHECK(usedLine("kael", epochs[1]) == "kael is now file 2 of 3 (the LoRA list).");
    CHECK(undoneLine("kael", epochs[2]) == "kael is file 3 of 3 (the last) again.");
    CHECK(whyNotTry(false, true) == "It is not in the LoRA list."
          && whyNotTry(true, false) == "The model it was trained on is not in the model list." && whyNotTry(true, true).empty());
    GenerationParams params;
    params.numSteps      = 28;
    params.guidanceScale = 5.0f;
    params.width         = 832;
    params.height        = 1216;
    CHECK(willLine(params, true).starts_with("The images will be made with 28 steps, guidance 5, ")
          && willLine(params, true).ends_with(", 832 x 1216 (Create's settings)."));
    CHECK(willLine(params, false).ends_with(" (the model's own steps and guidance)."));
    CHECK(madeLine("").empty() && madeLine("28 steps, seed 777") == "These images: 28 steps, seed 777.");
    CHECK(sheetEndLine(SheetEndKind::Done, false, 3, 3, "loras/kael_epochs/kael_sheet.png")
          == "The file with all of them side by side is loras/kael_epochs/kael_sheet.png.");
    CHECK(sheetEndLine(SheetEndKind::Stopped, false, 1, 3, {}) == "1 of 3 images were made before the stop.");
    CHECK(sheetEndLine(SheetEndKind::Failed, false, 2, 3, {}) == "2 of 3 images were made.");
    CHECK(sheetEndLine(SheetEndKind::Stopped, true, 0, 3, {}).starts_with("The sheet made before is shown again"));
}

void testTrainStep() {
    using namespace train;

    // The fields a dataset opens with: the free name, the length of the
    // preset; the trigger word, the preset and the model of its last training.
    Form first = firstForm("kael_2", std::nullopt);
    CHECK(first.name == "kael_2" && first.trigger.empty() && first.preset == Preset::Character
          && first.length == "2300" && first.modelId.empty());
    RunRecord last;
    last.trigger = "kael_tw";
    last.preset  = "outfit";
    last.modelId = "animagine";
    first = firstForm("kael_3", last);
    CHECK(first.trigger == "kael_tw" && first.preset == Preset::OutfitOrObject && first.modelId == "animagine"
          && first.length == std::to_string(numbersOf(Preset::OutfitOrObject).steps));
    last.preset = "";
    CHECK(firstForm("", last).preset == Preset::Character && firstForm("", last).name.empty());

    // After a training: the next free name where the field still named it.
    CHECK(nameAfterRun(first, "kael_3", "kael_4") == "kael_4");
    CHECK(nameAfterRun(first, "kael_2", "kael_4") == "kael_3");   // another training's name: kept
    CHECK(nameAfterRun(first, "kael_3", "") == "kael_3");

    // The length as typed.
    CHECK(stepsTyped("") == 0 && stepsTyped("  ") == 0 && stepsTyped("2300") == 2300 && stepsTyped(" 2,300 ") == 2300);
    CHECK(!stepsTyped("0") && !stepsTyped("-5") && !stepsTyped("12a") && !stepsTyped("1.5") && !stepsTyped("100001"));
    CHECK(stepsTyped("100000") == kMaxSteps);
    CHECK(lengthRefusal("10").empty() && lengthRefusal("ten") == "The length is a number of steps, from 1 to 100,000.");
    Form form{" kael ", " kael_tw ", Preset::OutfitOrObject, "10", "m"};
    Settings settings = settingsOf(form);
    CHECK(settings.name == "kael" && settings.trigger == "kael_tw" && settings.preset == Preset::OutfitOrObject
          && settings.steps == 10);
    form.length = "";
    CHECK(settingsOf(form).steps == 0);

    // The model shown.
    const std::vector<std::string> sdxl{"a", "b", "c"};
    CHECK(modelFor(sdxl, "b", "c") == "b" && modelFor(sdxl, "gone", "c") == "c" && modelFor(sdxl, "", "sd15") == "a");
    CHECK(modelFor({}, "b", "c").empty());

    // Start: the first reason.
    CheckReport ready;
    CheckReport blocked;
    blocked.blockers.push_back({Finding::LightPackages, "The training needs the CUDA Python packages."});
    StartFacts facts;
    facts.model  = true;
    facts.length = "2300";
    facts.report = &ready;
    CHECK(whyNotStart(facts).empty());
    facts.report = &blocked;
    CHECK(whyNotStart(facts) == "The training needs the CUDA Python packages.");
    facts.checking = true;
    CHECK(whyNotStart(facts) == "The checks are not done yet.");
    facts.length = "x";
    CHECK(whyNotStart(facts) == lengthRefusal("x"));
    facts.model = false;
    CHECK(whyNotStart(facts) == "Import an SDXL model first.");
    facts.jobOnCard = true;
    CHECK(whyNotStart(facts) == kCardHeld);
    facts.otherTask = "An import is running.";
    CHECK(whyNotStart(facts) == "An import is running.");
    facts.training = true;
    CHECK(whyNotStart(facts) == "A training is running.");
    StartFacts none;
    none.model  = true;
    none.length = "5";
    CHECK(whyNotStart(none) == "The checks are not done yet.");

    // The rows of the checks.
    CHECK((rowOf(CheckMark::Warning, "2 images have no caption and are not used: a.png, b.png")
           == CheckRow{CheckMark::Warning, "2 images have no caption and are not used", "a.png, b.png"}));
    CHECK((rowOf(CheckMark::Blocker, "The LoRA needs a name.") == CheckRow{CheckMark::Blocker, "The LoRA needs a name.", ""}));
    CHECK(rowOf(CheckMark::Blocker, "The model's original file is no longer there: C:\\m\\a.safetensors").detail
          == "C:\\m\\a.safetensors");
    CheckInput in;
    in.dataset.images.resize(3);
    in.checkpointFound = true;
    in.checkpointPath  = "/m/animagine.safetensors";
    in.cudaPackages    = true;
    in.card            = {true, "card", 12288, 1024};
    CheckReport report;
    report.images = {"a.png", "b.png"};
    report.warnings.push_back({Finding::NoCaption, "1 image has no caption and is not used: c.png"});
    std::vector<CheckRow> rows = checkRows(in, report);
    CHECK(rows.size() == 5 && rows[0].mark == CheckMark::Warning && rows[0].detail == "c.png");
    CHECK(rows[1].mark == CheckMark::Fine && rows[1].line == usedLine(report, 3));
    CHECK(rows[2].line == "The model's original file is there" && rows[2].detail == "/m/animagine.safetensors");
    CHECK(rows[3].line == "The CUDA Python packages are installed");
    CHECK(rows[4].line == "The graphics card is free" && rows[4].detail == "11.0 GB of 12.0 GB free");
    // A job holds the card: it is not said to be free.
    rows = checkRows(in, report, true);
    CHECK(rows.size() == 4 && rows[3].line == "The CUDA Python packages are installed");
    // What was said of a thing has no tick of its own.
    report.blockers.push_back({Finding::LightPackages, "The training needs the CUDA Python packages."});
    report.warnings.push_back({Finding::CardBusy, "Only 1 GB of the card is free."});
    report.images.clear();
    in.card.detected = false;
    rows = checkRows(in, report);
    CHECK(rows.size() == 4 && rows[0].mark == CheckMark::Blocker && rows[3].line == "The model's original file is there");

    // A run.
    CHECK(runLine(RunPhase::Loading, 0, 0, "") == "Loading the model");
    CHECK(runLine(RunPhase::Preparing, 0, 0, "") == "Preparing the Python packages");
    CHECK(runLine(RunPhase::Training, 460, 2300, "4 min so far, about 29 min left")
          == "Step 460 of 2,300 · 4 min so far, about 29 min left");
    CHECK(runLine(RunPhase::Training, 3000, 2300, "") == "Step 2,300 of 2,300");
    CHECK(runShare(RunPhase::Training, 1150, 2300) == 0.5 && runShare(RunPhase::Loading, 0, 2300) < 0
          && runShare(RunPhase::Training, 0, 2300) < 0);
    EndWords end = endWords(RunEnd::Done, "kael", "/l/kael_epochs", 10, "");
    CHECK(end.title == "kael is trained" && end.text.find("/l/kael_epochs") != std::string::npos);
    end = endWords(RunEnd::Stopped, "kael", "/l/kael_epochs", 1, "");
    CHECK(end.title == "Training stopped"
          && end.text == "1 file was written before the stop; they stay in /l/kael_epochs. A LoRA named kael in the "
                         "list is as it was.");
    CHECK(endWords(RunEnd::Failed, "kael", "/f", 0, "out of memory").text == "out of memory");

    // The earlier trainings.
    RunEntry run;
    run.name      = "kael";
    run.inList    = true;
    run.files     = 10;
    run.bytes     = 1288490188;
    run.fileBytes = 891289600;
    CHECK(canRemoveFiles(run) && deleteAsk(run) == "Delete kael and its LoRA, " + sizeText(run.bytes) + "?");
    CHECK(removeFilesAsk(run) == "Remove its 10 files, " + sizeText(run.fileBytes) + "? The LoRA stays.");
    run.inList = false;
    CHECK(!canRemoveFiles(run) && deleteAsk(run) == "Delete kael, " + sizeText(run.bytes) + "?");
    run.inList = true;
    run.files  = 0;
    CHECK(!canRemoveFiles(run));
    RemovedRun removed;
    removed.files = 12;
    removed.bytes = run.bytes;
    CHECK(removedLine("kael", RunRemoval::Everything, removed) == "kael deleted: 12 files, " + sizeText(run.bytes));
    removed.folderLeft = true;
    CHECK(removedLine("kael", RunRemoval::Everything, removed).ends_with("its folder is left: it holds files that are not the training's"));
    CHECK(removedLine("kael", RunRemoval::FilesOnly, removed).starts_with("The files of kael removed: 12 files"));
    removed.failed = {"/l/kael_epochs/a.safetensors"};
    CHECK(removedLine("kael", RunRemoval::FilesOnly, removed).ends_with("1 could not be removed (in use, or protected): /l/kael_epochs/a.safetensors"));
}

void testTrainImageFacts(const fs::path& tmp) {
    using namespace train;
    const auto be32 = [](unsigned v) {
        return std::string{char(v >> 24), char(v >> 16), char(v >> 8), char(v)};
    };
    const auto be16 = [](unsigned v) { return std::string{char(v >> 8), char(v)}; };
    const auto le16 = [](unsigned v) { return std::string{char(v), char(v >> 8)}; };
    const auto le24 = [](unsigned v) { return std::string{char(v), char(v >> 8), char(v >> 16)}; };
    const std::string zeros(16, '\0');

    // PNG: the IHDR chunk comes first.
    const std::string png = std::string("\x89PNG\r\n\x1A\n") + be32(13) + "IHDR" + be32(832) + be32(1216) + zeros;
    CHECK((imageSizeFromHeader(png) == ImageSize{832, 1216}));
    CHECK(!imageSizeFromHeader(png.substr(0, 20)).known());
    CHECK(!imageSizeFromHeader(std::string("\x89PNG\r\n\x1A\n") + be32(13) + "IDAT" + be32(8) + be32(8)).known());
    CHECK(!imageSizeFromHeader(std::string("\x89PNG\r\n\x1A\n") + be32(13) + "IHDR" + be32(0) + be32(8)).known());

    // JPEG: the frame header comes after other segments, one of them long.
    const std::string app0 = std::string("\xFF\xE0") + be16(16) + std::string(14, 'x');
    const std::string exif = std::string("\xFF\xE1") + be16(3002) + std::string(3000, 'x');
    const std::string sof  = std::string("\xFF\xC0") + be16(17) + "\x08" + be16(768) + be16(1024) + zeros;
    const std::string sof2 = std::string("\xFF\xC2") + be16(17) + "\x08" + be16(600) + be16(400) + zeros;
    CHECK((imageSizeFromHeader("\xFF\xD8" + app0 + sof) == ImageSize{1024, 768}));
    CHECK((imageSizeFromHeader("\xFF\xD8" + app0 + exif + "\xFF" + sof2) == ImageSize{400, 600}));   // a fill byte, progressive
    // A table segment (C4) is not a frame header; pixels before any is no size.
    const std::string dht = std::string("\xFF\xC4") + be16(6) + be16(9999) + be16(9999);
    CHECK((imageSizeFromHeader("\xFF\xD8" + dht + sof) == ImageSize{1024, 768}));
    CHECK(!imageSizeFromHeader("\xFF\xD8" + app0 + std::string("\xFF\xDA") + be16(4) + "xx" + sof).known());
    CHECK(!imageSizeFromHeader("\xFF\xD8" + app0 + sof.substr(0, 6)).known());
    CHECK(!imageSizeFromHeader("\xFF\xD8" + app0).known());

    // WebP: its three kinds.
    const std::string riff = std::string("RIFF") + be32(0) + "WEBP";
    const std::string vp8  = riff + "VP8 " + be32(0) + std::string("\x00\x00\x00\x9D\x01\x2A", 6) + le16(640) + le16(480);
    const std::string vp8x = riff + "VP8X" + be32(0) + std::string(4, '\0') + le24(1023) + le24(767);
    const unsigned    bits = (512 - 1) | (900 - 1) << 14;
    const std::string vp8l = riff + "VP8L" + be32(0) + "\x2F" + le16(bits & 0xFFFF) + le16(bits >> 16) + zeros;
    CHECK((imageSizeFromHeader(vp8) == ImageSize{640, 480}));
    CHECK((imageSizeFromHeader(vp8x) == ImageSize{1024, 768}));
    CHECK((imageSizeFromHeader(vp8l) == ImageSize{512, 900}));
    CHECK(!imageSizeFromHeader(riff + "VP8 " + be32(0) + std::string(10, '\0')).known());
    CHECK(!imageSizeFromHeader(riff + "ALPH" + zeros + zeros).known());

    CHECK(!imageSizeFromHeader("").known() && !imageSizeFromHeader("GIF89a" + zeros + zeros).known());

    // A file: its size, its length, and a hash that tells two files apart.
    const fs::path dir = tmp / "train_facts";
    fs::create_directories(dir);
    put(dir / "a.png", png);
    put(dir / "a_copy.png", png);
    put(dir / "b.png", png + "x");
    put(dir / "text.png", "not an image");
    const ImageFacts a = readImageFacts(dir / "a.png");
    CHECK((a.size == ImageSize{832, 1216}) && a.bytes == png.size() && a.hash != 0);
    CHECK(a.sameFileAs(readImageFacts(dir / "a_copy.png")) && !a.sameFileAs(readImageFacts(dir / "b.png")));
    const ImageFacts text = readImageFacts(dir / "text.png");
    CHECK(!text.size.known() && text.bytes == 12);
    const ImageFacts gone = readImageFacts(dir / "gone.png");
    CHECK(!gone.size.known() && gone.bytes == 0 && !gone.sameFileAs(gone));
    // A large file is hashed whole, and its header found in its first part.
    put(dir / "large.jpg", "\xFF\xD8" + app0 + sof + std::string(300000, 'p') + "end");
    put(dir / "large2.jpg", "\xFF\xD8" + app0 + sof + std::string(300000, 'p') + "enD");
    CHECK((readImageFacts(dir / "large.jpg").size == ImageSize{1024, 768}));
    CHECK(!readImageFacts(dir / "large.jpg").sameFileAs(readImageFacts(dir / "large2.jpg")));
}

// ── The checks before a training ──────────────────────────────────────────────
void testTrainChecks() {
    using namespace train;
    using F = Finding;

    // The trainer's own rules, as scripts/lora_train_rules.py has them.
    CHECK(captionWithTrigger("red cape, running", "mira") == "mira, red cape, running");
    CHECK(captionWithTrigger("red cape,  mira , running", " mira ") == "red cape,  mira , running");
    CHECK(captionWithTrigger("miranda, red cape", "mira") == "mira, miranda, red cape");
    CHECK(captionWithTrigger("red cape", "") == "red cape" && captionWithTrigger("", "mira") == "mira");
    const auto trained = [](int w, int h) { return trainedSize({w, h}); };
    CHECK((trained(832, 1216) == ImageSize{832, 1216}) && (trained(2048, 2048) == ImageSize{1024, 1024}));
    CHECK((trained(1536, 1024) == ImageSize{1216, 832}) && (trained(4000, 3000) == ImageSize{1152, 832}));
    CHECK((trained(1000, 1000) == ImageSize{960, 960}) && (trained(1025, 1023) == ImageSize{1024, 960}));
    CHECK((trained(300, 300) == ImageSize{256, 256}) && (trained(255, 900) == ImageSize{192, 896}));
    CHECK((trained(319, 5000) == ImageSize{256, 4032}) && (trained(3000, 500) == ImageSize{2496, 384}));
    CHECK(!trained(0, 100).known());

    CHECK(aboutDuration(12.4) == "about 12 s" && aboutDuration(0.2) == "about 1 s");
    CHECK(aboutDuration(1985.0) == "about 33 min" && aboutDuration(3600.0) == "about 1 h");
    CHECK(aboutDuration(8700.0) == "about 2 h 25 min");

    // A dataset of `n` images that all go in: 832 x 1216, a caption each.
    const auto input = [](int n) {
        CheckInput in;
        for (int i = 0; i < n; ++i) {
            DatasetImage image;
            image.name    = "img_" + std::to_string(100 + i) + ".png";
            image.caption = "standing, scene " + std::to_string(i);
            in.dataset.images.push_back(image);
            ImageFacts facts;
            facts.size  = {832, 1216};
            facts.bytes = 1000;
            facts.hash  = 7000 + static_cast<std::uint64_t>(i);
            in.facts.push_back(facts);
        }
        in.settings        = {"mira", "mira", Preset::Character};
        in.checkpointFound = true;
        in.cudaPackages    = true;
        in.card            = {true, "card", 12282, 600};
        in.systemFreeMb    = 20000;
        in.diskFreeMb      = 50000;
        in.countTokens     = [](const std::string& text) {   // a stand-in: one token per word
            return static_cast<int>(std::count(text.begin(), text.end(), ' ')) + 1;
        };
        return in;
    };

    // The run that was measured: 23 images, 2,300 steps, about 33 minutes; nothing to say.
    CheckReport r = checkTraining(input(23));
    CHECK(r.canStart() && r.blockers.empty() && r.warnings.empty());
    CHECK(r.images.size() == 23 && r.images.front() == "img_100.png" && r.steps == 2300);
    CHECK(r.timeText == "about 33 min");

    // What cannot be passed, each alone.
    const auto blockedBy = [&](F finding, const std::function<void(CheckInput&)>& change) {
        CheckInput in = input(23);
        change(in);
        const CheckReport report = checkTraining(in);
        return !report.canStart() && report.blockers.size() == 1 && report.blockers[0].finding == finding
            && !report.blockers[0].text.empty();
    };
    CHECK(blockedBy(F::NameNotValid, [](CheckInput& in) { in.settings.name = ""; }));
    CHECK(blockedBy(F::NameNotValid, [](CheckInput& in) { in.settings.name = "a/b"; }));
    CHECK(blockedBy(F::NotSdxl, [](CheckInput& in) { in.modelType = ModelType::SD15; }));
    CHECK(blockedBy(F::NotSdxl, [](CheckInput& in) { in.modelType.reset(); }));   // a family the app does not know
    CHECK(blockedBy(F::CheckpointMissing, [](CheckInput& in) { in.checkpointFound = false; }));
    // The original file is there and is not what the trainer can load.
    for (const auto kind : {train::CheckpointKind::NotSafetensors, train::CheckpointKind::Lora, train::CheckpointKind::Vae,
                            train::CheckpointKind::ControlNet, train::CheckpointKind::NotKnown})
        CHECK(blockedBy(F::CheckpointNotAModel, [kind](CheckInput& in) { in.checkpointKind = kind; }));
    CHECK(blockedBy(F::CheckpointOtherFamily, [](CheckInput& in) { in.checkpointFamily = ModelType::SD15; }));
    CHECK(checkTraining([&] { CheckInput in = input(23); in.checkpointFamily = ModelType::SDXL; return in; }()).canStart());
    // A file that is not there is said once, whatever is left in the kind.
    CHECK(blockedBy(F::CheckpointMissing, [](CheckInput& in) {
        in.checkpointFound = false;
        in.checkpointKind  = train::CheckpointKind::Lora;
    }));
    {
        CheckInput in = input(23);
        in.checkpointPath = "D:\\models\\mira.safetensors";
        in.checkpointKind = train::CheckpointKind::Lora;
        CHECK(checkTraining(in).blockers[0].text == "The model's original file is a LoRA, not a model: D:\\models\\mira.safetensors");
        in.checkpointKind   = train::CheckpointKind::Checkpoint;
        in.checkpointFamily = ModelType::SD15;
        CHECK(checkTraining(in).blockers[0].text
              == "The model's original file is of another family (SD 1.5, the model is SDXL): D:\\models\\mira.safetensors");
    }
    CHECK(blockedBy(F::LightPackages, [](CheckInput& in) { in.cudaPackages = false; }));
    CHECK(blockedBy(F::DatasetIsOutputFolder, [](CheckInput& in) { in.datasetIsOutputFolder = true; }));
    CHECK(blockedBy(F::NoUsableImage, [](CheckInput& in) { in.dataset.images.clear(); in.facts.clear(); }));
    CHECK(blockedBy(F::NoUsableImage, [](CheckInput& in) {
        for (DatasetImage& image : in.dataset.images) image.caption.clear();
    }));
    {
        CheckInput in = input(23);
        in.checkpointFound = false;
        in.checkpointPath  = "C:\\models\\animagine.safetensors";
        CHECK(checkTraining(in).blockers[0].text.find("animagine.safetensors") != std::string::npos);
        in.modelType = ModelType::SD15;
        in.cudaPackages = false;
        CHECK(checkTraining(in).blockers.size() == 3);   // each is said
    }

    // What is only said, each alone: the training can still start.
    const auto saidOnly = [&](F finding, int n, const std::function<void(CheckInput&)>& change) {
        CheckInput in = input(n);
        change(in);
        const CheckReport report = checkTraining(in);
        return report.canStart() && report.warnings.size() == 1 && report.warnings[0].finding == finding;
    };
    // Images that do not go in: no caption, not readable, too small for the trainer.
    {
        CheckInput in = input(23);
        in.dataset.images[2].caption.clear();
        in.dataset.images[5].caption.clear();
        const CheckReport report = checkTraining(in);
        CHECK(report.canStart() && report.warnings.size() == 1 && report.warnings[0].finding == F::NoCaption);
        CHECK(report.warnings[0].text == "2 images have no caption and are not used: img_102.png, img_105.png");
        CHECK(report.images.size() == 21 && report.steps == 2300);
        CHECK(std::find(report.images.begin(), report.images.end(), "img_102.png") == report.images.end());
    }
    CHECK(saidOnly(F::NotReadable, 23, [](CheckInput& in) { in.facts[1].size = {}; }));
    CHECK(saidOnly(F::NotReadable, 23, [](CheckInput& in) { in.facts.pop_back(); }));
    CHECK(saidOnly(F::TooSmallToTrain, 23, [](CheckInput& in) { in.facts[1].size = {255, 900}; }));
    CHECK(checkTraining([&] { CheckInput in = input(23); in.facts[1].size = {255, 900}; return in; }()).images.size() == 22);
    // An image the user ticked out is his choice: not used, nothing said.
    {
        CheckInput in = input(23);
        in.dataset.images[0].leftOut = true;
        in.dataset.images[1].leftOut = true;
        in.dataset.images[1].caption.clear();
        const CheckReport report = checkTraining(in);
        CHECK(report.warnings.empty() && report.images.size() == 21 && report.images.front() == "img_102.png");
    }

    // The number of images, against what is usual for the preset.
    CHECK(saidOnly(F::TooFewImages, 5, [](CheckInput&) {}));
    CHECK(saidOnly(F::TooFewImages, 14, [](CheckInput&) {}));
    CHECK(checkTraining(input(15)).warnings.empty() && checkTraining(input(30)).warnings.empty());
    CHECK(saidOnly(F::TooManyImages, 31, [](CheckInput&) {}));
    r = checkTraining(input(100));
    // The length does not follow the number of images: the preset's 2,300
    // steps for 100 images as for 23, and only how often each is seen changes.
    CHECK(r.has(F::TooManyImages) && r.steps == 2300 && r.timeText == "about 33 min");
    CHECK(r.seenTimes == 23.0 && r.files == 10);
    r = checkTraining(input(23));
    CHECK(r.steps == 2300 && r.seenTimes == 100.0 && r.files == 10);
    {   // a length of the user's: the steps as given, a file a step under ten
        CheckInput in = input(23);
        in.settings.steps = 10;
        r = checkTraining(in);
        CHECK(r.steps == 10 && r.files == 10 && r.timeText == "about 39 s");
        in.settings.steps = 4;
        r = checkTraining(in);
        CHECK(r.steps == 4 && r.files == 4 && r.seenTimes < 1.0);
        in.settings.steps = 4600;
        CHECK(checkTraining(in).steps == 4600 && checkTraining(in).seenTimes == 200.0);
        in.settings.steps = -5;
        CHECK(checkTraining(in).steps == 2300);
        // the disk: the files of the run, not always ten
        in.settings.steps = 2;
        in.diskFreeMb = 2 * kEpochFileMb + kDiskMarginMb;
        CHECK(!checkTraining(in).has(F::DiskShort));
        in.diskFreeMb -= 1;
        CHECK(checkTraining(in).has(F::DiskShort));
    }
    CHECK(stepsOf({"a", "", Preset::Character, 0}) == 2300 && stepsOf({"a", "", Preset::OutfitOrObject, 300}) == 300);
    CHECK(filesOf(2300) == 10 && filesOf(10) == 10 && filesOf(3) == 3 && filesOf(0) == 0);
    CHECK(checkTraining(input(5)).warnings[0].text.find("may not be good") != std::string::npos);

    // Captions: too long with the trigger word counted, all the same, no trigger word.
    CHECK(saidOnly(F::CaptionTooLong, 23, [](CheckInput& in) {
        std::string caption;
        for (int i = 0; i < 75; ++i) caption += (i ? " w" : "w");   // 75 words: 76 with the trigger word
        in.dataset.images[3].caption = caption;
    }));
    {
        CheckInput in = input(23);
        std::string caption = "mira,";
        for (int i = 0; i < 74; ++i) caption += " w";               // 75 words, the trigger word among them
        in.dataset.images[3].caption = caption;
        CHECK(checkTraining(in).warnings.empty());
        in.countTokens = nullptr;                                   // no tokenizer: the lengths are not checked
        in.dataset.images[3].caption += " and many more words than the encoder reads";
        CHECK(checkTraining(in).warnings.empty());
    }
    CHECK(saidOnly(F::CaptionsAllTheSame, 23, [](CheckInput& in) {
        for (DatasetImage& image : in.dataset.images) image.caption = "mira, standing";
    }));
    CHECK(saidOnly(F::NoTriggerWord, 23, [](CheckInput& in) { in.settings.trigger = "  "; }));

    // Images: small ones, the same file twice.
    CHECK(saidOnly(F::SmallImages, 23, [](CheckInput& in) { in.facts[4].size = {512, 768}; }));
    CHECK(checkTraining([&] { CheckInput in = input(23); in.facts[4].size = {768, 1024}; return in; }()).warnings.empty());
    {
        CheckInput in = input(23);
        in.facts[9] = in.facts[2];
        const CheckReport report = checkTraining(in);
        CHECK(report.warnings.size() == 1 && report.warnings[0].finding == F::SameFileTwice);
        CHECK(report.warnings[0].text == "1 image is the same file as another one: img_109.png");
        CHECK(report.images.size() == 23);   // said, and still used
        // Twice the same file, one of them without a caption: nothing is used twice.
        in.dataset.images[2].caption.clear();
        CHECK(!checkTraining(in).has(F::SameFileTwice));
    }

    // The card, the system memory, the disk; nothing said of what is not known.
    CHECK(saidOnly(F::CardSmall, 23, [](CheckInput& in) { in.card = {true, "card", 6144, 300}; }));
    CHECK(saidOnly(F::CardBusy, 23, [](CheckInput& in) { in.card = {true, "card", 12282, 9000}; }));
    CHECK(saidOnly(F::SystemMemoryShort, 23, [](CheckInput& in) { in.systemFreeMb = 6000; }));
    CHECK(saidOnly(F::DiskShort, 23, [](CheckInput& in) { in.diskFreeMb = 900; }));
    CHECK(saidOnly(F::LoraExists, 23, [](CheckInput& in) { in.loraExists = true; }));
    {
        // The sheet of that name goes with the LoRA: said in the same line, and only then.
        CheckInput in = input(23);
        in.loraExists = true;
        CHECK(checkTraining(in).warnings.size() == 1
              && checkTraining(in).warnings[0].text == "A LoRA named \"" + in.settings.name + "\" is already there: it will be replaced.");
        in.sheetExists = true;
        CHECK(checkTraining(in).warnings.size() == 1
              && checkTraining(in).warnings[0].text == "A LoRA named \"" + in.settings.name
                     + "\" is already there: it will be replaced, and the sheet made of its files removed.");
        // The files of its training go too, and a start then needs a yes.
        in.runFilesExist = true;
        CHECK(checkTraining(in).warnings.size() == 1 && checkTraining(in).replaces() && checkTraining(in).canStart()
              && checkTraining(in).warnings[0].text == "A LoRA named \"" + in.settings.name
                     + "\" is already there: it will be replaced, and the files of its training and their sheet removed.");
        in.sheetExists = false;
        CHECK(checkTraining(in).warnings[0].text == "A LoRA named \"" + in.settings.name
                     + "\" is already there: it will be replaced, and the files of its training removed.");
        // A training stopped before its end: files, no LoRA.
        in.loraExists = false;
        CHECK(checkTraining(in).replaces()
              && checkTraining(in).warnings[0].text == "A training named \"" + in.settings.name
                     + "\" was already started: the files of its training will be removed.");
        in.runFilesExist = false;
        in.sheetExists   = true;
        CHECK(checkTraining(in).warnings.empty() && !checkTraining(in).replaces());
        // The same things as words for a line that asks first (the command
        // line's refusal without --replace); none when the name is free.
        CHECK(whatReplacingTakes(in).empty());
        in.runFilesExist = true;
        CHECK(whatReplacingTakes(in) == "removes the files of its training and their sheet");
        in.loraExists = true;
        CHECK(whatReplacingTakes(in) == "replaces the LoRA and removes the files of its training and their sheet");
        in.sheetExists = false;
        CHECK(whatReplacingTakes(in) == "replaces the LoRA and removes the files of its training");
        in.runFilesExist = false;
        CHECK(whatReplacingTakes(in) == "replaces the LoRA");
        in.sheetExists = true;
        CHECK(whatReplacingTakes(in) == "replaces the LoRA and removes the sheet made of its files");
    }
    {
        CheckInput in = input(23);
        in.card = {};
        in.systemFreeMb = -1;
        in.diskFreeMb   = -1;
        CHECK(checkTraining(in).warnings.empty());
        in.card = {true, "card", 12282, 12282 - 7912};   // just what is needed with the margin
        in.systemFreeMb = 9000;
        in.diskFreeMb   = 86 * 10 + 200;
        CHECK(checkTraining(in).warnings.empty());
    }

    // Several at once are all said, the blockers apart from the rest.
    {
        CheckInput in = input(8);
        in.cudaPackages = false;
        in.dataset.images[0].caption.clear();
        in.loraExists = true;
        const CheckReport report = checkTraining(in);
        CHECK(!report.canStart() && report.blockers.size() == 1 && report.warnings.size() == 3);
        CHECK(report.has(F::LightPackages) && report.has(F::NoCaption) && report.has(F::TooFewImages)
              && report.has(F::LoraExists) && !report.has(F::CardBusy));
        CHECK(report.steps == 2300 && report.timeText == "about 33 min");
    }
}

// ── A run of the training script: its files, its arguments, its lines ─────────
// The model's original file, read by its header (TrainSetup).
void testTrainCheckpointFile(const fs::path& tmp) {
    using namespace train;
    const fs::path dir = tmp / "train_checkpoint";
    fs::create_directories(dir);
    const auto tensor = [](const std::string& name, const std::string& shape = "[1]") {
        return "\"" + name + R"(":{"dtype":"F16","shape":)" + shape + R"(,"data_offsets":[0,2]})";
    };
    const auto file = [&](const std::string& name, const std::string& tensors) {
        writeSafetensors(dir / name, "{" + tensors + "}", "xx");
        return readCheckpointFile(dir / name);
    };
    const std::string unet = tensor("model.diffusion_model.input_blocks.0.0.weight");

    // A checkpoint of each family, by the names of its parts.
    CheckpointFile f = file("xl.safetensors", unet + "," + tensor("conditioner.embedders.1.model.ln_final.weight"));
    CHECK(f.kind == CheckpointKind::Checkpoint && f.family == ModelType::SDXL);
    f = file("15.safetensors", unet + "," + tensor("cond_stage_model.transformer.text_model.final_layer_norm.weight"));
    CHECK(f.kind == CheckpointKind::Checkpoint && f.family == ModelType::SD15);

    // What is a safetensors file and not a model.
    std::string lora;
    for (int i = 0; i < 3; ++i)
        lora += std::string(i ? "," : "") + tensor("lora_unet_b" + std::to_string(i) + ".lora_up.weight") + ","
              + tensor("lora_unet_b" + std::to_string(i) + ".lora_down.weight");
    CHECK(file("lora.safetensors", lora).kind == CheckpointKind::Lora);
    CHECK(file("vae.safetensors", tensor("encoder.conv_in.weight") + "," + tensor("decoder.conv_in.weight")).kind
          == CheckpointKind::Vae);
    CHECK(file("cn.safetensors", tensor("control_model.input_hint_block.0.weight")).kind == CheckpointKind::ControlNet);
    f = file("other.safetensors", tensor("some.tensor"));
    CHECK(f.kind == CheckpointKind::NotKnown && !f.family);

    // What is not a safetensors file, whatever its name: a pickle, nothing, no file.
    put(dir / "old.ckpt", std::string("\x80\x02}q\x00(X\x0a\x00\x00\x00state_dict", 20) + std::string(200, 'p'));
    CHECK(readCheckpointFile(dir / "old.ckpt").kind == CheckpointKind::NotSafetensors);
    put(dir / "named.safetensors", "PK\x03\x04 a zip of pickles" + std::string(200, 'p'));
    CHECK(readCheckpointFile(dir / "named.safetensors").kind == CheckpointKind::NotSafetensors);
    put(dir / "empty.safetensors", "");
    CHECK(readCheckpointFile(dir / "empty.safetensors").kind == CheckpointKind::NotSafetensors);
    CHECK(readCheckpointFile(dir / "nowhere.safetensors").kind == CheckpointKind::NotSafetensors);
}

void testTrainRun() {
    using namespace train;
    using Kind = OutputLine::Kind;
    const fs::path loras = fs::path("loras");

    CHECK(loraFile(loras, "mira") == loras / "mira.safetensors");
    CHECK(epochsFolder(loras, "mira") == loras / "mira_epochs");
    CHECK(runOutputFile(loras, "mira") == loras / "mira_epochs" / "mira.safetensors");
    CHECK(imageListFile(loras, "mira") == loras / "mira_epochs" / "images.txt");
    CHECK(trainLogFile(loras, "mira v2") == loras / "mira v2_epochs" / "train.log");
    CHECK(imageListText({"a.png", "b 2.jpg"}) == "a.png\nb 2.jpg\n" && imageListText({}).empty());

    TrainRequest request;
    request.checkpoint    = fs::path("ckpt") / "animagine.safetensors";
    request.datasetFolder = fs::path("datasets") / "mira";
    request.images        = {"a.png"};
    request.loraDir       = loras;
    request.settings      = {"mira", "mira_tw", Preset::Character};
    const std::vector<std::string> expected{
        (fs::path("scripts") / "train_lora.py").string(),
        "--checkpoint", (fs::path("ckpt") / "animagine.safetensors").string(),
        "--images", (fs::path("datasets") / "mira").string(),
        "--image-list", (loras / "mira_epochs" / "images.txt").string(),
        "--output", (loras / "mira_epochs" / "mira.safetensors").string(),
        "--rank", "16", "--alpha", "8", "--lr", "0.0001", "--steps", "2300",
        "--trigger", "mira_tw"};
    CHECK(scriptArguments(request, fs::path("scripts") / "train_lora.py") == expected);
    request.settings.trigger.clear();
    const auto noTrigger = scriptArguments(request, "train_lora.py");
    CHECK(noTrigger.size() == expected.size() - 2 && noTrigger.back() == "2300");
    // The length of the settings is the one the script is given.
    request.settings.steps = 10;
    request.settings.trigger = "mira_tw";
    const auto shortRun = scriptArguments(request, "train_lora.py");
    CHECK(shortRun.size() == expected.size());
    CHECK(shortRun[shortRun.size() - 4] == "--steps" && shortRun[shortRun.size() - 3] == "10");

    // The script's lines.
    CHECK((parseOutputLine("PROGRESS:loading") == OutputLine{Kind::Loading, 0, 0, ""}));
    CHECK((parseOutputLine("PROGRESS:caching\r") == OutputLine{Kind::Caching, 0, 0, ""}));
    CHECK((parseOutputLine("PROGRESS:training:50/2300") == OutputLine{Kind::Training, 50, 2300, ""}));
    CHECK((parseOutputLine("PROGRESS:training:2300/2300\r\n") == OutputLine{Kind::Training, 2300, 2300, ""}));
    CHECK((parseOutputLine("PROGRESS:saved:C:\\loras\\mira_epochs\\mira-000001.safetensors")
           == OutputLine{Kind::Saved, 0, 0, "C:\\loras\\mira_epochs\\mira-000001.safetensors"}));
    CHECK((parseOutputLine("PROGRESS:done") == OutputLine{Kind::Done, 0, 0, ""}));
    CHECK((parseOutputLine("ERROR:no caption file (.txt) for: a.png")
           == OutputLine{Kind::Error, 0, 0, "no caption file (.txt) for: a.png"}));
    CHECK((parseOutputLine("step 50/2300  epoch 1  loss 0.0931  0.85 s/step")
           == OutputLine{Kind::Text, 0, 0, "step 50/2300  epoch 1  loss 0.0931  0.85 s/step"}));
    // A progress line that is not understood is not shown, and moves nothing.
    for (const char* line : {"PROGRESS:training:", "PROGRESS:training:5", "PROGRESS:training:a/b",
                             "PROGRESS:training:7/5", "PROGRESS:training:5/0", "PROGRESS:training:-1/5",
                             "PROGRESS:saved:", "PROGRESS:sampling", "PROGRESS:"})
        CHECK(parseOutputLine(line).kind == Kind::Progress);
    CHECK(parseOutputLine("").kind == Kind::Text && parseOutputLine(" PROGRESS:done").kind == Kind::Text);
}

// ── The trainings that were run ───────────────────────────────────────────────

void testTrainHistory(const fs::path& tmp) {
    using namespace train;
    const fs::path loras   = tmp / "history_loras";
    const fs::path dataset = tmp / "history_data" / "kael";
    fs::create_directories(loras);
    fs::create_directories(dataset);

    // The record: written and read back; what is missing is "not known".
    RunRecord record;
    record.dataset = dataset.string();
    record.modelId = "animagine-xl-4.0";
    record.trigger = "kael_tw";
    record.preset  = "character";
    record.steps   = 2300;
    record.images  = 34;
    record.started = "2026-12-10 14:32";
    CHECK(recordFromText(recordText(record)) == record);
    record.outcome   = RunOutcome::Stopped;
    record.stepsMade = 460;
    record.seconds   = 420;
    CHECK(recordFromText(recordText(record)) == record);
    CHECK(!recordFromText("").has_value() && !recordFromText("[1]").has_value() && !recordFromText("{ half").has_value());
    CHECK(recordFromText("{}") == RunRecord{});
    CHECK(recordFromText(R"({"steps":"many","images":-3,"outcome":"exploded","dataset":7})") == RunRecord{});
    CHECK(timeText(0).size() == 19 && timeText(0)[4] == '-' && timeText(0)[10] == ' ' && timeText(0)[13] == ':' && timeText(0)[16] == ':');
    {
        TrainRequest request;
        request.datasetFolder = dataset;
        request.images        = {"a.png", "b.png"};
        request.settings      = {"kael", "kael_tw", Preset::OutfitOrObject, 10};
        request.modelId       = "noob";
        const RunRecord made = recordOf(request, "2026-12-10 09:00");
        CHECK(made.dataset == dataset.string() && made.modelId == "noob" && made.trigger == "kael_tw");
        CHECK(made.preset == "outfit" && made.steps == 10 && made.images == 2 && made.started == "2026-12-10 09:00");
        CHECK(made.outcome == RunOutcome::Unknown && made.stepsMade == 0);
    }

    // A run from before the record: the command at the top of its log.
    {
        const RunRecord old = recordFromLogCommand(
            "$ C:\\py\\python.exe C:\\app\\scripts\\train_lora.py --checkpoint D:\\my models\\a.safetensors "
            "--images D:\\comic strip\\lora\\kael\\dataset --image-list D:\\l\\kael_epochs\\images.txt "
            "--output D:\\l\\kael_epochs\\kael.safetensors --rank 16 --alpha 8 --lr 0.0001 --steps 2300 --trigger kael tw");
        CHECK(old.dataset == "D:\\comic strip\\lora\\kael\\dataset" && old.steps == 2300 && old.trigger == "kael tw");
        const RunRecord plain = recordFromLogCommand("$ python train_lora.py --images /d/kael --image-list x --output y --steps 10");
        CHECK(plain.dataset == "/d/kael" && plain.steps == 10 && plain.trigger.empty());
        CHECK(recordFromLogCommand("$ python train_lora.py --images /d/kael --image-list x").steps == 0);
        CHECK(recordFromLogCommand("3 images x 10 repeats --images /d --image-list x") == RunRecord{});
        CHECK(recordFromLogCommand("") == RunRecord{});
    }

    // The texts.
    CHECK(sizeText(0) == "0 MB" && sizeText(5000) == "under 1 MB" && sizeText(85ull * 1024 * 1024) == "85 MB");
    CHECK(sizeText(935ull * 1024 * 1024) == "935 MB" && sizeText(1288490189ull) == "1.2 GB");
    CHECK(groupedNumber(0) == "0" && groupedNumber(460) == "460" && groupedNumber(2300) == "2,300"
          && groupedNumber(1234567) == "1,234,567");
    {
        RunEntry run;
        CHECK(runFactsLine(run) == "nothing is known of this training");
        CHECK(runStateLine(run) == "no file, not in the LoRA list");
        run.record = record;
        run.record.outcome = RunOutcome::Done;
        run.recorded = true;
        run.when   = record.started;
        run.files  = 10;
        run.inList = true;
        run.kept   = "8 of 10";
        CHECK(runFactsLine(run) == "2026-12-10 14:32, 34 images, 2,300 steps, on animagine-xl-4.0");
        // A start kept to the second is shown to the minute.
        run.when = "2026-12-10 14:32:05";
        CHECK(runFactsLine(run) == "2026-12-10 14:32, 34 images, 2,300 steps, on animagine-xl-4.0");
        run.when = record.started;
        CHECK(runStateLine(run) == "in the LoRA list (file 8 of 10)");
        run.kept.clear();
        CHECK(runStateLine(run) == "10 files, in the LoRA list (none of these files)");
        run.files = 0;
        CHECK(runStateLine(run) == "in the LoRA list, its files removed");
        run.inList = false;
        run.files  = 2;
        run.record.outcome   = RunOutcome::Stopped;
        run.record.stepsMade = 460;
        CHECK(runStateLine(run) == "stopped at step 460 of 2,300, 2 files, not in the LoRA list");
        run.record.outcome = RunOutcome::Failed;
        run.files = 1;
        CHECK(runStateLine(run) == "failed at step 460 of 2,300, 1 file, not in the LoRA list");
        run.record.stepsMade = 0;
        run.files = 0;
        CHECK(runStateLine(run) == "failed before the first step, no file, not in the LoRA list");
        run.files = 1;
        run.record.outcome = RunOutcome::Unknown;
        CHECK(runStateLine(run) == "did not end, 1 file, not in the LoRA list");
        run.recorded = false;   // a run from before the record: nothing is said of its end
        CHECK(runStateLine(run) == "1 file, not in the LoRA list");
    }

    // The list. Nothing there, no folder.
    CHECK(listRuns(loras).empty() && listRuns(tmp / "history_nowhere").empty());

    // kael: a whole run of this dataset, its LoRA in the list (the last file).
    const auto safetensors = [](const fs::path& file, const std::string& epoch) {
        writeSafetensors(file, R"({"__metadata__":{"ss_epoch":")" + epoch + R"("}})", std::string(100, 'w'));
    };
    const fs::path kael = epochsFolder(loras, "kael");
    fs::create_directories(kael / "sheet");
    safetensors(kael / "kael-000001.safetensors", "1");
    safetensors(kael / "kael.safetensors", "2");
    safetensors(loras / "kael.safetensors", "2");
    put(kael / "sheet" / "kael-000001.png", "png");
    put(kael / "kael_sheet.png", "png");
    put(kael / "images.txt", "a.png\nb.png\n");
    put(kael / "train.log", "$ python\n");
    record.outcome   = RunOutcome::Done;
    record.stepsMade = 2300;
    CHECK(writeRunRecord(loras, "kael", record) && !fs::exists(kael / "run.json.partial"));
    CHECK(recordFromText(textOf(runRecordFile(loras, "kael"))) == record);

    // kael_2: the same dataset written another way, later, stopped; no LoRA.
    const fs::path kael2 = epochsFolder(loras, "kael_2");
    fs::create_directories(kael2);
    safetensors(kael2 / "kael_2-000001.safetensors", "1");
    RunRecord second = record;
    second.dataset   = (dataset / ".." / "kael" / "").string();
    second.started   = "2026-12-11 08:00";
    second.outcome   = RunOutcome::Stopped;
    second.stepsMade = 230;
    CHECK(writeRunRecord(loras, "kael_2", second));

    // old: from before the record, of this dataset by its log; older: its log
    // names no dataset; elsewhere: another dataset.
    const fs::path old = epochsFolder(loras, "old");
    fs::create_directories(old);
    put(old / "train.log", "$ python train_lora.py --images " + dataset.string() + " --image-list x --output y --steps 50\nmore\n");
    put(old / "images.txt", "a.png\nb.png\nc.png\n");
    // Its day is the one its log was last written: years ago here.
    fs::last_write_time(old / "train.log", fs::file_time_type::clock::now() - std::chrono::hours(24 * 365 * 5));
    const fs::path older = epochsFolder(loras, "older");
    fs::create_directories(older);
    safetensors(older / "older.safetensors", "9");
    const fs::path elsewhere = epochsFolder(loras, "elsewhere");
    fs::create_directories(elsewhere);
    RunRecord other = record;
    other.dataset = (tmp / "history_data" / "mira").string();
    CHECK(writeRunRecord(loras, "elsewhere", other));
    // What is no run: a folder of that name with nothing of a run, a LoRA from
    // elsewhere, a file named like a run's folder.
    fs::create_directories(loras / "mine_epochs");
    put(loras / "mine_epochs" / "notes.txt", "mine");
    safetensors(loras / "downloaded.safetensors", "1");
    put(loras / "file_epochs", "a file");
    fs::create_directories(loras / "_epochs");

    const std::vector<RunEntry> runs = listRuns(loras);
    std::vector<std::string> names;
    for (const RunEntry& run : runs) names.push_back(run.name);
    // The newest first; without a day, last. `old` has its log's day,
    // `elsewhere` shares kael's.
    CHECK((names == std::vector<std::string>{"kael_2", "elsewhere", "kael", "old", "older"}));
    const auto named = [&](const std::string& name) {
        for (const RunEntry& run : runs)
            if (run.name == name) return run;
        return RunEntry{};
    };
    {
        const RunEntry run = named("kael");
        CHECK(run.recorded && run.record == record && run.when == "2026-12-10 14:32");
        CHECK(run.files == 2 && run.inList && run.kept == "2 of 2 (the last)");
        CHECK(run.fileBytes == fs::file_size(kael / "kael.safetensors") * 2 + 6);
        CHECK(run.bytes == run.fileBytes + fs::file_size(loras / "kael.safetensors") + fs::file_size(kael / "images.txt")
                               + fs::file_size(kael / "train.log") + fs::file_size(kael / "run.json"));
        CHECK(runStateLine(run) == "in the LoRA list (file 2 of 2, the last)");
    }
    {
        const RunEntry run = named("kael_2");
        CHECK(run.recorded && run.files == 1 && !run.inList && run.kept.empty());
        CHECK(runStateLine(run) == "stopped at step 230 of 2,300, 1 file, not in the LoRA list");
        const RunEntry log = named("old");
        CHECK(!log.recorded && log.record.dataset == dataset.string() && log.record.steps == 50 && log.record.images == 3);
        CHECK(log.when.size() == 19 && log.files == 0 && !log.inList);
        const RunEntry bare = named("older");
        CHECK(!bare.recorded && bare.record == RunRecord{} && bare.when.empty() && bare.files == 1);
    }
    // Two trainings started in the same minute: the later one first, whatever
    // their names (QA pass 34: one that failed, then the one that followed). A
    // record of before, kept to the minute, counts as that minute's start.
    {
        const fs::path sameMinute = tmp / "history_order";
        fs::remove_all(sameMinute);
        RunRecord at = record;
        const auto started = [&](const std::string& name, const std::string& when) {
            fs::create_directories(epochsFolder(sameMinute, name));
            at.started = when;
            CHECK(writeRunRecord(sameMinute, name, at));
        };
        started("a_first", "2026-12-10 16:38:00");
        started("b_then", "2026-12-10 16:38:34");
        started("c_of_before", "2026-12-10 16:38");
        std::vector<std::string> order;
        for (const RunEntry& run : listRuns(sameMinute)) order.push_back(run.name);
        CHECK((order == std::vector<std::string>{"b_then", "a_first", "c_of_before"}));
    }
    // The page of a dataset: its own, then those of no known dataset.
    {
        const RunGroups groups = groupRuns(runs, dataset);
        CHECK(groups.ofDataset.size() == 3 && groups.unknown.size() == 1);
        if (groups.ofDataset.size() == 3 && groups.unknown.size() == 1) {
            CHECK(groups.ofDataset[0].name == "kael_2" && groups.ofDataset[1].name == "kael"
                  && groups.ofDataset[2].name == "old" && groups.unknown[0].name == "older");
        }
        const RunGroups none = groupRuns(runs, tmp / "history_data" / "nobody");
        CHECK(none.ofDataset.empty() && none.unknown.size() == 1);
    }

    // Removing. A name without a run's folder: nothing, whatever is in the
    // LoRA folder under it.
    CHECK(runFilesToRemove(loras, "downloaded", RunRemoval::Everything).empty());
    CHECK(runFilesToRemove(loras, "", RunRemoval::Everything).empty());
    CHECK(removeRun(loras, "downloaded", RunRemoval::Everything) == RemovedRun{});
    CHECK(fs::exists(loras / "downloaded.safetensors"));
    CHECK(removeRun(loras, "file", RunRemoval::Everything) == RemovedRun{} && fs::exists(loras / "file_epochs"));

    // Its files alone: the epochs and the sheet; the LoRA, the log, the list
    // of images and the record stay, and it is still in the list of the trainings.
    put(kael / "sheet" / "notes.txt", "kept");
    {
        const std::uintmax_t expected = named("kael").fileBytes;
        const RemovedRun removed = removeRun(loras, "kael", RunRemoval::FilesOnly);
        CHECK(removed.files == 4 && removed.bytes == expected && removed.failed.empty() && removed.folderLeft);
        CHECK(epochFiles(loras, "kael").empty() && !sheetExists(loras, "kael"));
        CHECK(fs::exists(loras / "kael.safetensors") && fs::exists(kael / "run.json") && fs::exists(kael / "train.log")
              && fs::exists(kael / "images.txt") && textOf(kael / "sheet" / "notes.txt") == "kept");
        const std::vector<RunEntry> after = listRuns(loras);
        const auto it = std::find_if(after.begin(), after.end(), [](const RunEntry& r) { return r.name == "kael"; });
        CHECK(it != after.end());
        if (it != after.end()) {
            CHECK(it->files == 0 && it->inList && it->fileBytes == 0);
            CHECK(runStateLine(*it) == "in the LoRA list, its files removed");
        }
    }
    // The training: everything the app wrote, the LoRA of the list with it.
    // The folder stays while a file that is not the training's is in it.
    {
        const RemovedRun removed = removeRun(loras, "kael", RunRemoval::Everything);
        CHECK(removed.files == 4 && removed.failed.empty() && removed.folderLeft);
        CHECK(!fs::exists(loras / "kael.safetensors") && !fs::exists(kael / "run.json") && !fs::exists(kael / "train.log"));
        CHECK(textOf(kael / "sheet" / "notes.txt") == "kept");
        CHECK(listRuns(loras).size() == 4);   // nothing of a run is left in it
    }
    {
        const RemovedRun removed = removeRun(loras, "kael_2", RunRemoval::Everything);
        CHECK(removed.files == 2 && removed.failed.empty() && !removed.folderLeft && !fs::exists(kael2));
        CHECK(removeRun(loras, "kael_2", RunRemoval::Everything) == RemovedRun{});
    }
    // The others are as they were.
    CHECK(fs::exists(loras / "downloaded.safetensors") && textOf(loras / "mine_epochs" / "notes.txt") == "mine"
          && fs::exists(older / "older.safetensors") && fs::exists(elsewhere / "run.json"));
}

// ── The runner, with a stand-in Python ────────────────────────────────────────
#ifndef _WIN32
// ── The sheet of the epochs ──────────────────────────────────────────────────
void testEpochSheet(const fs::path& tmp) {
    using namespace train;
    const fs::path loras = tmp / "sheet_loras";
    const fs::path run   = epochsFolder(loras, "mira");
    fs::create_directories(run);

    // No folder, an empty folder, no name.
    CHECK(epochFiles(loras, "nobody").empty());
    CHECK(epochFiles(loras, "mira").empty());
    CHECK(epochFiles(loras, "").empty());

    // The files of a run, in the order they were written: by number, the last
    // epoch at the end. What is not one of them is left.
    for (const char* file : {"mira-000002.safetensors", "mira-000010.safetensors", "mira-000001.safetensors",
                             "mira.safetensors", "mira-abc.safetensors", "mira-000003.png", "other-000001.safetensors",
                             "mira-.safetensors", "mira-000000.safetensors", "images.txt", "train.log"})
        put(run / file, "x");
    fs::create_directories(run / "mira-000004.safetensors");   // a folder of that name
    put(loras / "mira.safetensors", "x");                       // the LoRA of the list: not a file of the run
    const std::vector<EpochFile> files = epochFiles(loras, "mira");
    CHECK(files.size() == 4);
    if (files.size() == 4) {
        CHECK(files[0] == (EpochFile{1, 4, run / "mira-000001.safetensors"}));
        CHECK(files[1] == (EpochFile{2, 4, run / "mira-000002.safetensors"}));
        CHECK(files[2] == (EpochFile{3, 4, run / "mira-000010.safetensors"}));
        CHECK(files[3] == (EpochFile{4, 4, run / "mira.safetensors"}));
        CHECK(epochLabel(files[0]) == "1 of 4" && epochLabel(files[3]) == "4 of 4 (the last)");
        CHECK(sheetImageFile(loras, "mira", files[0]) == run / "sheet" / "mira-000001.png");
        CHECK(sheetImageFile(loras, "mira", files[3]) == run / "sheet" / "mira.png");
    }
    CHECK(epochLabel({1, 1, {}}) == "1 of 1");
    CHECK(sheetFile(loras, "mira") == run / "mira_sheet.png");
    // A run stopped early: the numbered files alone.
    fs::remove(run / "mira.safetensors");
    CHECK(epochFiles(loras, "mira").size() == 3 && epochFiles(loras, "mira").back().of == 3);
    // A name that starts another's: "mira" does not take the files of "mira-b".
    fs::create_directories(epochsFolder(loras, "mira-b"));
    put(epochsFolder(loras, "mira-b") / "mira-b-000001.safetensors", "x");
    CHECK(epochFiles(loras, "mira-b").size() == 1 && epochFiles(loras, "mira").size() == 3);

    CHECK(proposedSheetPrompt("mira_tw") == "mira_tw, standing, looking at viewer, simple background");
    CHECK(proposedSheetPrompt("  mira_tw ") == "mira_tw, standing, looking at viewer, simple background");
    CHECK(proposedSheetPrompt("") == "standing, looking at viewer, simple background");
    CHECK(proposedSheetPrompt("   ") == "standing, looking at viewer, simple background");

    // The settings of an image: the Generate screen's as they stand on the
    // LoRA's model, nothing of an Edit, a LoRA, hires, ControlNet or regions.
    SheetBasis basis;
    basis.panel.numSteps      = 28;
    basis.panel.guidanceScale = 5.f;
    basis.panel.sampler       = Sampler::EulerA;
    basis.panel.schedule      = NoiseSchedule::Normal;
    basis.panel.cfgRescale    = 0.7f;
    basis.panel.width         = 832;
    basis.panel.height        = 1216;
    basis.panel.numImages     = 4;
    basis.panel.contactSheet  = true;
    basis.panel.seed          = 5;
    basis.panel.loras         = {LoraEntry{"other.safetensors", 0.8f}};
    basis.panel.initImagePath = "source.png";
    basis.panel.strength      = 0.4f;
    basis.panel.maskPath      = "mask.png";
    basis.panel.hires.enabled = true;
    basis.panel.control.modelDir = "controlnets/canny";
    basis.panel.regions.resize(2);
    basis.sameModel = true;
    basis.panelSdxl = true;
    ModelDefaults own;
    own.numSteps      = 30;
    own.guidanceScale = 6.f;
    basis.defaults       = &own;
    basis.globalSteps    = 25;
    basis.globalGuidance = 7.f;
    GenerationParams p = sheetParams(basis, 777);
    CHECK(p.numSteps == 28 && p.guidanceScale == 5.f && p.sampler == Sampler::EulerA
          && p.schedule == NoiseSchedule::Normal && p.cfgRescale == 0.7f);
    CHECK(p.width == 832 && p.height == 1216 && p.seed == 777 && p.numImages == 1 && !p.contactSheet);
    CHECK(p.loras.empty() && p.initImagePath.empty() && p.strength == 1.f && p.maskPath.empty());
    CHECK(!p.hires.enabled && !p.control.enabled() && p.regions.empty());
    CHECK(sheetSettingsLine(p) == "28 steps, guidance 5, Euler a, 832 x 1216");
    // The screen on another SDXL model: the steps and guidance the LoRA's
    // model would get there, the size as it stands.
    basis.sameModel = false;
    p = sheetParams(basis, 1);
    CHECK(p.numSteps == 30 && p.guidanceScale == 6.f && p.width == 832 && p.height == 1216
          && p.sampler == Sampler::EulerA);
    own.numSteps = 0;                    // the model has none of its own: the global ones
    own.guidanceScale = 0.f;
    p = sheetParams(basis, 1);
    CHECK(p.numSteps == 25 && p.guidanceScale == 7.f);
    basis.defaults = nullptr;
    CHECK(sheetParams(basis, 1).numSteps == 25);
    // The screen on an SD 1.5 model: its size is not an SDXL one.
    basis.panelSdxl = false;
    p = sheetParams(basis, 1);
    CHECK(p.width == 0 && p.height == 0);
    p.numSteps      = 1;
    p.guidanceScale = 5.5f;
    p.sampler       = Sampler::DpmPp2M;
    p.schedule      = NoiseSchedule::Karras;
    CHECK(sheetSettingsLine(p) == "1 step, guidance 5.5, DPM++ 2M Karras, the model's own size");

    // The seed of a sheet: the number of the field, else the one drawn.
    CHECK(sheetSeed("777", 42).value == 777 && !sheetSeed("777", 42).drawn);
    CHECK(sheetSeed("0", 42).value == 0 && !sheetSeed("0", 42).drawn);
    for (const char* none : {"", "-", "-5", "abc", "99999999999999999999"}) {
        CHECK(sheetSeed(none, 42).value == 42);
        CHECK(sheetSeed(none, 42).drawn);
    }

    // The settings of an image already made, from what its PNG records.
    {
        gallery::GenerationRecord record;
        record.steps    = 28;
        record.cfg      = 5.f;
        record.sampler  = "euler_a";
        record.schedule = "normal";
        record.width    = 832;
        record.height   = 1216;
        record.seed     = 777;
        CHECK(madeSettingsLine(record) == "28 steps, guidance 5, Euler a, 832 x 1216, seed 777");
        record.sampler = "of a later version";   // not known here: as an image without the key
        record.schedule.clear();
        record.steps = 1;
        record.cfg   = 7.5f;
        CHECK(madeSettingsLine(record) == "1 step, guidance 7.5, DPM++ 2M Karras, 832 x 1216, seed 777");
        CHECK(madeSettingsLine(tmp / "no_such_image.png").empty());
        put(tmp / "not_an_image.png", "x");
        CHECK(madeSettingsLine(tmp / "not_an_image.png").empty());
    }

    // What a LoRA file says of itself, the file the list has, keeping another.
    {
        const auto lora = [](const fs::path& file, const std::string& epoch, const std::string& word) {
            const std::string header = R"({"__metadata__":{"ss_epoch":")" + epoch + R"(","imagegen.trigger_word":")"
                                     + word + R"(","count":3},"t":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})";
            writeSafetensors(file, header, "xx");
        };
        const fs::path kdir = tmp / "keep_loras";
        const fs::path krun = epochsFolder(kdir, "mira");
        fs::create_directories(krun);
        lora(krun / "mira-000001.safetensors", "1", "mira_tw");
        lora(krun / "mira-000002.safetensors", "2", "mira_tw");
        lora(krun / "mira.safetensors", "3", "mira_tw");
        const std::vector<EpochFile> kept = epochFiles(kdir, "mira");
        CHECK(kept.size() == 3);

        CHECK(safetensorsHeaderText(krun / "mira.safetensors").find("ss_epoch") != std::string::npos);
        CHECK(safetensorsHeaderText(krun / "nothing.safetensors").empty());
        put(krun / "short.bin", "abc");
        put(krun / "liar.bin", std::string("\xff\xff\xff\xff\x00\x00\x00\x00", 8) + "{}");   // a length past the file
        CHECK(safetensorsHeaderText(krun / "short.bin").empty() && safetensorsHeaderText(krun / "liar.bin").empty());
        const auto meta = safetensorsMetadata(krun / "mira-000002.safetensors");
        CHECK(meta.size() == 2 && meta.at("ss_epoch") == "2");   // the number is not a text: left out
        CHECK(safetensorsMetadata(krun / "short.bin").empty());
        CHECK(triggerWordOf(krun / "mira.safetensors") == "mira_tw");
        CHECK(triggerWordOf(krun / "short.bin").empty());
        writeSafetensors(krun / "plain.bin", R"({"t":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})", "xx");
        CHECK(triggerWordOf(krun / "plain.bin").empty());
        fs::remove(krun / "short.bin");
        fs::remove(krun / "liar.bin");
        fs::remove(krun / "plain.bin");

        if (kept.size() == 3) {
            // No LoRA of that name in the list yet.
            CHECK(keptEpoch(kdir, "mira", kept) == kNoEpoch);
            // As a training leaves it: a copy of the last.
            fs::copy_file(krun / "mira.safetensors", kdir / "mira.safetensors");
            CHECK(keptEpoch(kdir, "mira", kept) == 2);
            // Keeping the first: the list's file is its bytes, the run's files stay.
            CHECK(keepEpoch(kdir, "mira", kept[0]).empty());
            CHECK(textOf(kdir / "mira.safetensors") == textOf(krun / "mira-000001.safetensors"));
            CHECK(keptEpoch(kdir, "mira", kept) == 0);
            CHECK(!fs::exists(kdir / "mira.safetensors.partial") && epochFiles(kdir, "mira").size() == 3);
            CHECK(keepEpoch(kdir, "mira", kept[2]).empty() && keptEpoch(kdir, "mira", kept) == 2);
            // A file of the run that is gone: said, and the list's file is as it was.
            fs::remove(krun / "mira-000002.safetensors");
            CHECK(keepEpoch(kdir, "mira", kept[1]).find("no longer there") != std::string::npos);
            CHECK(keptEpoch(kdir, "mira", kept) == 2);
            // A LoRA of that name that is none of the run's.
            lora(kdir / "mira.safetensors", "9", "another");
            CHECK(keptEpoch(kdir, "mira", kept) == kNoEpoch);
        }

        CHECK(withTriggerWord("1boy, standing", "mira_tw") == "mira_tw, 1boy, standing");
        CHECK(withTriggerWord("1boy, mira_tw, standing", "mira_tw") == "1boy, mira_tw, standing");
        CHECK(withTriggerWord("(mira_tw:1.2), standing", " mira_tw ") == "(mira_tw:1.2), standing");
        CHECK(withTriggerWord("", "mira_tw") == "mira_tw" && withTriggerWord("  \n", "mira_tw") == "mira_tw");
        CHECK(withTriggerWord("1boy", "") == "1boy" && withTriggerWord("1boy", "  ") == "1boy");
    }

    // The job of one image.
    {
        SheetAsk ask;
        ask.model.id       = "animagine";
        ask.model.name     = "Animagine XL";
        ask.model.arch     = "sdxl";
        ask.model.onnxPath = fs::path("models") / "imported" / "animagine";
        ask.basis          = basis;
        ask.basis.sameModel = true;
        ask.basis.panelSdxl = true;
        ask.basis.negative  = "blurry, (lowres:1.2)";
        ModelDefaults withBoosters;
        withBoosters.negativePrompt  = "the model's negative";
        withBoosters.qualityBoosters = {"masterpiece", "mira_tw"};
        ask.basis.defaults = &withBoosters;
        ask.prompt = "mira_tw, standing";
        ask.seed   = 777;
        const SheetItem item{{3, 10, run / "mira-000003.safetensors"}, run / "sheet" / "mira-000003.png",
                             run / "sheet.new" / "mira-000003.png"};
        GenerationJob job = sheetJob(ask, item);
        CHECK(job.modelDir == ask.model.onnxPath.string() && job.outputPath == item.making.string());
        CHECK(job.params.seed == 777 && job.params.numImages == 1 && job.params.numSteps == 28);
        CHECK(job.params.loras == (std::vector<LoraEntry>{{item.epoch.file.string(), 1.0f}}));
        CHECK(job.params.initImagePath.empty() && !job.params.hires.enabled && !job.params.control.enabled());
        // The booster the prompt lacks is added once; the one it has is not doubled.
        CHECK(job.prompt.find("masterpiece") != std::string::npos);
        CHECK(job.prompt.find("mira_tw") == job.prompt.rfind("mira_tw"));
        CHECK(job.negativePrompt.find("blurry") != std::string::npos
              && job.negativePrompt.find("the model's negative") == std::string::npos);
        // The Generate screen on another model: the model's own negative prompt.
        ask.basis.sameModel = false;
        job = sheetJob(ask, item);
        CHECK(job.negativePrompt.find("the model's negative") != std::string::npos
              && job.negativePrompt.find("blurry") == std::string::npos);
        ask.basis.defaults = nullptr;
        job = sheetJob(ask, item);
        CHECK(job.negativePrompt.empty() && job.prompt.find("masterpiece") == std::string::npos);
    }

    // ── Making the sheet, with stand-ins for the model and the drawing ───────
    using State = SheetEnd::State;
    put(run / "mira.safetensors", "x");
    const SheetRequest request = sheetRequest(loras, "mira", epochFiles(loras, "mira"));
    CHECK(request.items.size() == 4);
    CHECK(request.sheet == sheetFile(loras, "mira") && request.sheetMaking == run / "sheet.new" / "mira_sheet.png");
    CHECK(request.items[0].image == sheetImageFile(loras, "mira", request.items[0].epoch)
          && request.items[0].making == run / "sheet.new" / "mira-000001.png");
    CHECK(!sheetIsWhole(request));
    // An image left by an earlier sheet: made again, not taken as it is.
    fs::create_directories(run / "sheet");
    put(request.items[0].image, "old");

    std::vector<std::string> sheetOf;
    std::string              sheetAt;
    const SheetWriter writer = [&](const std::vector<std::string>& images, const std::string& sheet) {
        sheetOf = images;
        sheetAt = sheet;
        put(sheet, "sheet");
    };
    const auto making = [](std::string text) {
        return [text](std::size_t, const SheetItem& item, const std::stop_token&) {
            put(item.making, text);
            return std::string();
        };
    };
    const std::stop_source never;
    {
        std::vector<std::size_t> asked;
        const SheetEnd end = makeEpochSheet(request, [&](std::size_t index, const SheetItem& item, const std::stop_token&) {
            asked.push_back(index);
            put(item.making, "image of " + item.epoch.file.filename().string());
            return std::string();
        }, writer, never.get_token());
        CHECK(end.state == State::Done && end.status.empty() && !end.keptEarlier);
        CHECK((asked == std::vector<std::size_t>{0, 1, 2, 3}));
        CHECK(textOf(request.items[0].image) == "image of mira-000001.safetensors");
        // Made beside, then put in place: nothing is left where it was made.
        CHECK(sheetOf.size() == 4 && sheetAt == request.sheetMaking.string() && textOf(request.sheet) == "sheet");
        if (sheetOf.size() == 4) CHECK(sheetOf[3] == request.items[3].making.string());
        CHECK(end.images.size() == 4 && end.images[3] == request.items[3].image);
        CHECK(!fs::exists(run / "sheet.new") && sheetIsWhole(request));
        // Refused, touching nothing: one image compares nothing; not said where it is made.
        const SheetEnd one = makeEpochSheet({{request.items[0]}, request.sheet, request.sheetMaking}, making("x"), writer,
                                            never.get_token());
        CHECK(one.state == State::Failed && one.status == "A sheet needs two files of the training or more.");
        SheetRequest nowhere = request;
        nowhere.items[1].making.clear();
        CHECK(makeEpochSheet(nowhere, making("x"), writer, never.get_token()).state == State::Failed);
        CHECK(sheetIsWhole(request) && textOf(request.items[0].image) == "image of mira-000001.safetensors");
    }
    {
        // The third image fails: the run stops there, the two made stay, no sheet.
        fs::remove(request.sheet);
        sheetOf.clear();
        const SheetEnd end = makeEpochSheet(request, [](std::size_t, const SheetItem& item, const std::stop_token&) {
            if (item.epoch.number == 3) return std::string("the card is full");
            put(item.making, "image");
            return std::string();
        }, writer, never.get_token());
        CHECK(end.state == State::Failed);
        CHECK(end.status == "Image 3 of 4 could not be made: the card is full");
        CHECK(end.images.size() == 2 && sheetOf.empty() && !fs::exists(request.sheet));
        // Nothing of the sheet before is left past the failure: no mix of two sheets.
        CHECK(!fs::exists(request.items[2].image) && !fs::exists(request.items[3].image));
    }
    {
        // Nothing went wrong, but no file: said, not taken for an image.
        const SheetEnd end = makeEpochSheet(request, [](std::size_t, const SheetItem&, const std::stop_token&) {
            return std::string();
        }, writer, never.get_token());
        CHECK(end.state == State::Failed && end.status == "Image 1 of 4 could not be made: no image was written");
    }
    {
        // An image maker that throws, and a sheet that cannot be written.
        const SheetEnd thrown = makeEpochSheet(request,
            [](std::size_t, const SheetItem&, const std::stop_token&) -> std::string { throw std::runtime_error("boom"); },
            writer, never.get_token());
        CHECK(thrown.state == State::Failed && thrown.status.find("boom") != std::string::npos);
        const SheetEnd noSheet = makeEpochSheet(request, making("image"),
            [](const std::vector<std::string>&, const std::string&) { throw std::runtime_error("disk full"); },
            never.get_token());
        CHECK(noSheet.state == State::Failed
              && noSheet.status == "The images are made, but the sheet could not be written: disk full");
        CHECK(noSheet.images.size() == 4);
    }
    // Stopped during the second image (the stand-in asks the stop itself).
    const auto stoppingAt2 = [](std::stop_source& source, std::string text) {
        return [&source, text](std::size_t, const SheetItem& item, const std::stop_token&) {
            if (item.epoch.number == 2) {
                source.request_stop();
                return std::string();
            }
            put(item.making, text);
            return std::string();
        };
    };
    {
        // The first stays, no sheet, not an error.
        sheetOf.clear();
        std::stop_source source;
        const SheetEnd end = makeEpochSheet(request, stoppingAt2(source, "image"), writer, source.get_token());
        CHECK(end.state == State::Stopped && end.status.empty() && !end.keptEarlier);
        CHECK(end.images.size() == 1 && sheetOf.empty());
        // Asked before the first image: nothing is made.
        const SheetEnd before = makeEpochSheet(request, making("x"), writer, source.get_token());
        CHECK(before.state == State::Stopped && before.images.empty());
    }
    {
        // A whole sheet made before: a run that ends before its last image
        // leaves it as it was and drops its own images.
        CHECK(makeEpochSheet(request, making("first"), writer, never.get_token()).state == State::Done);
        CHECK(sheetIsWhole(request));

        std::stop_source source;
        const SheetEnd stopped = makeEpochSheet(request, stoppingAt2(source, "second"), writer, source.get_token());
        CHECK(stopped.state == State::Stopped && stopped.keptEarlier && stopped.images.empty());
        CHECK(sheetIsWhole(request) && !fs::exists(run / "sheet.new"));
        for (const SheetItem& item : request.items) CHECK(textOf(item.image) == "first");

        const auto failingAt4 = [](std::size_t, const SheetItem& item, const std::stop_token&) {
            if (item.epoch.number == 4) return std::string("the card is full");
            put(item.making, "third");
            return std::string();
        };
        const SheetEnd failing = makeEpochSheet(request, failingAt4, writer, never.get_token());
        CHECK(failing.state == State::Failed && failing.keptEarlier && failing.images.empty());
        CHECK(sheetIsWhole(request) && !fs::exists(run / "sheet.new"));
        for (const SheetItem& item : request.items) CHECK(textOf(item.image) == "first");

        // The file of the sheet written by none: every image is made, so the
        // sheet before is replaced all the same.
        const SheetEnd noSheet = makeEpochSheet(request, making("fourth"),
            [](const std::vector<std::string>&, const std::string&) { throw std::runtime_error("disk full"); },
            never.get_token());
        CHECK(noSheet.state == State::Failed && !noSheet.keptEarlier && noSheet.images.size() == 4);
        CHECK(textOf(request.items[0].image) == "fourth" && !fs::exists(request.sheet) && !sheetIsWhole(request));

        // A training of the same name since: an image older than its LoRA
        // file is not that file's, and such a sheet is not kept.
        CHECK(makeEpochSheet(request, making("first"), writer, never.get_token()).state == State::Done);
        CHECK(sheetIsWhole(request));
        fs::last_write_time(request.items[2].image,
                            fs::last_write_time(request.items[2].epoch.file) - std::chrono::hours(1));
        CHECK(!sheetIsWhole(request));
        const SheetEnd again = makeEpochSheet(request, failingAt4, writer, never.get_token());
        CHECK(again.state == State::Failed && !again.keptEarlier && again.images.size() == 3);
        CHECK(textOf(request.items[0].image) == "third" && !fs::exists(request.items[3].image)
              && !fs::exists(request.sheet));
    }
}

void testLoraTrainer(const fs::path& tmp) {
    using State = LoraTrainer::State;
    const fs::path dir     = tmp / "lora_trainer";
    const fs::path scripts = dir / "scripts";
    const fs::path venv    = dir / "venv" / "python_env";
    const fs::path loras   = dir / "loras";
    const fs::path calls   = dir / "calls.txt";
    const fs::path mode    = dir / "mode.txt";
    const fs::path pidFile = dir / "train.pid";
    fs::create_directories(scripts);
    fs::create_directories(venv / "bin");
    fs::create_directories(loras);
    put(scripts / "requirements_import.txt", "torch==2.15.0\nonnxruntime==1.32.0\n");
    put(scripts / "train_lora.py", "# stand-in\n");
    // The environment's Python: it answers the probes, writes down what it was
    // asked, and plays the script the way mode.txt says.
    put(venv / "pyvenv.cfg", "");
    put(venv / "bin" / "python3",
        "#!/bin/sh\n"
        "[ \"$1\" = \"-c\" ] && exit 0\n"
        "echo \"$*\" >> '" + calls.string() + "'\n"
        "echo $$ > '" + pidFile.string() + "'\n"
        "out=; prev=\n"
        "for a; do [ \"$prev\" = \"--output\" ] && out=\"$a\"; prev=\"$a\"; done\n"
        "stem=\"${out%.safetensors}\"\n"
        "mode=$(cat '" + mode.string() + "')\n"
        "echo '3 images x 10 repeats x 10 epochs: 300 steps'\n"
        "echo 'PROGRESS:loading'\n"
        "echo 'PROGRESS:caching'\n"
        "echo 'PROGRESS:training:1/300'\n"
        "echo 'PROGRESS:training:150/300'\n"
        "echo 'step 150/300  epoch 5  loss 0.0931  0.85 s/step'\n"
        "echo epoch1 > \"$stem-000001.safetensors\"\n"
        "echo \"PROGRESS:saved:$stem-000001.safetensors\"\n"
        "if [ \"$mode\" = fail ]; then echo 'ERROR:the graphics card ran out of memory'; exit 1; fi\n"
        "if [ \"$mode\" = silent ]; then exit 0; fi\n"
        "if [ \"$mode\" = hang ]; then trap '' TERM; while :; do echo working; sleep 0.02; done; fi\n"
        "echo 'PROGRESS:training:300/300'\n"
        "echo last > \"$out\"\n"
        "echo \"PROGRESS:saved:$out\"\n"
        "echo 'PROGRESS:done'\n");
    fs::permissions(venv / "bin" / "python3", fs::perms::owner_all);
    const PythonEnvManager env(dir / "venv", scripts / "requirements_import.txt");
    const auto envState = [&](pyenv::State wanted, pyenv::State installed) {
        put(venv / ".state", std::string(pyenv::stateId(wanted)) + "\n");
        put(venv / ".setup_complete", pyenv::sentinelText(env.requirementsSignature(), installed));
    };
    envState(pyenv::State::Cuda, pyenv::State::Cuda);
    CHECK(env.isReady());

    train::TrainRequest request;
    request.checkpoint    = dir / "animagine.safetensors";
    request.datasetFolder = dir / "dataset";
    request.images        = {"a.png", "b 2.jpg", "c.webp"};
    request.loraDir       = loras;
    request.settings      = {"mira", "mira_tw", train::Preset::Character};
    request.modelId       = "animagine";
    const fs::path result = loras / "mira.safetensors";
    const fs::path folder = loras / "mira_epochs";

    const auto wait = [](const LoraTrainer& trainer) {
        for (int i = 0; i < 1000 && trainer.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return trainer.state();
    };

    LoraTrainer trainer(scripts, dir / "venv");
    CHECK(trainer.state() == State::Idle && !trainer.isRunning());

    // A run that ends well: the phases, the steps, the files, the LoRA of the list.
    // The sheet of a training of that name before goes at the start.
    put(mode, "ok");
    put(result, "the LoRA of before");
    fs::create_directories(folder / "sheet");
    fs::create_directories(folder / "sheet.new");
    put(folder / "sheet" / "mira-000001.png", "old");
    put(folder / "sheet" / "notes.txt", "kept");
    put(folder / "sheet.new" / "mira.png", "old");
    put(folder / "mira_sheet.png", "old");
    CHECK(fs::exists(folder / "sheet" / "mira-000001.png") && fs::exists(folder / "sheet.new" / "mira.png"));
    CHECK(train::sheetExists(loras, "mira") && !train::sheetExists(loras, "nobody"));
    // The files of the training before go too, those this run does not write
    // among them; what is no file of a run stays.
    put(folder / "mira-000007.safetensors", "the epoch 7 of before");
    put(folder / "mira-notes.safetensors", "kept");
    CHECK(train::nameTaken(loras, "mira") && !train::nameTaken(loras, "nobody"));
    CHECK(train::freeName(loras, "nobody") == "nobody" && train::freeName(loras, "mira") == "mira_2");
    fs::create_directories(loras / "mira_2_epochs");
    CHECK(train::freeName(loras, "mira") == "mira_3");
    fs::remove(loras / "mira_2_epochs");
    CHECK(trainer.start(request));
    CHECK(wait(trainer) == State::Done);
    CHECK(!fs::exists(folder / "mira-000007.safetensors") && textOf(folder / "mira-notes.safetensors") == "kept");
    CHECK(train::removeEpochFiles(loras, "nobody") == 0);
    CHECK(!fs::exists(folder / "sheet" / "mira-000001.png") && !fs::exists(folder / "mira_sheet.png")
          && !fs::exists(folder / "sheet.new") && textOf(folder / "sheet" / "notes.txt") == "kept");
    CHECK(train::removeSheet(loras, "mira") == 0 && train::removeSheet(loras, "nobody") == 0);
    CHECK(!train::sheetExists(loras, "mira"));   // a file that is no image is no sheet
    CHECK(trainer.step() == 300 && trainer.total() == 300);
    CHECK(trainer.status() == "Done: mira.safetensors" && trainer.resultFile() == result);
    CHECK(textOf(result) == "last\n" && !fs::exists(loras / "mira.safetensors.partial"));
    CHECK(textOf(folder / "mira-000001.safetensors") == "epoch1\n" && textOf(folder / "mira.safetensors") == "last\n");
    CHECK((trainer.savedFiles() == std::vector<std::string>{(folder / "mira-000001.safetensors").string(),
                                                            (folder / "mira.safetensors").string()}));
    CHECK(textOf(folder / "images.txt") == "a.png\nb 2.jpg\nc.webp\n");
    // What the run says of itself, at its end.
    const auto recordNow = [&] {
        return train::recordFromText(textOf(folder / "run.json")).value_or(train::RunRecord{});
    };
    {
        const train::RunRecord record = recordNow();
        CHECK(record.outcome == train::RunOutcome::Done && record.stepsMade == 300 && record.steps == 2300);
        CHECK(record.dataset == (dir / "dataset").string() && record.modelId == "animagine" && record.images == 3);
        CHECK(record.trigger == "mira_tw" && record.preset == "character" && record.started.size() == 19);
        CHECK(!fs::exists(folder / "run.json.partial"));
    }
    // The command is the one of the rules, started from the scripts folder.
    {
        std::string expected;
        for (const std::string& arg : train::scriptArguments(request, scripts / "train_lora.py"))
            expected += (expected.empty() ? "" : " ") + arg;
        CHECK(textOf(calls) == expected + "\n");
    }
    // The log window holds what the script said, not its progress lines; the file holds all.
    const std::vector<std::string> lines = trainer.logLines();
    CHECK((lines == std::vector<std::string>{"3 images x 10 repeats x 10 epochs: 300 steps",
                                             "step 150/300  epoch 5  loss 0.0931  0.85 s/step"}));
    const std::string log = textOf(trainer.logFile());
    CHECK(trainer.logFile() == folder / "train.log" && log.starts_with("$ " + (venv / "bin" / "python3").string()));
    CHECK(log.find("PROGRESS:training:150/300\n") != std::string::npos && log.find("PROGRESS:done\n") != std::string::npos);
    CHECK(PythonEnvUse::tryAcquire().has_value());             // the environment was given back

    // The script fails: Failed with its own reason, and the LoRA of the list is the one of before.
    put(mode, "fail");
    put(result, "the LoRA of before");
    CHECK(trainer.start(request));
    CHECK(wait(trainer) == State::Failed);
    CHECK(trainer.status() == "The training failed (exit 1): the graphics card ran out of memory");
    CHECK(textOf(result) == "the LoRA of before" && trainer.resultFile().empty());
    CHECK(trainer.savedFiles().size() == 1 && trainer.step() == 150);
    CHECK(recordNow().outcome == train::RunOutcome::Failed && recordNow().stepsMade == 150);
    // It ends without an error and without saying it is done: not taken for a result.
    put(mode, "silent");
    CHECK(trainer.start(request));
    CHECK(wait(trainer) == State::Failed);
    CHECK(trainer.status().starts_with("The training ended without saying it was done"));
    CHECK(textOf(result) == "the LoRA of before");

    // Cancel during the training: the script is killed and waited for, though
    // it goes on printing and ignores the polite signal.
    put(mode, "hang");
    fs::remove(pidFile);
    CHECK(trainer.start(request));
    for (int i = 0; i < 500 && !(trainer.state() == State::Training && trainer.step() == 150); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(trainer.state() == State::Training && trainer.isRunning());
    CHECK(!trainer.start(request));                            // one training at a time
    long pid = 0;
    { std::ifstream(pidFile) >> pid; }
    const auto t0 = std::chrono::steady_clock::now();
    trainer.cancel();
    CHECK(wait(trainer) == State::Cancelled && trainer.status() == "Cancelled.");
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
    CHECK(pid > 0 && ::kill(static_cast<pid_t>(pid), 0) != 0);
    CHECK(textOf(result) == "the LoRA of before");
    CHECK(fs::exists(folder / "mira-000001.safetensors"));     // the epochs written stay
    CHECK(recordNow().outcome == train::RunOutcome::Stopped && recordNow().stepsMade == 150);
    CHECK(PythonEnvUse::tryAcquire().has_value());

    // The light state: refused before anything is started or written.
    envState(pyenv::State::Light, pyenv::State::Light);
    fs::remove(calls);
    request.settings.name = "other";
    CHECK(trainer.start(request));
    CHECK(wait(trainer) == State::Failed);
    CHECK(trainer.status().find("CUDA Python packages") != std::string::npos);
    CHECK(!fs::exists(calls) && !fs::exists(loras / "other_epochs"));
    request.settings.name = "mira";
    envState(pyenv::State::Cuda, pyenv::State::Cuda);

    // The environment is held (an import, a change of the packages): the
    // training waits, and goes on by itself; a cancel while it waits ends it.
    put(mode, "ok");
    {
        std::optional<PythonEnvUse> held = PythonEnvUse::tryAcquire();
        CHECK(held.has_value() && trainer.start(request));
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(trainer.state() == State::Preparing && trainer.status().starts_with("Waiting for the Python environment"));
        held.reset();
        CHECK(wait(trainer) == State::Done && textOf(result) == "last\n");
    }
    {
        std::optional<PythonEnvUse> held = PythonEnvUse::tryAcquire();
        fs::remove(calls);
        CHECK(held.has_value() && trainer.start(request));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        trainer.cancel();
        CHECK(wait(trainer) == State::Cancelled && !fs::exists(calls));
    }

    // Destroyed while a training runs: it is cancelled and waited for.
    put(mode, "hang");
    fs::remove(pidFile);
    {
        LoraTrainer other(scripts, dir / "venv");
        CHECK(other.start(request));
        for (int i = 0; i < 500 && other.state() != State::Training; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        { std::ifstream(pidFile) >> pid; }
    }
    CHECK(pid > 0 && ::kill(static_cast<pid_t>(pid), 0) != 0);
    CHECK(PythonEnvUse::tryAcquire().has_value());
}
#else
void testLoraTrainer(const fs::path&) {}
#endif
