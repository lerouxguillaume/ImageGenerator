// The dataset of a LoRA training (src/train/): a folder of images and captions.
#include "TestSupport.hpp"

#include "train/TrainDataset.hpp"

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
