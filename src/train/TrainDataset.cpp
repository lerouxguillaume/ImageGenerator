#include "TrainDataset.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <set>

#include <nlohmann/json.hpp>

namespace train {

namespace fs = std::filesystem;

namespace {

// File names as UTF-8 text and back: dataset.json and the sort are the same on
// Windows, where a path's own text is not UTF-8.
std::string utf8Of(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

fs::path pathOfUtf8(std::string_view s) {
    return fs::path(std::u8string(s.begin(), s.end()));
}

std::string lowered(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
    });
    return s;
}

std::string readAll(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Written as `<file>.partial`, which then takes the name: a crash in the
// middle leaves what was there.
bool writeWhole(const fs::path& file, std::string_view text) {
    fs::path partial = file;
    partial += ".partial";
    {
        std::ofstream f(partial, std::ios::binary | std::ios::trunc);
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!f.flush()) {
            f.close();
            std::error_code ec;
            fs::remove(partial, ec);
            return false;
        }
    }
    std::error_code ec;
    fs::rename(partial, file, ec);
    if (ec) {
        fs::remove(partial, ec);
        return false;
    }
    return true;
}

// The names ticked out, as dataset.json holds them. Unreadable: none.
std::set<std::string> readLeftOut(const fs::path& folder) {
    std::set<std::string> names;
    const std::string text = readAll(folder / kDatasetFile);
    if (text.empty()) return names;
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object()) return names;
    const auto it = j.find("leftOut");
    if (it == j.end() || !it->is_array()) return names;
    for (const auto& entry : *it)
        if (entry.is_string()) names.insert(entry.get<std::string>());
    return names;
}

// The regular files of the folder itself, by name.
std::vector<fs::path> filesOf(const fs::path& folder) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fileEc;
        if (it->is_regular_file(fileEc) && !fileEc) files.push_back(it->path());
    }
    return files;
}

} // namespace

bool isImageFile(const fs::path& file) {
    const std::string ext = lowered(utf8Of(file.extension()));
    return std::find(kImageExtensions.begin(), kImageExtensions.end(), ext) != kImageExtensions.end();
}

fs::path captionPathOf(const fs::path& image) {
    fs::path caption = image;
    caption.replace_extension(".txt");
    return caption;
}

std::string captionFromText(std::string_view text) {
    if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
    std::string caption;
    bool pendingSpace = false;
    for (const char c : text) {
        const bool blank = c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
        if (blank) {
            pendingSpace = !caption.empty();
            continue;
        }
        if (pendingSpace) caption += ' ';
        pendingSpace = false;
        caption += c;
    }
    return caption;
}

std::size_t Dataset::usedCount() const {
    return static_cast<std::size_t>(
        std::count_if(images.begin(), images.end(), [](const DatasetImage& i) { return i.used(); }));
}

std::size_t Dataset::withoutCaption() const {
    return static_cast<std::size_t>(
        std::count_if(images.begin(), images.end(), [](const DatasetImage& i) { return !i.hasCaption(); }));
}

const DatasetImage* Dataset::find(std::string_view name) const {
    const auto it = std::find_if(images.begin(), images.end(),
                                 [&](const DatasetImage& i) { return i.name == name; });
    return it == images.end() ? nullptr : &*it;
}

Dataset readDataset(const fs::path& folder) {
    Dataset dataset;
    dataset.folder = folder;
    const std::set<std::string> leftOut = readLeftOut(folder);
    for (const fs::path& file : filesOf(folder)) {
        if (!isImageFile(file)) continue;
        DatasetImage image;
        image.file    = file;
        image.name    = utf8Of(file.filename());
        image.caption = captionFromText(readAll(captionPathOf(file)));
        image.leftOut = leftOut.count(image.name) > 0;
        dataset.images.push_back(std::move(image));
    }
    std::sort(dataset.images.begin(), dataset.images.end(),
              [](const DatasetImage& a, const DatasetImage& b) { return a.name < b.name; });
    return dataset;
}

bool validDatasetName(std::string_view name) {
    if (name.empty() || name == "." || name == "..") return false;
    if (name.front() == ' ' || name.back() == ' ' || name.back() == '.') return false;
    for (const char c : name) {
        if (static_cast<unsigned char>(c) < 32) return false;
        if (std::string_view("/\\:*?\"<>|").find(c) != std::string_view::npos) return false;
    }
    return true;
}

fs::path createDataset(const fs::path& root, std::string_view name) {
    if (!validDatasetName(name)) return {};
    const fs::path folder = root / pathOfUtf8(name);
    std::error_code ec;
    if (fs::exists(folder, ec)) return {};
    fs::create_directories(folder, ec);
    return ec ? fs::path{} : folder;
}

AddResult addImage(const fs::path& folder, const fs::path& source, std::string_view caption) {
    AddResult result;
    std::error_code ec;
    if (!fs::is_directory(folder, ec)) {
        result.error = "The dataset's folder is not there.";
        return result;
    }
    if (!fs::is_regular_file(source, ec)) {
        result.error = "No such file: " + utf8Of(source.filename());
        return result;
    }
    if (!isImageFile(source)) {
        result.error = "Not an image the training reads (.png, .jpg, .jpeg, .webp): " + utf8Of(source.filename());
        return result;
    }

    // The names taken: an image or a caption file of that name, whatever the
    // case of its letters (a Windows folder does not tell them apart).
    std::set<std::string> taken;
    for (const fs::path& file : filesOf(folder))
        if (isImageFile(file) || lowered(utf8Of(file.extension())) == ".txt")
            taken.insert(lowered(utf8Of(file.stem())));

    const std::string stem = utf8Of(source.stem());
    std::string       free = stem;
    for (int n = 2; taken.count(lowered(free)) > 0; ++n) free = stem + "_" + std::to_string(n);

    fs::path target = folder / pathOfUtf8(free);
    target += source.extension();
    fs::copy_file(source, target, fs::copy_options::none, ec);
    if (ec) {
        result.error = "Could not copy " + utf8Of(source.filename()) + ": " + ec.message();
        return result;
    }
    if (!caption.empty() && !writeCaption(target, caption)) {
        result.file  = target;
        result.error = "The image was copied, but its caption could not be written.";
        return result;
    }
    result.file = target;
    return result;
}

IncomingPlan planIncoming(const fs::path& datasetFolder, const std::vector<fs::path>& given) {
    IncomingPlan plan;
    // Compared as written once made absolute and tidy: the chooser and a drop
    // both give whole paths.
    const auto tidy = [](const fs::path& p) {
        std::error_code ec;
        const fs::path whole = fs::absolute(p, ec);
        return (ec ? p : whole).lexically_normal();
    };
    const fs::path dataset = tidy(datasetFolder);

    std::vector<fs::path> seen, captions;
    for (const fs::path& raw : given) {
        const fs::path file = tidy(raw);
        if (std::find(seen.begin(), seen.end(), file) != seen.end()) continue;
        seen.push_back(file);
        std::error_code ec;
        if (fs::is_directory(file, ec)) { ++plan.folders; continue; }
        if (!fs::is_regular_file(file, ec)) { ++plan.ignored; continue; }
        if (isImageFile(file)) {
            if (file.parent_path() == dataset) ++plan.alreadyThere;
            else plan.images.push_back({file, {}});
        } else if (lowered(utf8Of(file.extension())) == ".txt") {
            captions.push_back(file);
        } else {
            ++plan.ignored;
        }
    }
    // A caption goes with the image given from its folder under its name.
    for (const fs::path& caption : captions) {
        const auto image = std::find_if(plan.images.begin(), plan.images.end(), [&](const IncomingImage& i) {
            return i.captionFile.empty() && i.image.parent_path() == caption.parent_path()
                && i.image.stem() == caption.stem();
        });
        if (image != plan.images.end()) image->captionFile = caption;
        else ++plan.ignored;
    }
    return plan;
}

IncomingResult addIncoming(const fs::path& datasetFolder, const IncomingPlan& plan) {
    IncomingResult out;
    for (const IncomingImage& incoming : plan.images) {
        std::string caption;
        if (!incoming.captionFile.empty()) {
            std::ifstream f(incoming.captionFile, std::ios::binary);
            const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            caption = captionFromText(text);
        }
        const AddResult result = addImage(datasetFolder, incoming.image, caption);
        if (result.ok()) {
            out.added.push_back(utf8Of(result.file.filename()));
        } else {
            ++out.failed;
            if (out.firstError.empty()) out.firstError = result.error;
        }
    }
    return out;
}

std::string incomingNote(const IncomingPlan& plan) {
    std::string note;
    if (plan.ignored > 0)
        note = std::to_string(plan.ignored) + (plan.ignored == 1 ? " file was not an image and was left"
                                                                 : " files were not images and were left");
    if (plan.folders > 0)
        note += (note.empty() ? "" : "; ") + std::to_string(plan.folders)
              + (plan.folders == 1 ? " folder was" : " folders were") + " left (only images are taken)";
    if (plan.alreadyThere > 0)
        note += (note.empty() ? "" : "; ") + std::to_string(plan.alreadyThere)
              + (plan.alreadyThere == 1 ? " image is" : " images are") + " in this dataset already";
    return note.empty() ? note : note + ".";
}

bool writeCaption(const fs::path& image, std::string_view caption) {
    const std::string text = captionFromText(caption);
    return writeWhole(captionPathOf(image), text.empty() ? text : text + "\n");
}

bool setLeftOut(const fs::path& folder, std::string_view imageName, bool leftOut) {
    const Dataset dataset = readDataset(folder);
    if (!dataset.find(imageName)) return false;

    nlohmann::json names = nlohmann::json::array();
    for (const DatasetImage& image : dataset.images) {
        const bool out = image.name == imageName ? leftOut : image.leftOut;
        if (out) names.push_back(image.name);
    }
    // What else the file holds is kept.
    nlohmann::json j = nlohmann::json::parse(readAll(folder / kDatasetFile), nullptr, false);
    if (!j.is_object()) j = nlohmann::json::object();
    j["leftOut"] = std::move(names);
    return writeWhole(folder / kDatasetFile, j.dump(2) + "\n");
}

} // namespace train
