#pragma once
// The search and the filters of the Library: what is kept of each image's
// generation data to find it by (Index), what was asked (Filter), and the
// images that leaves (shownOf). In memory only, read from the files: there is
// no database. Headless: the window reads the files and shows the list
// (window::LibraryImages).
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/OutputGallery.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace library {

using Images = std::vector<gallery::ImageEntry>;

// A model or a LoRA that images were made with, installed or not. A model's
// key is its id, or its name for an image of another tool, which has no id; a
// LoRA's is its file name.
struct Maker {
    std::string key;
    std::string name;
    bool operator==(const Maker&) const = default;
};

struct Facts {
    // The words it is found by: the prompt as typed, the texts of its regions
    // and the file's name. Not the negative prompt nor the model's quality
    // words, by which nearly every image would be found.
    std::vector<std::string> words;
    Maker                    model;   // an empty key: not known
    std::vector<Maker>       loras;
    bool                     otherTool = false;
    bool operator==(const Facts&) const = default;
};

// `record`: what gallery::readAnyRecord gives, none for a file without data.
Facts factsOf(const std::string& filename, const std::optional<gallery::GenerationRecord>& record);

// The facts of the images read so far, each of its file's name and date: a
// file written again is read again.
class Index {
public:
    // Null for an image that was not read yet.
    const Facts* find(const gallery::ImageEntry& image) const;
    void         put(const gallery::ImageEntry& image, Facts facts);
    // Those still to read, in the order given (the newest first).
    Images missing(const Images& images) const;
    // Lets go of the images that are no longer in the folder.
    void keepOnly(const Images& images);

private:
    struct Read {
        std::filesystem::file_time_type modified;
        Facts                           facts;
    };
    std::map<std::string, Read> read_;   // by path
};

class Filter {
public:
    // The text as typed; each word of it must start a word of the image, in
    // any order, capitals or not.
    void search(const std::string& typed);
    void setModel(Maker model) { model_ = std::move(model); }   // an empty key: any
    void setLora(Maker lora) { lora_ = std::move(lora); }
    void setFavourites(bool only) { favourites_ = only; }
    void setOtherTools(bool only) { otherTools_ = only; }

    const std::string& typed() const { return typed_; }
    const Maker&       model() const { return model_; }
    const Maker&       lora() const { return lora_; }
    bool               favourites() const { return favourites_; }
    bool               otherTools() const { return otherTools_; }

    // Something is asked: not every image is shown.
    bool on() const;
    // `facts`: null for an image not read yet, which is found by its name and
    // its heart only.
    bool takes(const std::string& filename, const Facts* facts, bool favourite) const;

private:
    std::string              typed_;
    std::vector<std::string> words_;
    Maker                    model_;
    Maker                    lora_;
    bool                     favourites_ = false;
    bool                     otherTools_ = false;
};

// The images the filter leaves, in their order. `held`: the file name of the
// one that is open, which stays whatever is asked until it is left, so that
// one opened from the history of another, or whose heart was just taken, has
// its place and its neighbours; "" for none.
Images shownOf(const Images& all, const Index& index, const Filter& filter,
               const std::set<std::string>& favourites, const std::string& held);

// What the images read so far were made with, by name, with how many images
// each. The one that is chosen is there too when its last image went.
struct Choice {
    Maker maker;
    int   count = 0;
    bool operator==(const Choice&) const = default;
};
std::vector<Choice> modelsOf(const Images& all, const Index& index, const Maker& chosen);
std::vector<Choice> lorasOf(const Images& all, const Index& index, const Maker& chosen);

// "38 of 305 images" with a filter on, else as countText(all).
std::string countText(std::size_t shown, std::size_t all, bool filtered);

}  // namespace library
