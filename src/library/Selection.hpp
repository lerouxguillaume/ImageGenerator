#pragma once
// The images of the Library that are ticked, for what is done with several at
// once (a sheet, the trash). Headless: the window shows it
// (window::LibraryImages).
//
//  - They are known by their files' names, and given back in the order of the
//    list.
//  - Only what is in the list is ticked: one that a search or a filter hides,
//    or whose file goes, is let go of (follow), so that nothing is done to an
//    image that is not seen.
#include "../gallery/OutputGallery.hpp"

#include <cstddef>
#include <set>
#include <string>
#include <vector>

namespace library {

class Selection {
public:
    using Images = std::vector<gallery::ImageEntry>;

    bool        has(const std::string& name) const { return names_.contains(name); }
    std::size_t count() const { return names_.size(); }

    // Each is false when the list does not have that image: nothing changes.
    bool toggle(const std::string& name, const Images& images);
    // Every image from the one ticked last to this one, both ways, ticked too;
    // with none ticked, from `marked` (the one the keys are on, "" for none).
    bool extendTo(const std::string& name, const std::string& marked, const Images& images);
    void all(const Images& images);
    void clear();

    // The list is another. True: some were let go of.
    bool follow(const Images& images);

    std::vector<std::string> inOrder(const Images& images) const;

private:
    std::set<std::string> names_;
    std::string           last_;   // where a range starts
};

// "3 selected".
std::string selectedText(std::size_t count);
// Why a sheet cannot be made of so many; "" when it can.
std::string whyNoSheet(std::size_t count);

}  // namespace library
