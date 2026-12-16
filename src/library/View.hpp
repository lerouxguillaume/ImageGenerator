#pragma once
// Which image of the Library is looked at: the one the keys and the last click
// are on in the grid, and whether it is open, large, with its data. Headless:
// the window shows it (window::LibraryView).
//
//  - It is known by its file's name: an image made meanwhile moves its row and
//    not the view.
//  - When its file goes (deleted, here or by hand) the one that takes its row
//    is looked at: the next older; at the end, the last one; none left, none.
//  - It can be one the list does not have yet (made a moment ago, asked for
//    from Create): it is found at the next read, or let go there.
#include "../gallery/OutputGallery.hpp"

#include <string>
#include <vector>

namespace library {

class View {
public:
    using Images = std::vector<gallery::ImageEntry>;

    // "" for none; its row, -1 for none or for one the list does not have yet.
    const std::string& name() const { return name_; }
    int  row() const { return row_; }
    bool large() const { return large_; }

    void select(const std::string& name, const Images& images);
    void open(const std::string& name, const Images& images);
    // Back to the grid, on the image that was open.
    void close() { large_ = false; }

    // A key: `cols` images in a row of the grid, 0 for an open image. False:
    // it goes nowhere (an end).
    bool step(gallery::Step step, int cols, const Images& images);

    // The same by a key's name: "left", "right", "up", "down", "home", "end".
    // With nothing marked yet, any key marks the first.
    bool move(const std::string& key, int cols, const Images& images);

    // The list is another. `read`: the folder was read; before that, one the
    // list does not have yet is still waited for.
    void follow(const Images& images, bool read = true);

private:
    std::string name_;
    int         row_   = -1;
    bool        large_ = false;
};

// The row of the image of that file name, -1 when it is not there.
int rowOf(const std::string& name, const View::Images& images);

}  // namespace library
