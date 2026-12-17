#pragma once
#include "TrainDataset.hpp"

#include <cstddef>
#include <string>
#include <string_view>

// The caption being written on the Captions step of Train: which image of the
// dataset is shown, its caption as the file has it and as it is typed, where
// Previous, Next and Next without a caption go, and whether leaving the image
// writes anything. No window, no file: the caller writes with
// train::writeCaption when toWrite() says so, then calls written(). Covered by
// domain_tests; the window's is window::CaptionPage.
//
// - Leaving an image by any way but Escape writes what was typed, when it is
//   another caption than the file's (captionFromText of both: a space at the
//   end is no change).
// - Escape puts back the caption of the file (restore()).
// - The folder read again under it: the image is found again by its name; a
//   caption changed on disk is taken only when nothing was typed over it.
namespace train {

// The image the Captions step opens on: the first without a caption, else the
// first. kNoCell for a dataset without images.
std::size_t firstToCaption(const Dataset& dataset);

// "3 of 23".
std::string positionLine(std::size_t index, std::size_t count);

class Captioning {
public:
    // Shows image `index` of `dataset`, its caption as typed. False (nothing
    // changed) past the last.
    bool open(const Dataset& dataset, std::size_t index);
    void close();

    bool               isOpen() const { return open_; }
    std::size_t        index() const { return index_; }
    const std::string& name() const { return name_; }
    const std::string& typed() const { return typed_; }
    const std::string& onDisk() const { return onDisk_; }

    // What is in the field now.
    void type(std::string text) { typed_ = std::move(text); }
    // What was typed is another caption than the file's.
    bool changed() const;
    // The caption to write: what was typed, as the trainer reads it.
    std::string toWrite() const;
    // It was written: it is the file's from now.
    void written();
    // Escape: the file's caption back in the field. False when nothing was
    // typed over it (a second Escape leaves the image).
    bool restore();

    // The dataset was read again. False: the image shown is no longer in it
    // (closed). Its caption on disk is taken when nothing was typed.
    bool follow(const Dataset& dataset);

    // Where the buttons go; kNoCell: nowhere (not offered).
    std::size_t previous(const Dataset& dataset) const;
    std::size_t next(const Dataset& dataset) const;
    std::size_t nextWithout(const Dataset& dataset) const;

private:
    bool        open_  = false;
    std::size_t index_ = 0;
    std::string name_;
    std::string onDisk_;
    std::string typed_;
};

} // namespace train
