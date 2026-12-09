#pragma once
#include <string>
#include <SFML/Graphics/Image.hpp>

namespace ui {

// The image of a file brought to fit a square of `side` pixels, its ratio kept
// (a small image is enlarged to it). Decodes the whole file: run it on a worker
// thread (gallery::WorkQueue), never on the UI thread. An empty image when the
// file cannot be read (SFML reads PNG and JPEG, not WebP).
sf::Image loadThumbnail(const std::string& path, unsigned side);

} // namespace ui
