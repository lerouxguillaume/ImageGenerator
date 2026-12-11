#pragma once
// SHA-256 of a model file: what says that two files are the same model,
// whatever their name, folder or date (ImportPlan.hpp, SourceFingerprint).
// The same value other tools and model sites show for a file. Headless.
#include "../failure/Failure.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace sha256 {

class Hasher {
public:
    Hasher();
    void update(const std::uint8_t* data, std::size_t size);
    // 64 lowercase hex characters. The hasher is finished: do not use it again.
    std::string hex();

private:
    void block(const std::uint8_t* p);

    std::uint32_t state_[8];
    std::uint8_t  buffer_[64];
    std::size_t   buffered_ = 0;
    std::uint64_t total_    = 0;   // bytes
};

std::string ofBytes(std::string_view bytes);

// The whole file, read in blocks. `keepGoing(done, total)` is called after
// each block; false stops the read and nullopt is returned (a cancelled
// import). An Input failure when the file cannot be opened or read.
failure::Result<std::optional<std::string>> ofFile(
    const std::filesystem::path& file,
    const std::function<bool(std::uintmax_t done, std::uintmax_t total)>& keepGoing = {});

} // namespace sha256
