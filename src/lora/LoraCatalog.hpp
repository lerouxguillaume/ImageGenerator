#pragma once
// The LoRA files of the LoRA folder: which ones the list offers.
// Headless (filesystem + the safetensors header only), covered by the domain tests.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lora_catalog {

// The largest LoRA files met are under 2 GB. A file above this in the LoRA
// folder is a checkpoint, whatever its header says, and applying a LoRA reads
// every tensor of the file into memory as float32 (about twice an fp16 file).
inline constexpr std::uintmax_t kMaxLoraFileBytes = 2ull * 1024 * 1024 * 1024;

enum class Family { Unknown, Sd15, Sdxl };

struct Entry {
    std::string path;                       // as the directory gives it
    Family      family = Family::Unknown;   // from the header; Unknown is listed for every model
};

struct Skipped {
    std::string file;     // file name
    std::string reason;   // for the log: "a checkpoint, not a LoRA", "3.9 GB, over the 2 GB ..."
};

struct Catalog {
    std::vector<Entry>   loras;     // sorted by path
    std::vector<Skipped> skipped;   // sorted by file name
};

// Every `.safetensors` file of `dir` (the extension in any case) that can be a
// LoRA:
//   - at most kMaxLoraFileBytes;
//   - its header is a LoRA's, or cannot be told (unreadable header, no known
//     key): those are listed under Family::Unknown, as before. A file the
//     header shows to be a checkpoint, a VAE or a ControlNet is left out.
// What is left out goes to `skipped` with the reason. A missing folder gives an
// empty catalog. Never throws.
Catalog scan(const std::filesystem::path& dir);

// What tells that the folder's `.safetensors` files changed: the name, size and
// date of each, sorted. Two equal stamps: nothing to scan again. It differs
// while a file is being copied in (its size grows), so the scan made at the
// copy's end sees the whole file. A missing folder gives an empty stamp. Never
// throws.
std::string stamp(const std::filesystem::path& dir);

inline constexpr std::size_t kNotCarried = static_cast<std::size_t>(-1);

// After a new scan: for each file of `now`, where it was in `before`
// (kNotCarried for a new file), so that a tick and a strength follow their
// file. Paths are compared as written.
std::vector<std::size_t> carriedFrom(const std::vector<std::string>& before,
                                     const std::vector<std::string>& now);

} // namespace lora_catalog
