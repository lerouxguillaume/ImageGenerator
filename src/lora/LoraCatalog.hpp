#pragma once
// The LoRA files of the LoRA folder: which ones the list offers, and what each
// file says of the words to call it with.
// Headless (filesystem + the safetensors header only), covered by the domain tests.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace lora_catalog {

// The largest LoRA files met are under 2 GB. A file above this in the LoRA
// folder is a checkpoint, whatever its header says, and applying a LoRA reads
// every tensor of the file into memory as float32 (about twice an fp16 file).
inline constexpr std::uintmax_t kMaxLoraFileBytes = 2ull * 1024 * 1024 * 1024;

enum class Family { Unknown, Sd15, Sdxl };

// Which file of a list (paths) has this file name: its index, -1 when none.
// `name` may be a path, its file name is what counts; "/" and "\" both end a
// folder, so a path written on Windows is read the same on Linux. What a
// record, a training or a preset names a LoRA by is its file name.
int findByName(const std::vector<std::string>& files, std::string_view name);

// ── What a LoRA file says of itself ──────────────────────────────────────────

// The header of a .safetensors file as it is on disk (its JSON text), empty
// when the file is not there, is too short, or its header is over 100 MB.
// Reads the header alone, whatever the file's size. Never throws.
std::string safetensorsHeaderText(const std::filesystem::path& file);

// The text entries of the header's `__metadata__` (what a trainer writes; ours:
// scripts/lora_train_rules.py, `header_metadata`). Empty when there is none or
// the header is not JSON.
std::map<std::string, std::string> safetensorsMetadata(const std::filesystem::path& file);

// The key a LoRA trained in the app carries its trigger word under.
inline constexpr const char* kTriggerWordKey = "imagegen.trigger_word";

// The key of the Stability model spec (github.com/Stability-AI/ModelSpec) some
// newer trainers write the trigger phrase under; several are separated by commas.
inline constexpr const char* kModelSpecTriggerKey = "modelspec.trigger_phrase";

// The words a LoRA is called with, as far as its file tells, the first found of:
//   - exact: the trigger word of a LoRA trained in the app (kTriggerWordKey),
//     one word, its count 0;
//   - exact and declared: the trigger phrases the file's author wrote under
//     kModelSpecTriggerKey, split at the commas, in their order, each once,
//     their count 0. No file with the key was at hand: the format is the
//     spec's;
//   - not exact: the tags of the images it was trained on, as kohya's trainers
//     write them (`ss_tag_frequency`: per training folder, how many captions
//     have each tag), the counts of the folders added, the most used first
//     (the name decides between equal counts), at most kMaxTrainingTags. The
//     trigger word is usually among the first, beside tags that say what the
//     images show ("1girl", "long hair"): a hint, to be shown as one.
// Empty when the file has neither (a few-step LoRA has no word).
struct Word {
    std::string text;
    long long   count = 0;
    bool operator==(const Word&) const = default;
};
struct Words {
    bool              exact    = false;
    bool              declared = false;   // exact, from kModelSpecTriggerKey
    std::vector<Word> words;
    bool empty() const { return words.empty(); }
};
inline constexpr std::size_t kMaxTrainingTags = 12;
Words wordsOf(const std::map<std::string, std::string>& metadata);

struct Entry {
    std::string path;                       // as the directory gives it
    Family      family = Family::Unknown;   // from the header; Unknown is listed for every model
    Words       words;                      // from the header too; empty when it has none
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
//   - its header is a LoRA's, or cannot be told (no known key): those are
//     listed under Family::Unknown, as before. A file the header shows to be a
//     checkpoint, a VAE or a ControlNet is left out, and so is one whose
//     header cannot be read;
//   - at most kMaxLoraFileBytes.
// What is left out goes to `skipped` with the reason. A missing folder gives an
// empty catalog. Never throws.
Catalog scan(const std::filesystem::path& dir);

// Why `file` is not applied as a LoRA, in the words of `skipped` ("not found",
// over kMaxLoraFileBytes, "a checkpoint, not a LoRA", kNotSafetensors for a
// header that cannot be read); empty when it can be.
// The rules of scan(), for a file given by its path (--lora-file, the LoRAs an
// image's record names). Never throws.
inline constexpr const char* kNotFound = "not found";
inline constexpr const char* kNotSafetensors = "not a safetensors file";
std::string refusal(const std::filesystem::path& file);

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
