#pragma once
// One limit for the JSON header of a .safetensors file, for every reader of it
// (the import dialog's inspector, the LoRA loader).
#include <cstdint>

namespace sd {

// Real headers are well under 2 MB, a file with long training metadata a few
// MB. The header is read whole and parsed as JSON, which costs many times its
// size in memory: a length above this is a damaged or hostile file.
inline constexpr std::uint64_t kSafetensorsMaxHeaderBytes = std::uint64_t{64} * 1024u * 1024u;

} // namespace sd
