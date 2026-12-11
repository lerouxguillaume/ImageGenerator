#pragma once
#include "../../failure/Failure.hpp"
#include "../../import/SafetensorsLimits.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

namespace sd {

struct SafeTensor {
    std::vector<int64_t> shape;
    std::vector<float>   data;   // always float32 (F16 tensors are upcast on load)
};

using SafetensorsMap = std::map<std::string, SafeTensor>;

// ── Float16 ↔ Float32 ────────────────────────────────────────────────────────

static inline float fp16ToFloat(uint16_t h) {
    const uint32_t sign   = (h >> 15) & 1u;
    const uint32_t exp5   = (h >> 10) & 0x1Fu;
    const uint32_t mant10 = h & 0x3FFu;
    uint32_t bits;
    if (exp5 == 0u) {
        if (mant10 == 0u) {
            bits = sign << 31;                                // signed zero
        } else {
            uint32_t e = 0u, m = mant10;                    // subnormal → normalise
            while (!(m & 0x400u)) { m <<= 1; ++e; }
            bits = (sign << 31) | ((127u - 15u - e + 1u) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp5 == 31u) {
        bits = (sign << 31) | (0xFFu << 23) | (mant10 << 13);  // Inf / NaN
    } else {
        bits = (sign << 31) | ((exp5 - 15u + 127u) << 23) | (mant10 << 13);
    }
    float result;
    std::memcpy(&result, &bits, 4);
    return result;
}

static inline uint16_t floatToFp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign   = bits >> 31;
    const int32_t  exp32  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant32 = bits & 0x7FFFFFu;
    if (exp32 > 15)  return static_cast<uint16_t>((sign << 15) | 0x7C00u);  // clamp to Inf
    if (exp32 < -24) return static_cast<uint16_t>(sign << 15);              // underflow → zero
    if (exp32 < -14) {                                                        // subnormal fp16
        // Correct shift: mant10 = (1.mant32) >> (-exp32 - 1)
        // = (mant32 | 0x800000) >> (13 + (-14 - exp32))
        // The original used shift=1+(-14-exp32) which was 12 too small, causing
        // overflow in the lower 16 bits and producing fp16 NaN for ~[6e-8, 6e-5].
        const uint32_t m = (mant32 | 0x800000u) >> (13u + static_cast<uint32_t>(-14 - exp32));
        return static_cast<uint16_t>((sign << 15) | (m & 0x3FFu));
    }
    const uint32_t exp5   = static_cast<uint32_t>(exp32 + 15);
    const uint32_t mant10 = (mant32 + 0x1000u) >> 13;  // round-to-nearest
    return static_cast<uint16_t>((sign << 15) | (exp5 << 10) | (mant10 & 0x3FFu));
}

// ── BF16 → F32 ───────────────────────────────────────────────────────────────
// BF16 shares the same exponent layout as F32; conversion is a zero-extend:
// the 16-bit BF16 value occupies the upper 16 bits of the 32-bit float.

static inline float bf16ToFloat(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float result;
    std::memcpy(&result, &bits, 4);
    return result;
}

// The JSON types the loader reads from a tensor entry.
static inline bool isUnsignedArray(const nlohmann::json& v) {
    if (!v.is_array()) return false;
    for (const auto& e : v) if (!e.is_number_unsigned()) return false;
    return true;
}
static inline bool isIntegerArray(const nlohmann::json& v) {
    if (!v.is_array()) return false;
    for (const auto& e : v) if (!e.is_number_integer()) return false;
    return true;
}

// ── Safetensors file ──────────────────────────────────────────────────────────
// A .safetensors file opened and its header checked once; the tensors are then
// read one by one, by name, as float32. What a caller does not read is never
// in memory: the base weights of an SDXL UNet are about 9 GB once widened, and
// a LoRA patches them one tensor at a time.
// Only F32 / F16 / BF16 tensors are listed; integer tensors are passed over
// (not used in LoRA files).
// The file is the user's (a LoRA, a model's companion file): one that cannot
// be opened or read is a failure::Result, each failure naming the file. The
// caller has the words for the user (which LoRA, which model); the text here
// is what the log gets.

class SafetensorsFile {
public:
    struct Entry {
        std::vector<int64_t> shape;
        size_t               begin    = 0;   // offset in the file
        size_t               numElems = 0;
        enum class Dtype { F32, F16, BF16 } dtype = Dtype::F32;
    };
    using Entries = std::map<std::string, Entry>;

    // The file opened and its header checked whole.
    static failure::Result<SafetensorsFile> open(const std::string& path) {
        SafetensorsFile file;
        file.path_ = path;
        file.f_.open(path, std::ios::binary);
        std::ifstream& f = file.f_;
        if (!f) return failure::input("Cannot open safetensors: " + path);

        uint64_t headerLen = 0;
        f.read(reinterpret_cast<char*>(&headerLen), 8);
        if (!f || headerLen == 0 || headerLen > kSafetensorsMaxHeaderBytes)
            return failure::input("Invalid safetensors header in: " + path);

        // Everything below comes from an untrusted file: validate lengths/offsets
        // against the real file size before allocating or copying anything.
        f.seekg(0, std::ios::end);
        const uint64_t fileSize = static_cast<uint64_t>(f.tellg());
        if (headerLen > fileSize - 8u)
            return failure::input("Truncated safetensors header in: " + path);
        f.seekg(8, std::ios::beg);

        std::string headerJson(headerLen, '\0');
        f.read(headerJson.data(), static_cast<std::streamsize>(headerLen));
        if (!f) return failure::input("Cannot read safetensors header in: " + path);
        const size_t dataOffset = 8u + static_cast<size_t>(headerLen);
        const uint64_t dataSize = fileSize - dataOffset;

        // allow_exceptions = false: a header that is not JSON is named with its
        // file below, not left to the parser's own exception.
        const auto meta = nlohmann::json::parse(headerJson, nullptr, /*allow_exceptions=*/false);
        if (meta.is_discarded())
            return failure::input("Invalid safetensors header (not JSON) in: " + path);
        if (!meta.is_object())
            return failure::input("Invalid safetensors header (not an object) in: " + path);

        for (const auto& [name, info] : meta.items()) {
            if (name == "__metadata__") continue;

            if (!info.is_object() || !info.contains("dtype") || !info.contains("data_offsets")
                || !info.contains("shape"))
                return failure::input("Malformed tensor entry '" + name + "' in: " + path);
            // A value of the wrong JSON type (a dtype that is not a string, an
            // offset that is not a number) is the same malformed entry.
            if (!info["dtype"].is_string() || !isUnsignedArray(info["data_offsets"])
                || !isIntegerArray(info["shape"]))
                return failure::input("Malformed tensor entry '" + name + "' in: " + path);
            const std::string dtypeStr = info["dtype"].get<std::string>();
            Entry e;
            if (dtypeStr == "F32")       e.dtype = Entry::Dtype::F32;
            else if (dtypeStr == "F16")  e.dtype = Entry::Dtype::F16;
            else if (dtypeStr == "BF16") e.dtype = Entry::Dtype::BF16;
            else continue;  // int types — not in LoRA files

            const auto offsets = info["data_offsets"].get<std::vector<uint64_t>>();
            if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > dataSize)
                return failure::input("Tensor '" + name + "' has out-of-range data offsets in: " + path);
            e.begin = dataOffset + static_cast<size_t>(offsets[0]);
            const size_t byteLen = static_cast<size_t>(offsets[1] - offsets[0]);
            const size_t elemSz  = e.dtype == Entry::Dtype::F32 ? 4u : 2u;  // F16 and BF16 are both 2 bytes
            e.numElems = byteLen / elemSz;

            e.shape = info["shape"].get<std::vector<int64_t>>();
            // The declared shape must describe exactly the stored bytes; downstream
            // LoRA math indexes the data by shape without re-checking.
            uint64_t shapeElems = 1;
            for (const int64_t d : e.shape) {
                if (d < 0 || (d != 0 && shapeElems > (uint64_t{1} << 40) / static_cast<uint64_t>(d)))
                    return failure::input("Tensor '" + name + "' has an invalid shape in: " + path);
                shapeElems *= static_cast<uint64_t>(d);
            }
            if (byteLen % elemSz != 0 || shapeElems != e.numElems)
                return failure::input("Tensor '" + name + "' shape does not match its data size in: " + path);

            file.entries_.emplace(name, std::move(e));
        }
        return file;
    }

    const Entries& entries() const { return entries_; }
    const std::string& path() const { return path_; }
    bool has(const std::string& name) const { return entries_.count(name) != 0; }

    // The values of one tensor, widened to float32; a failure when the file
    // cannot be read. A name the file does not list is the caller's mistake
    // (has() says): std::logic_error.
    failure::Result<std::vector<float>> read(const std::string& name) {
        const auto it = entries_.find(name);
        if (it == entries_.end())
            throw std::logic_error("No tensor '" + name + "' in: " + path_);
        const Entry& e = it->second;

        std::vector<float> data(e.numElems);
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(e.begin));
        if (e.dtype == Entry::Dtype::F32) {
            // Already the stored form: read where it stays.
            f_.read(reinterpret_cast<char*>(data.data()),
                    static_cast<std::streamsize>(e.numElems * 4u));
            if (!f_) return failure::input("Cannot read tensor '" + name + "' in: " + path_);
        } else {
            std::vector<uint16_t> raw(e.numElems);
            f_.read(reinterpret_cast<char*>(raw.data()),
                    static_cast<std::streamsize>(e.numElems * 2u));
            if (!f_) return failure::input("Cannot read tensor '" + name + "' in: " + path_);
            if (e.dtype == Entry::Dtype::F16) {
                for (size_t i = 0; i < e.numElems; ++i) data[i] = fp16ToFloat(raw[i]);
            } else {  // BF16
                for (size_t i = 0; i < e.numElems; ++i) data[i] = bf16ToFloat(raw[i]);
            }
        }
        return data;
    }

private:
    SafetensorsFile() = default;   // open() makes one

    std::string   path_;
    std::ifstream f_;
    Entries       entries_;
};

// ── Safetensors loader ────────────────────────────────────────────────────────
// Loads a .safetensors file and returns its F32/F16/BF16 tensors as float32:
// all of them, or those whose name `keep` accepts (the whole header is checked
// either way). Integer tensors are silently skipped (not used in LoRA files).
// A failure for a file that cannot be opened or read, as SafetensorsFile.

template <typename Keep>
inline failure::Result<SafetensorsMap> loadSafetensors(const std::string& path, Keep&& keep) {
    auto opened = SafetensorsFile::open(path);
    if (!opened) return opened.failure();
    SafetensorsFile& file = opened.value();
    SafetensorsMap   result;
    for (const auto& [name, entry] : file.entries()) {
        if (!keep(name)) continue;
        auto data = file.read(name);
        if (!data) return data.failure();
        SafeTensor t;
        t.shape = entry.shape;
        t.data  = std::move(data).value();
        result.emplace(name, std::move(t));
    }
    return result;
}

inline failure::Result<SafetensorsMap> loadSafetensors(const std::string& path) {
    return loadSafetensors(path, [](const std::string&) { return true; });
}

} // namespace sd
