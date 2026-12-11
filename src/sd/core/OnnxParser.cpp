// OnnxParser.cpp: ONNX protobuf binary reader.
//
// Public interface (declared in SdOnnxPatcher.hpp):
//   resolveBundle()      — filesystem-only bundle detection
//   parseExternalIndex() — metadata index of all external-data initializers
//
// The ONNX C++ protobuf library (onnx.pb.h / libonnx) is NOT linked in this
// project: the ORT pre-built package does not ship it.  The binary parsing
// below is the sole implementation path; wire-format details do not leak to callers.
#include "ParallelFor.hpp"
#include "ProtoWire.hpp"
#include "SdOnnxPatcher.hpp"
#include "../../managers/Logger.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace sd {

// ── Bundle resolution ─────────────────────────────────────────────────────────

failure::Result<OnnxModelBundle> resolveBundle(const std::filesystem::path& onnxPath) {
    if (!std::filesystem::exists(onnxPath))
        return failure::input("resolveBundle: model file not found: " + onnxPath.string());

    OnnxModelBundle bundle;
    bundle.onnxPath = onnxPath;

    const auto dataPath = std::filesystem::path(onnxPath.string() + ".data");
    if (std::filesystem::exists(dataPath))
        bundle.dataPath = dataPath;

    Logger::info("  [bundle] " + onnxPath.filename().string()
                 + (bundle.hasExternalData() ? " + .data (external)" : " (inline)"));
    return bundle;
}

// ── Protobuf wire-format primitives ──────────────────────────────────────────
// Wire types used:
//   0 = varint        (field_num << 3 | 0)
//   2 = LEN-delimited (field_num << 3 | 2)
//
// Relevant field numbers for parseExternalIndex:
//   ModelProto  field 7  → GraphProto
//   GraphProto  field 5  → TensorProto initializer (PyTorch/ORT exports use 5)
//               field 6  → TensorProto initializer (some ONNX tools use 6)
//   TensorProto field 1  → dims        (repeated varint)
//               field 2  → data_type   (varint: 1=float32, 10=float16)
//               field 8  → name        (string)
//               field 13 → external_data (repeated StringStringEntryProto: location/offset/length)
//               field 14 → data_location (varint: DEFAULT=0, EXTERNAL=1)

// The wire format itself is read by ProtoWire.hpp, as for the graph edits.

namespace {

// The value of a varint field.
uint64_t varintOf(const char* data, const protowire::Field& f) {
    size_t pos = f.body;
    return protowire::readVarint(data, pos, f.end);
}

std::string textOf(const char* data, const protowire::Field& f) {
    return {data + f.body, f.end - f.body};
}

// One initializer (a TensorProto in [begin, end)), added to `index` when its
// data is in an external file.
void readInitializer(const char* data, size_t begin, size_t end, const std::string& file,
                     OnnxExternalIndex& index) {
    std::string          name;
    std::vector<int64_t> shape;
    int32_t              dtype    = 0;
    int64_t              length   = -1;
    int64_t              offset   = 0;
    std::string          location;
    bool                 isExt    = false;

    for (size_t p = begin; p < end;) {
        const protowire::Field t = protowire::readField(data, p, end);
        p = t.end;
        if (t.number == 1 && t.wire == 0) {
            shape.push_back(static_cast<int64_t>(varintOf(data, t)));
        } else if (t.number == 1 && t.wire == 2) {
            // packed dims
            for (size_t q = t.body; q < t.end;)
                shape.push_back(static_cast<int64_t>(protowire::readVarint(data, q, t.end)));
        } else if (t.number == 2 && t.wire == 0) {
            dtype = static_cast<int32_t>(varintOf(data, t));
        } else if (t.number == 8 && t.wire == 2) {
            name = textOf(data, t);
        } else if (t.number == 13 && t.wire == 2) {
            // external_data: StringStringEntryProto {key, value}
            std::string key, val;
            for (size_t q = t.body; q < t.end;) {
                const protowire::Field e = protowire::readField(data, q, t.end);
                q = e.end;
                if (e.wire != 2) continue;
                if (e.number == 1)      key = textOf(data, e);
                else if (e.number == 2) val = textOf(data, e);
            }
            if (key == "location") {
                location = std::move(val);
            } else if (key == "length") {
                try { length = std::stoll(val); }
                catch (...) {}   // NOLINT(bugprone-empty-catch): not a number, the length stays unknown
            } else if (key == "offset") {
                try { offset = std::stoll(val); } catch (...) { offset = -1; }
            }
        } else if (t.number == 14 && t.wire == 0) {
            // data_location: EXTERNAL = 1
            if (varintOf(data, t) == 1u) isExt = true;
        }
    }

    if (!isExt || name.empty() || location.empty() || length <= 0) return;
    std::string norm = name;
    for (char& c : norm) if (c == '.' || c == '/') c = '_';
    // Two names that differ by '.' / '/' / '_' only share one entry: the last
    // one is kept, and the log says which.
    const auto [it, inserted] = index.insert_or_assign(
        norm, ExternalTensorMeta{name, shape, dtype, location, offset, length});
    (void)it;
    if (!inserted)
        Logger::warn("parseExternalIndex: " + file + ": more than one initializer is read as '"
                     + norm + "'; kept '" + name + "'");
}

} // namespace

// ── parseExternalIndex ────────────────────────────────────────────────────────
// Parses the .onnx file (graph structure only) and returns one ExternalTensorMeta
// entry per initializer whose data_location == EXTERNAL (field 14, value 1).

failure::Result<OnnxExternalIndex> parseExternalIndex(const OnnxModelBundle& bundle) {
    const std::string onnxPathStr = bundle.onnxPath.string();
    std::ifstream f(onnxPathStr, std::ios::binary | std::ios::ate);
    if (!f) return failure::input("parseExternalIndex: cannot open " + onnxPathStr);
    const auto sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::string onnxBytes(sz, '\0');
    f.read(onnxBytes.data(), static_cast<std::streamsize>(sz));
    if (!f) return failure::input("parseExternalIndex: cannot read " + onnxPathStr);

    const char*  data  = onnxBytes.data();
    const size_t total = onnxBytes.size();
    const std::string fileName = bundle.onnxPath.filename().string();

    OnnxExternalIndex result;
    try {
        // ── Locate GraphProto (ModelProto field 7) ────────────────────────────
        size_t graphBodyStart = SIZE_MAX;
        size_t graphBodyEnd   = SIZE_MAX;
        for (size_t pos = 0; pos < total;) {
            const protowire::Field m = protowire::readField(data, pos, total);
            if (m.number == 7 && m.wire == 2) { graphBodyStart = m.body; graphBodyEnd = m.end; break; }
            pos = m.end;
        }
        if (graphBodyStart == SIZE_MAX) throw std::runtime_error("no GraphProto");

        // ── Scan GraphProto for initializer fields (5 and 6) ─────────────────
        for (size_t pos = graphBodyStart; pos < graphBodyEnd;) {
            const protowire::Field g = protowire::readField(data, pos, graphBodyEnd);
            pos = g.end;
            if (g.wire == 2 && (g.number == 5 || g.number == 6))
                readInitializer(data, g.body, g.end, fileName, result);
        }
    } catch (const std::runtime_error& e) {
        // The wire reader's errors (and "no GraphProto" above) do not know the file.
        return failure::input("parseExternalIndex: " + onnxPathStr + ": " + e.what());
    }

    Logger::info("parseExternalIndex: " + fileName
                 + " — " + std::to_string(result.size()) + " external initializer(s)");
    return result;
}

// ── readExternalTensor ────────────────────────────────────────────────────────

bool readExternalTensor(const std::filesystem::path& onnxDir,
                        const ExternalTensorMeta&    meta,
                        std::vector<float>&          out) {
    if (meta.dtype != 1 && meta.dtype != 10) return false;
    const size_t elemSize = (meta.dtype == 1) ? 4u : 2u;

    uint64_t elems = 1;
    for (const int64_t d : meta.shape) {
        if (d <= 0 || elems > (uint64_t{1} << 40) / static_cast<uint64_t>(d)) return false;
        elems *= static_cast<uint64_t>(d);
    }
    if (meta.offset < 0 || meta.length <= 0
        || static_cast<uint64_t>(meta.length) != elems * elemSize)
        return false;

    // The location is a file name written by the exporter; never follow it out
    // of the model's folder.
    const std::filesystem::path location(meta.location);
    if (location.empty() || location.has_parent_path() || location.is_absolute()) return false;

    std::ifstream f(onnxDir / location, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto fileSize = static_cast<uint64_t>(f.tellg());
    if (static_cast<uint64_t>(meta.offset) > fileSize
        || static_cast<uint64_t>(meta.length) > fileSize - static_cast<uint64_t>(meta.offset))
        return false;

    std::vector<float> values(static_cast<size_t>(elems));
    f.seekg(static_cast<std::streamoff>(meta.offset));
    if (meta.dtype == 1) {
        f.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(meta.length));
        if (!f) return false;
    } else {
        std::vector<uint16_t> raw(static_cast<size_t>(elems));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(meta.length));
        if (!f) return false;
        parallelFor(static_cast<int64_t>(raw.size()), 1 << 18, [&](int64_t first, int64_t last) {
            for (int64_t i = first; i < last; ++i)
                values[static_cast<size_t>(i)] = fp16ToFloat(raw[static_cast<size_t>(i)]);
        });
    }
    out = std::move(values);
    return true;
}

} // namespace sd
