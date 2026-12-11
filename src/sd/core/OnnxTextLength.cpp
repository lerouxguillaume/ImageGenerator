#include "OnnxTextLength.hpp"
#include "ProtoWire.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

// Protobuf, as far as this needs it. Wire types: 0 varint, 1 fixed 64,
// 2 length-delimited, 5 fixed 32. Field numbers used:
//   ModelProto        7  graph
//   GraphProto        11 input (ValueInfoProto), 13 value_info
//   ValueInfoProto    1  name, 2 type (TypeProto)
//   TypeProto         1  tensor_type (TypeProto.Tensor)
//   TypeProto.Tensor  2  shape (TensorShapeProto)
//   TensorShapeProto  1  dim (repeated Dimension)
//   Dimension         1  dim_value, 2 dim_param
namespace sd {

namespace {

using namespace protowire;

// Dimension → one with a free length. False when it is not a fixed length.
bool freeDimension(const char* d, std::size_t begin, std::size_t end, Bytes& out) {
    bool fixed = false;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        if (f.number == 1 && f.wire == 0) fixed = true;
        else if (f.number == 2)           return false;   // already named: free
        pos = f.end;
    }
    if (!fixed) return false;
    writeLenField(out, 2, "text_len");
    return true;
}

// ValueInfoProto of the text input → its second dimension freed.
bool freeInput(const char* d, std::size_t begin, std::size_t end, Bytes& out) {
    const auto shape = [&](std::size_t b, std::size_t e, Bytes& o) {
        return rewriteNth(d, b, e, 1, 1, [&](std::size_t b2, std::size_t e2, Bytes& o2) {
            return freeDimension(d, b2, e2, o2); }, o);
    };
    const auto tensor = [&](std::size_t b, std::size_t e, Bytes& o) { return rewriteNth(d, b, e, 2, 0, shape, o); };
    const auto type   = [&](std::size_t b, std::size_t e, Bytes& o) { return rewriteNth(d, b, e, 1, 0, tensor, o); };
    return rewriteNth(d, begin, end, 2, 0, type, out);
}

std::string inputName(const char* d, std::size_t begin, std::size_t end) {
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        if (f.number == 1 && f.wire == 2) return std::string(d + f.body, f.end - f.body);
        pos = f.end;
    }
    return {};
}

// GraphProto → the named input freed, value_info left out.
bool freeGraph(const char* d, std::size_t begin, std::size_t end, const std::string& name, Bytes& out) {
    bool done = false;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        pos = f.end;
        if (f.number == 13 && f.wire == 2) continue;
        if (!done && f.number == 11 && f.wire == 2 && inputName(d, f.body, f.end) == name) {
            Bytes payload;
            if (!freeInput(d, f.body, f.end, payload)) return false;
            writeLenField(out, 11, payload);
            done = true;
            continue;
        }
        out.append(d + f.begin, f.end - f.begin);
    }
    return done;
}

} // namespace

std::optional<std::vector<char>> freeTextLength(const std::vector<char>& onnxBytes,
                                                const std::string& name) {
    try {
        const char* d = onnxBytes.data();
        Bytes out;
        out.reserve(onnxBytes.size());
        const bool done = rewriteNth(d, 0, onnxBytes.size(), 7, 0,
            [&](std::size_t b, std::size_t e, Bytes& o) { return freeGraph(d, b, e, name, o); }, out);
        if (!done) return std::nullopt;
        return std::vector<char>(out.begin(), out.end());
    } catch (const std::exception&) {
        // Not a graph the wire reader follows: no edited copy, the caller
        // loads the file as it is.
        return std::nullopt;
    }
}

} // namespace sd
