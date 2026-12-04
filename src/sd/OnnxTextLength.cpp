#include "OnnxTextLength.hpp"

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

using Bytes = std::string;   // a protobuf message or a part of one

struct Field {
    int         number = 0;
    int         wire   = 0;
    std::size_t begin  = 0;   // first byte of the tag
    std::size_t body   = 0;   // first byte of the payload (wire type 2), else of the value
    std::size_t end    = 0;   // one past the field
};

std::uint64_t readVarint(const char* d, std::size_t& pos, std::size_t end) {
    std::uint64_t v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (pos >= end) throw std::runtime_error("truncated varint");
        const auto b = static_cast<unsigned char>(d[pos++]);
        v |= static_cast<std::uint64_t>(b & 0x7F) << shift;
        if (!(b & 0x80)) return v;
    }
    throw std::runtime_error("varint too long");
}

void writeVarint(Bytes& out, std::uint64_t v) {
    while (v >= 0x80) { out.push_back(static_cast<char>((v & 0x7F) | 0x80)); v >>= 7; }
    out.push_back(static_cast<char>(v));
}

// The field that starts at `pos` of a message ending at `end`.
Field readField(const char* d, std::size_t pos, std::size_t end) {
    Field f;
    f.begin = pos;
    const std::uint64_t tag = readVarint(d, pos, end);
    f.number = static_cast<int>(tag >> 3);
    f.wire   = static_cast<int>(tag & 7);
    f.body   = pos;
    std::uint64_t len = 0;
    switch (f.wire) {
        case 0: readVarint(d, pos, end); f.end = pos; return f;
        case 1: len = 8; break;
        case 5: len = 4; break;
        case 2: len = readVarint(d, pos, end); f.body = pos; break;
        default: throw std::runtime_error("unsupported wire type");
    }
    if (len > end - pos) throw std::runtime_error("field exceeds its message");
    f.end = pos + static_cast<std::size_t>(len);
    return f;
}

void writeLenField(Bytes& out, int number, const Bytes& payload) {
    writeVarint(out, (static_cast<std::uint64_t>(number) << 3) | 2);
    writeVarint(out, payload.size());
    out += payload;
}

// `msg` with its `index`-th length-delimited field numbered `number` replaced
// by rewrite(payload). False when there is no such field or rewrite refuses.
template <typename Rewrite>
bool rewriteNth(const char* d, std::size_t begin, std::size_t end, int number, int index,
                Rewrite&& rewrite, Bytes& out) {
    int seen = 0;
    bool done = false;
    for (std::size_t pos = begin; pos < end;) {
        const Field f = readField(d, pos, end);
        if (!done && f.number == number && f.wire == 2 && seen++ == index) {
            Bytes payload;
            if (!rewrite(f.body, f.end, payload)) return false;
            writeLenField(out, number, payload);
            done = true;
        } else {
            out.append(d + f.begin, f.end - f.begin);
        }
        pos = f.end;
    }
    return done;
}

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
        return std::nullopt;
    }
}

} // namespace sd
