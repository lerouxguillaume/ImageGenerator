#pragma once
// Protobuf wire format, as far as the edits of an ONNX graph file need it
// (OnnxTextLength, OnnxControlInputs). The ONNX protobuf library is not linked.
// Wire types: 0 varint, 1 fixed 64, 2 length-delimited, 5 fixed 32.
// Everything throws std::runtime_error on a malformed message.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sd::protowire {

using Bytes = std::string;   // a protobuf message or a part of one

struct Field {
    int         number = 0;
    int         wire   = 0;
    std::size_t begin  = 0;   // first byte of the tag
    std::size_t body   = 0;   // first byte of the payload (wire type 2), else of the value
    std::size_t end    = 0;   // one past the field
};

inline std::uint64_t readVarint(const char* d, std::size_t& pos, std::size_t end) {
    std::uint64_t v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (pos >= end) throw std::runtime_error("truncated varint");
        const auto b = static_cast<unsigned char>(d[pos++]);
        v |= static_cast<std::uint64_t>(b & 0x7F) << shift;
        if (!(b & 0x80)) return v;
    }
    throw std::runtime_error("varint too long");
}

inline void writeVarint(Bytes& out, std::uint64_t v) {
    while (v >= 0x80) { out.push_back(static_cast<char>((v & 0x7F) | 0x80)); v >>= 7; }
    out.push_back(static_cast<char>(v));
}

// The field that starts at `pos` of a message ending at `end`.
inline Field readField(const char* d, std::size_t pos, std::size_t end) {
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

inline void writeLenField(Bytes& out, int number, const Bytes& payload) {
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

inline void writeVarintField(Bytes& out, int number, std::uint64_t v) {
    writeVarint(out, static_cast<std::uint64_t>(number) << 3);
    writeVarint(out, v);
}

} // namespace sd::protowire
