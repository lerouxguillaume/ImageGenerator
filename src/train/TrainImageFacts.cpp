#include "TrainImageFacts.hpp"

#include <fstream>
#include <string>
#include <vector>

namespace train {

namespace {

std::uint32_t byteAt(std::string_view b, std::size_t i) {
    return static_cast<unsigned char>(b[i]);
}
std::uint32_t be16(std::string_view b, std::size_t i) { return byteAt(b, i) << 8 | byteAt(b, i + 1); }
std::uint32_t be32(std::string_view b, std::size_t i) { return be16(b, i) << 16 | be16(b, i + 2); }
std::uint32_t le16(std::string_view b, std::size_t i) { return byteAt(b, i) | byteAt(b, i + 1) << 8; }
std::uint32_t le24(std::string_view b, std::size_t i) { return le16(b, i) | byteAt(b, i + 2) << 16; }
std::uint32_t le32(std::string_view b, std::size_t i) { return le16(b, i) | le16(b, i + 2) << 16; }

ImageSize sizeOf(std::uint32_t width, std::uint32_t height) {
    // A header can say anything: sizes no image has are not sizes.
    constexpr std::uint32_t kMax = 1u << 20;
    if (width == 0 || height == 0 || width > kMax || height > kMax) return {};
    return {static_cast<int>(width), static_cast<int>(height)};
}

ImageSize pngSize(std::string_view b) {
    // Signature, then the IHDR chunk: length, "IHDR", width, height.
    if (b.size() < 24 || b.substr(12, 4) != "IHDR") return {};
    return sizeOf(be32(b, 16), be32(b, 20));
}

ImageSize jpegSize(std::string_view b) {
    // Segments after the start marker: FF, a marker byte, a length that counts
    // itself. The frame header (SOF) holds the size.
    std::size_t i = 2;
    while (i + 4 <= b.size()) {
        if (byteAt(b, i) != 0xFF) return {};
        const std::uint32_t marker = byteAt(b, i + 1);
        if (marker == 0xFF) { ++i; continue; }                       // a fill byte
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) { i += 2; continue; }   // no length
        if (marker == 0xD9 || marker == 0xDA) return {};             // the end, or the pixels: no frame header
        const std::uint32_t length = be16(b, i + 2);
        if (length < 2) return {};
        const bool frame = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (frame) {
            if (i + 9 > b.size()) return {};
            return sizeOf(be16(b, i + 7), be16(b, i + 5));
        }
        i += 2 + length;
    }
    return {};
}

ImageSize webpSize(std::string_view b) {
    // "RIFF", a length, "WEBP", then the first chunk: its name, its length, its data.
    if (b.size() < 30) return {};
    const std::string_view chunk = b.substr(12, 4);
    const std::size_t d = 20;
    if (chunk == "VP8 ") {
        if (byteAt(b, d + 3) != 0x9D || byteAt(b, d + 4) != 0x01 || byteAt(b, d + 5) != 0x2A) return {};
        return sizeOf(le16(b, d + 6) & 0x3FFF, le16(b, d + 8) & 0x3FFF);
    }
    if (chunk == "VP8L") {
        if (byteAt(b, d) != 0x2F) return {};
        const std::uint32_t bits = le32(b, d + 1);
        return sizeOf((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1);
    }
    if (chunk == "VP8X") return sizeOf(le24(b, d + 4) + 1, le24(b, d + 7) + 1);
    return {};
}

} // namespace

ImageSize imageSizeFromHeader(std::string_view b) {
    if (b.starts_with("\x89PNG\r\n\x1A\n")) return pngSize(b);
    if (b.starts_with("\xFF\xD8")) return jpegSize(b);
    if (b.size() >= 12 && b.starts_with("RIFF") && b.substr(8, 4) == "WEBP") return webpSize(b);
    return {};
}

ImageFacts readImageFacts(const std::filesystem::path& file) {
    ImageFacts facts;
    std::ifstream f(file, std::ios::binary);
    if (!f) return facts;

    // The header is in the first bytes; a JPEG may carry a preview image
    // before its frame header, so a megabyte is kept for it.
    constexpr std::size_t kHeaderBytes = 1 << 20;
    std::string       header;
    std::vector<char> buffer(1 << 16);
    std::uint64_t     hash = 14695981039346656037ull;
    while (f) {
        f.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::size_t got = static_cast<std::size_t>(f.gcount());
        for (std::size_t i = 0; i < got; ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ull;
        }
        if (header.size() < kHeaderBytes) header.append(buffer.data(), got);
        facts.bytes += got;
    }
    facts.hash = hash;
    facts.size = imageSizeFromHeader(header);
    return facts;
}

} // namespace train
