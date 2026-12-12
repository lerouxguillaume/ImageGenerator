#include "TrainRun.hpp"
#include "../platform/ScriptProtocol.hpp"

#include <charconv>

namespace train {

namespace fs = std::filesystem;

namespace {

fs::path pathOfUtf8(std::string_view s) { return fs::path(std::u8string(s.begin(), s.end())); }

// The shortest text that reads back as the same number: "8", "0.0001".
std::string numberText(float value) {
    char buffer[32];
    const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed);
    return ec == std::errc{} ? std::string(buffer, end) : std::to_string(value);
}

bool readInt(std::string_view text, int& value) {
    if (text.empty()) return false;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    return ec == std::errc{} && end == text.data() + text.size() && value >= 0;
}

} // namespace

fs::path epochsFolder(const fs::path& loraDir, std::string_view name) {
    return loraDir / pathOfUtf8(std::string(name) + "_epochs");
}
fs::path loraFile(const fs::path& loraDir, std::string_view name) {
    return loraDir / pathOfUtf8(std::string(name) + ".safetensors");
}
fs::path runOutputFile(const fs::path& loraDir, std::string_view name) {
    return epochsFolder(loraDir, name) / pathOfUtf8(std::string(name) + ".safetensors");
}
fs::path imageListFile(const fs::path& loraDir, std::string_view name) {
    return epochsFolder(loraDir, name) / "images.txt";
}
fs::path trainLogFile(const fs::path& loraDir, std::string_view name) {
    return epochsFolder(loraDir, name) / "train.log";
}

bool nameTaken(const fs::path& loraDir, std::string_view name) {
    std::error_code ec;
    return fs::exists(loraFile(loraDir, name), ec) || fs::exists(epochsFolder(loraDir, name), ec);
}

std::string freeName(const fs::path& loraDir, std::string_view base) {
    std::string name(base);
    // Piece by piece, not `std::string(base) + "_" + ...`: GCC 16 reads a copy
    // of a text over itself into that sum (-Wrestrict, a false alarm in its
    // own string code), and a warning stops the build of this library.
    for (int n = 2; nameTaken(loraDir, name) && n < 10000; ++n) {
        name.assign(base);
        name += '_';
        name += std::to_string(n);
    }
    return name;
}

std::string imageListText(const std::vector<std::string>& names) {
    std::string text;
    for (const std::string& name : names) text += name + "\n";
    return text;
}

std::vector<std::string> scriptArguments(const TrainRequest& request, const fs::path& script) {
    const PresetNumbers n    = numbersOf(request.settings.preset);
    const std::string&  name = request.settings.name;
    // Paths as the app gives them to a process everywhere else (Subprocess):
    // their own text, which on Windows is not UTF-8.
    std::vector<std::string> args{
        script.string(),
        "--checkpoint", request.checkpoint.string(),
        "--images", request.datasetFolder.string(),
        "--image-list", imageListFile(request.loraDir, name).string(),
        "--output", runOutputFile(request.loraDir, name).string(),
        "--rank", std::to_string(n.rank),
        "--alpha", numberText(n.alpha),
        "--lr", numberText(n.lr),
        "--steps", std::to_string(stepsOf(request.settings)),
    };
    // Last, and only when there is one: an empty argument is lost by some shells.
    if (!request.settings.trigger.empty()) {
        args.push_back("--trigger");
        args.push_back(request.settings.trigger);
    }
    return args;
}

OutputLine parseOutputLine(std::string_view line) {
    // The tags are script_protocol's; the training has no VERIFY: line, so one
    // is a line of text like any other.
    const script_protocol::Line parsed = script_protocol::parse(line);
    OutputLine out;
    if (parsed.kind == script_protocol::Kind::Error) {
        out.kind = OutputLine::Kind::Error;
        out.text = parsed.rest;
        return out;
    }
    if (parsed.kind != script_protocol::Kind::Progress) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.remove_suffix(1);
        out.text = line;
        return out;
    }
    const std::string_view what = parsed.rest;
    constexpr std::string_view kTraining = "training:", kSaved = "saved:";
    out.kind = OutputLine::Kind::Progress;
    if (what == "loading") out.kind = OutputLine::Kind::Loading;
    else if (what == "caching") out.kind = OutputLine::Kind::Caching;
    else if (what == "done") out.kind = OutputLine::Kind::Done;
    else if (what.starts_with(kSaved) && what.size() > kSaved.size()) {
        out.kind = OutputLine::Kind::Saved;
        out.text = what.substr(kSaved.size());
    } else if (what.starts_with(kTraining)) {
        const std::string_view counts = what.substr(kTraining.size());
        const std::size_t      slash  = counts.find('/');
        int step = 0, total = 0;
        if (slash != std::string_view::npos && readInt(counts.substr(0, slash), step)
            && readInt(counts.substr(slash + 1), total) && total > 0 && step <= total) {
            out.kind  = OutputLine::Kind::Training;
            out.step  = step;
            out.total = total;
        }
    }
    return out;
}

} // namespace train
