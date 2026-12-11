#pragma once
#include <string_view>

// The lines a Python script of the app prints for the app to read, among the
// lines it prints for the log (scripts/import_model.py, scripts/train_lora.py,
// and the Python setup's own "ERROR:" lines):
//
//   PROGRESS:<what>     where the script is; <what> is the script's own
//   VERIFY:<result>     a check of the model, or the end of the checks
//   ERROR:<message>     why it failed, on one line
//
// A tag counts at the very start of a line only. This is the one reader of the
// tags; what a <what> or a <result> means is each caller's (the import's steps
// in ImportPlan.hpp, the training's in train::parseOutputLine).
namespace script_protocol {

enum class Kind { Text, Progress, Verify, Error };

struct Line {
    Kind kind = Kind::Text;
    // What follows the tag; the whole line for Text. Without the end of line.
    // A view into the line that was given: it lives as long as that one.
    std::string_view rest;
};

constexpr Line parse(std::string_view line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.remove_suffix(1);
    constexpr std::string_view kProgress = "PROGRESS:", kVerify = "VERIFY:", kError = "ERROR:";
    if (line.starts_with(kProgress)) return {Kind::Progress, line.substr(kProgress.size())};
    if (line.starts_with(kVerify)) return {Kind::Verify, line.substr(kVerify.size())};
    if (line.starts_with(kError)) return {Kind::Error, line.substr(kError.size())};
    return {Kind::Text, line};
}

// The message of an ERROR: line; empty for any other line.
constexpr std::string_view errorOf(std::string_view line) {
    const Line parsed = parse(line);
    return parsed.kind == Kind::Error ? parsed.rest : std::string_view{};
}

} // namespace script_protocol
