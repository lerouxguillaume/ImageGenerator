#include "ZenityCommand.hpp"

#include <algorithm>
#include <utility>

namespace platform {

std::vector<std::string> zenityArgs(const std::string& title, bool directory,
                                    const FileFilter& filter, const std::string& startDir,
                                    bool multiple) {
    std::vector<std::string> args = {"zenity", "--file-selection"};
    if (directory) args.push_back("--directory");
    if (multiple) {
        // One path a line: zenity's own separator is '|', which a file name may hold.
        args.push_back("--multiple");
        args.push_back("--separator=\n");
    }
    args.push_back("--title=" + title);
    if (!filter.patterns.empty()) {
        std::string value = filter.label + " |";
        for (const std::string& pattern : filter.patterns) value += " " + pattern;
        args.push_back("--file-filter=" + value);
    }
    // The trailing slash makes zenity open the folder instead of selecting it
    // in its parent.
    if (!startDir.empty())
        args.push_back("--filename=" + startDir + (startDir.back() == '/' ? "" : "/"));
    return args;
}

std::string chosenPath(const std::vector<std::string>& lines,
                       const std::function<bool(const std::string&)>& exists) {
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        std::string line = *it;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (!line.empty() && exists(line)) return line;
    }
    return {};
}

std::vector<std::string> chosenPaths(const std::vector<std::string>& lines,
                                     const std::function<bool(const std::string&)>& exists) {
    std::vector<std::string> out;
    for (std::string line : lines) {
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty() || !exists(line)) continue;
        if (std::find(out.begin(), out.end(), line) == out.end()) out.push_back(std::move(line));
    }
    return out;
}

} // namespace platform
