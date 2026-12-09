#pragma once
// The Linux file chooser is the `zenity` program. What is pure about using it
// is here, headless and in domain_tests: the command as an argument vector
// (never a shell line: a folder name with a quote in it is one argument like
// any other) and the reading of its answer.
#include <functional>
#include <string>
#include <vector>

namespace platform {

// What a file chooser shows: "Images" for *.png, *.jpg ...
struct FileFilter {
    std::string              label;
    std::vector<std::string> patterns;   // "*.png"
};

// `zenity --file-selection ...`. `directory`: a folder is chosen. An empty
// filter shows every file; an empty `startDir` starts where zenity likes.
// `multiple`: several files can be chosen, written one a line.
std::vector<std::string> zenityArgs(const std::string& title, bool directory,
                                    const FileFilter& filter, const std::string& startDir,
                                    bool multiple = false);

// The path chosen, from everything zenity wrote: its answer is a line on its
// standard output, and GTK warnings may be written around it (the two streams
// arrive mixed). The last line that names something that exists; "" when the
// chooser was closed without a choice.
std::string chosenPath(const std::vector<std::string>& lines,
                       const std::function<bool(const std::string&)>& exists);

// The same for a chooser of several files (`multiple`): every line that names
// something that exists, in the order written, none twice.
std::vector<std::string> chosenPaths(const std::vector<std::string>& lines,
                                     const std::function<bool(const std::string&)>& exists);

} // namespace platform
