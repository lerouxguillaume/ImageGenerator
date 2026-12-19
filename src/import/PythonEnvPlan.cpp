#include "PythonEnvPlan.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <sstream>

namespace pyenv {

namespace {

std::string_view trimmed(std::string_view s) {
    const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && blank(s.front())) s.remove_prefix(1);
    while (!s.empty() && blank(s.back())) s.remove_suffix(1);
    return s;
}

// The lines of a text, trimmed, in order.
std::vector<std::string_view> linesOf(std::string_view text) {
    std::vector<std::string_view> lines;
    while (!text.empty()) {
        const auto end = text.find('\n');
        lines.push_back(trimmed(text.substr(0, end)));
        if (end == std::string_view::npos) break;
        text.remove_prefix(end + 1);
    }
    return lines;
}

constexpr std::string_view kStatePrefix = "state:";

// FNV-1a, 64 bits, as `<prefix><hex>`.
std::string fnv1a(std::string_view prefix, std::string_view bytes) {
    std::uint64_t h = 14695981039346656037ull;
    for (const char c : bytes) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ull;
    }
    std::ostringstream out;
    out << prefix << std::hex << h;
    return out.str();
}

} // namespace

std::string_view stateId(State state) {
    return state == State::Cuda ? "cuda" : "light";
}

std::optional<State> stateFromId(std::string_view id) {
    if (id == "light") return State::Light;
    if (id == "cuda") return State::Cuda;
    return std::nullopt;
}

std::string torchCudaIndexUrl() {
    return "https://download.pytorch.org/whl/" + std::string(kTorchCudaIndex);
}

State stateOf(bool nvidiaCardDetected, bool windows) {
    return windows && nvidiaCardDetected ? State::Cuda : State::Light;
}

State wantedFor(State computer, std::optional<State> installed) {
    return computer == State::Cuda || installed == State::Cuda ? State::Cuda : State::Light;
}

bool forTheCard(State installed, bool windows) {
    return !windows || installed == State::Cuda;
}

std::optional<Pins> parsePins(std::string_view requirementsText) {
    Pins pins;
    for (std::string_view line : linesOf(requirementsText)) {
        line = trimmed(line.substr(0, line.find('#')));
        const auto eq = line.find("==");
        if (eq == std::string_view::npos) continue;
        const std::string_view name    = trimmed(line.substr(0, eq));
        const std::string_view version = trimmed(line.substr(eq + 2));
        // An exact version and nothing after it: "2.15.0", not "2.15.0 ; marker".
        const bool plain = !version.empty()
            && std::all_of(version.begin(), version.end(), [](char c) {
                   return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == '.';
               });
        if (!plain) continue;
        if (name == "torch") pins.torch = version;
        if (name == "onnxruntime") pins.onnxruntime = version;
        if (name == "torchvision") pins.torchvision = version;
    }
    if (pins.torch.empty() || pins.onnxruntime.empty()) return std::nullopt;
    return pins;
}

std::optional<Sentinel> parseSentinel(std::string_view text) {
    const std::vector<std::string_view> lines = linesOf(text);
    if (lines.empty() || lines[0].empty()) return std::nullopt;
    Sentinel s;
    s.signature = lines[0];
    if (lines.size() > 1 && !lines[1].empty()) {
        if (!lines[1].starts_with(kStatePrefix)) return std::nullopt;
        const auto state = stateFromId(lines[1].substr(kStatePrefix.size()));
        if (!state) return std::nullopt;
        s.installed = *state;
    }
    return s;
}

std::string sentinelText(std::string_view signature, State installed) {
    return std::string(signature) + "\n" + std::string(kStatePrefix) + std::string(stateId(installed)) + "\n";
}

std::string pinsSignature(std::string_view requirementsText) {
    std::string pins;
    for (std::string_view line : linesOf(requirementsText)) {
        // A comment, as pip reads one: a `#` that starts the line or follows a blank.
        for (std::size_t i = 0; i < line.size(); ++i)
            if (line[i] == '#' && (i == 0 || line[i - 1] == ' ' || line[i - 1] == '\t')) {
                line = line.substr(0, i);
                break;
            }
        std::string kept;
        for (const char c : line)
            if (c != ' ' && c != '\t' && c != '\r') kept += c;
        if (!kept.empty()) pins += kept + "\n";
    }
    return fnv1a("pins-fnv1a:", pins);
}

std::string wholeFileSignature(std::string_view requirementsText) {
    return fnv1a("requirements-fnv1a:", requirementsText);
}

bool signatureCurrent(std::string_view recorded, std::string_view requirementsText) {
    return recorded == pinsSignature(requirementsText) || recorded == wholeFileSignature(requirementsText);
}

bool upToDate(const Situation& s) {
    return s.installed && s.pinsCurrent && *s.installed == s.wanted;
}

namespace {
std::vector<std::string> constrained(std::vector<std::string> command, const std::string& constraintsFile) {
    if (!constraintsFile.empty()) command.insert(command.end(), {"-c", constraintsFile});
    return command;
}
} // namespace

std::vector<std::string> pipSelfCommand(const std::string& constraintsFile) {
    return constrained({"install", "--upgrade", "pip"}, constraintsFile);
}

std::vector<std::vector<std::string>> pipCommands(const Situation& s, const Pins& pins,
                                                  const std::string& requirementsFile,
                                                  const std::string& constraintsFile) {
    std::vector<std::vector<std::string>> commands;
    if (upToDate(s)) return commands;

    const std::vector<std::string> plainInstall =
        constrained({"install", "-r", requirementsFile}, constraintsFile);
    // The CUDA packages are there, or may be: the sentinel says so, or no
    // sentinel says what a setup that did not finish left.
    const bool mayHoldCuda = s.installed == State::Cuda || (!s.installed && s.unfinished);

    // torch, and the torchvision built for it when one is pinned.
    const bool               vision = !pins.torchvision.empty();
    std::vector<std::string> torchNames{"torch"};
    if (vision) torchNames.push_back("torchvision");
    const auto uninstall = [&](std::initializer_list<const char*> others) {
        std::vector<std::string> command{"uninstall", "-y"};
        command.insert(command.end(), torchNames.begin(), torchNames.end());
        command.insert(command.end(), others.begin(), others.end());
        return command;
    };

    if (s.wanted == State::Light) {
        if (mayHoldCuda) commands.push_back(uninstall({"onnxruntime", "onnxruntime-gpu"}));
        commands.push_back(plainInstall);
        return commands;
    }

    const bool lightFromThesePins = s.installed == State::Light && s.pinsCurrent;
    if (!lightFromThesePins) {
        commands.push_back({"uninstall", "-y", "onnxruntime-gpu"});
        commands.push_back(plainInstall);
    }
    commands.push_back(uninstall({"onnxruntime"}));
    std::vector<std::string> fromCudaIndex{"install", "torch==" + pins.torch};
    if (vision) fromCudaIndex.push_back("torchvision==" + pins.torchvision);
    fromCudaIndex.insert(fromCudaIndex.end(), {"--index-url", torchCudaIndexUrl()});
    commands.push_back(std::move(fromCudaIndex));
    commands.push_back(constrained({"install", "onnxruntime-gpu==" + pins.onnxruntime}, constraintsFile));
    return commands;
}

bool swapsPackages(const std::vector<std::vector<std::string>>& commands) {
    return std::any_of(commands.begin(), commands.end(), [](const std::vector<std::string>& c) {
        return !c.empty() && c.front() == "uninstall";
    });
}

std::vector<std::vector<std::string>> checkCommands(const Situation& s,
                                                    const std::vector<std::vector<std::string>>& commands) {
    std::vector<std::vector<std::string>> checks;
    if (!s.installed || !swapsPackages(commands)) return checks;
    for (const std::vector<std::string>& command : commands) {
        if (command.empty() || command.front() != "install") continue;
        std::vector<std::string> check = command;
        check.insert(check.end(), {"--dry-run", "--ignore-installed", "--no-cache-dir"});
        checks.push_back(std::move(check));
    }
    return checks;
}

bool isPipLeftover(std::string_view folderName) {
    return folderName.size() > 1 && folderName.front() == '~';
}

} // namespace pyenv
