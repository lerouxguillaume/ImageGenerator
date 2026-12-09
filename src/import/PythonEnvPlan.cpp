#include "PythonEnvPlan.hpp"

#include <algorithm>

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

bool cudaStateOffered(bool nvidiaCardDetected) {
#ifdef _WIN32
    return nvidiaCardDetected;
#else
    (void)nvidiaCardDetected;
    return false;
#endif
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

State wantedFromText(std::string_view text) {
    return stateFromId(trimmed(text)).value_or(State::Light);
}

bool upToDate(const Situation& s) {
    return s.installed && s.pinsCurrent && *s.installed == s.wanted;
}

std::vector<std::vector<std::string>> pipCommands(const Situation& s, const Pins& pins,
                                                  const std::string& requirementsFile) {
    std::vector<std::vector<std::string>> commands;
    if (upToDate(s)) return commands;

    const std::vector<std::string> plainInstall{"install", "-r", requirementsFile};
    // The CUDA packages are there, or may be: the sentinel says so, or the
    // switch was used and no sentinel says what the last setup left.
    const bool mayHoldCuda = s.installed == State::Cuda || (!s.installed && s.switchUsed);

    if (s.wanted == State::Light) {
        if (mayHoldCuda) commands.push_back({"uninstall", "-y", "torch", "onnxruntime", "onnxruntime-gpu"});
        commands.push_back(plainInstall);
        return commands;
    }

    const bool lightFromThesePins = s.installed == State::Light && s.pinsCurrent;
    if (!lightFromThesePins) {
        commands.push_back({"uninstall", "-y", "onnxruntime-gpu"});
        commands.push_back(plainInstall);
    }
    commands.push_back({"uninstall", "-y", "torch", "onnxruntime"});
    commands.push_back({"install", "torch==" + pins.torch, "--index-url", torchCudaIndexUrl()});
    commands.push_back({"install", "onnxruntime-gpu==" + pins.onnxruntime});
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

std::optional<State> wantedAfterFailedCheck(const Situation& s) {
    if (s.installed && *s.installed != s.wanted) return s.installed;
    return std::nullopt;
}

} // namespace pyenv
