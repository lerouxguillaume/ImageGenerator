#pragma once
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// The packages of the app's Python environment (the import, the image engine,
// the training), and the pip commands that install them. No process, no file:
// covered by domain_tests. PythonEnvManager reads the files and runs the
// commands.
//
// Which packages is the computer's, never a choice (wantedFor): until
// 2026-12-18 it was one, a switch of the Settings page and the .state file of
// the environment's folder, which nothing reads any more.
// Light: the packages of requirements_import.txt as pip installs them (a torch
// for the processor on Windows, the CUDA one on Linux; onnxruntime).
// Cuda: on Windows with an NVIDIA card, the same environment with the CUDA
// build of the same torch version and onnxruntime-gpu in place of
// onnxruntime. pip does not swap either by itself:
// "2.15.0+cpu" satisfies "torch==2.15.0", and onnxruntime and onnxruntime-gpu
// install into the same folder, so each is uninstalled before the other goes in
// (roadmap.md at f79a66f, "Training a LoRA", step 2: the trial of 2026-12-09 on Windows).
namespace pyenv {

enum class State { Light, Cuda };

std::string_view     stateId(State state);            // "light" / "cuda"
std::optional<State> stateFromId(std::string_view id);

// The index of download.pytorch.org the CUDA torch comes from. It goes with
// the torch pin: a torch version has its CUDA builds on some indexes only
// (2.15.0: cu132 and cu134, and cu132 is the one a driver from 580 on takes).
inline constexpr std::string_view kTorchCudaIndex = "cu132";
std::string torchCudaIndexUrl();

// What the CUDA packages cost, for the window: the torch file to download (the
// environment then takes 3.7 GB on disk where the light packages take 1.1).
// Measured on Windows on 2026-12-09; it goes with the torch pin too.
inline constexpr std::string_view kCudaDownloadGb = "2.1";

// Whether this build is the one whose packages depend on the card (Windows).
#ifdef _WIN32
inline constexpr bool kWindows = true;
#else
inline constexpr bool kWindows = false;
#endif

// The packages of a computer: the CUDA ones on Windows with an NVIDIA card,
// the light ones everywhere else (on Linux they hold the CUDA torch already).
State stateOf(bool nvidiaCardDetected, bool windows = kWindows);

// The packages a setup installs: the computer's, and the CUDA ones for as
// long as the environment holds them. Nothing goes back to light: a card that
// one start does not detect (its library not read) must not take 2 GB away.
State wantedFor(State computer, std::optional<State> installed);

// Whether these packages run on the graphics card, which a training needs.
bool forTheCard(State installed, bool windows = kWindows);

// The two versions the swap needs, read from the pins file ("torch==2.15.0",
// "onnxruntime==1.32.0"), so that both states hold the same versions. Absent
// when either line is missing or is not an exact pin.
struct Pins {
    std::string torch;
    std::string onnxruntime;
    // Empty when the pins file names none. It is built for one build of
    // torch, so wherever torch is swapped it goes with it, from the same index.
    std::string torchvision;
    bool operator==(const Pins&) const = default;
};
std::optional<Pins> parsePins(std::string_view requirementsText);

// The sentinel (.setup_complete). First line: the signature of the pins file
// the packages were installed from. Second line: the state that was installed
// ("state:cuda"); none means light, which is what the first sentinels say. Absent when there is no first line or the second is unknown.
struct Sentinel {
    std::string signature;
    State       installed = State::Light;
};
std::optional<Sentinel> parseSentinel(std::string_view text);
std::string             sentinelText(std::string_view signature, State installed);

// The signature of a pins file: of what pip reads in it, and of nothing else.
// Comments, empty lines, spaces and the kind of line ends are left out, so a
// reworded comment or a file saved with other line ends is the same pins (QA
// pass 33: one comment line changed and the app asked for the CUDA install
// again, every package being the pinned one). The order of the lines counts.
std::string pinsSignature(std::string_view requirementsText);
// The signature written until 2026-12-10: of every byte of the file.
std::string wholeFileSignature(std::string_view requirementsText);
// The signature a sentinel holds is this pins file's. One of the form of
// before is accepted while the file is byte for byte the one it was made from,
// so that the change of form asks nobody for an install.
bool signatureCurrent(std::string_view recorded, std::string_view requirementsText);

// What is known of the environment before a setup.
struct Situation {
    State wanted = State::Light;   // wantedFor()
    // From the sentinel. None: no sentinel, so never set up, or a setup or a
    // swap that did not finish (the sentinel is removed before a swap starts).
    std::optional<State> installed;
    // The sentinel's signature is the pins file's.
    bool pinsCurrent = false;
    // The environment is there without a sentinel: a setup or a swap did not
    // finish, so the packages may be those of either state, or half of each.
    bool unfinished = false;
};

// Nothing to install: the sentinel says the wanted state, from these pins.
// (PythonEnvManager::isReady also checks that the environment still works.)
bool upToDate(const Situation& s);

// The pip commands of a setup, in order, each the arguments after
// "python -m pip". Empty when upToDate().
//
// - light wanted, the CUDA packages cannot be there: the plain install of the
//   pins file.
// - light wanted, they may be there: torch and both ONNX Runtime packages
//   uninstalled, then the plain install.
// - cuda wanted, a light state from these pins: the swap alone (torch and
//   onnxruntime uninstalled, torch from the CUDA index, onnxruntime-gpu).
// A pinned torchvision is uninstalled and installed with torch, in the same
// commands: pip then takes the pair built for each other.
// - cuda wanted, anything else (first setup, changed pins, an unfinished
//   swap): onnxruntime-gpu uninstalled first, since the plain install would
//   put onnxruntime beside it; the plain install; then the swap.
//
// constraintsFile (scripts/constraints_import.txt, kConstraintsFileName beside
// the pins file) holds the packages the pins file does not name to the
// versions of the validated environment: every install from PyPI takes it
// (-c). Empty: none. The install of torch from its CUDA index does not take
// it: that index holds few versions of torch's own dependencies, which the
// plain install has put there already, and the check before a swap
// (checkCommands) asks that index for everything.
std::vector<std::vector<std::string>> pipCommands(const Situation& s, const Pins& pins,
                                                  const std::string& requirementsFile,
                                                  const std::string& constraintsFile);

inline constexpr std::string_view kConstraintsFileName = "constraints_import.txt";

// The setup's first command: pip itself, at the version the constraints file
// holds it to (the latest when there is none).
std::vector<std::string> pipSelfCommand(const std::string& constraintsFile);

// True when one of the commands uninstalls: the environment is then in no
// state until the last one has run, and the sentinel must not say otherwise.
bool swapsPackages(const std::vector<std::vector<std::string>>& commands);

// The checks run before the first uninstall, so that a change does not take a
// working environment apart and then find that it cannot install (QA pass 28:
// pip could reach nothing, and torch was already gone). Each install command
// of the setup, as a dry run:
// - `--ignore-installed`: without it pip asks its index nothing, since what is
//   installed already satisfies the pins ("2.15.0+cpu" is "torch==2.15.0");
// - `--no-cache-dir`: an index page read some minutes ago would answer in
//   place of a network that no longer does.
// pip then reads the packages' descriptions only; no package file comes down.
// Empty when the setup uninstalls nothing, or when no sentinel is there:
// nothing is known to work, so there is nothing to keep.
std::vector<std::vector<std::string>> checkCommands(const Situation& s,
                                                    const std::vector<std::vector<std::string>>& commands);

// A folder of site-packages that pip left behind. To uninstall a package pip
// first moves its folder aside under a name that starts with `~` ("torch" to
// "~orch"), and deletes that copy once the uninstall holds. On Windows the
// copies were seen to stay after changes that ended well (QA pass 29: four of
// them, 3.5 GB, nothing in pip's output). No package can have such a name, and
// pip itself passes over them as invalid. The name alone is the rule; where it
// is looked for and when is PythonEnvManager's.
bool isPipLeftover(std::string_view folderName);

} // namespace pyenv
