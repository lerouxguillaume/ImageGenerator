#include "HeadlessSystem.hpp"

#include "CommandLine.hpp"
#include "HeadlessArgs.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../import/PythonEnvManager.hpp"
#include "../platform/ExecutablePath.hpp"

#include <iostream>
#include <optional>
#include <string>

using namespace headless;

int runGpuInfo(int, char**) {
    const gpu::GpuMemory m = gpu::readGpuMemory();
    std::cout << "GPU memory: " << gpu::describe(m) << "\n";
    if (m.detected)
        std::cout << "total=" << m.totalMb << " MiB  used=" << m.usedMb << " MiB  free="
                  << m.freeMb() << " MiB  meter=\"" << gpu::meterTip(m) << "\"\n";
    return m.detected ? 0 : 1;
}

int runPythonEnv(int, char**) {
    PythonEnvManager env(platform::localDataDir(),
                         platform::executableDir() / "scripts" / "requirements_import.txt");
    const auto name = [](const std::optional<pyenv::State>& s) {
        return s ? std::string(pyenv::stateId(*s)) : std::string("none");
    };
    std::cout << "Python packages: " << name(env.installedState()) << " installed, "
              << name(env.wantedState()) << " for this computer\n";
    const bool ok = env.setup([](const std::string& line) { std::cout << line << "\n" << std::flush; });
    std::cout << "python-env " << (ok ? "OK: " : "FAILED: ") << name(env.installedState()) << " installed\n";
    return ok ? 0 : 1;
}
