#pragma once
// How a command says that its work failed: the user's words to the terminal,
// the same with the detail to the log (failure::of, the conversion the jobs of
// the window use). `what` is the command's name for it: "generate",
// "then-upscale".
#include "../failure/Failure.hpp"
#include "../managers/Logger.hpp"

#include <exception>
#include <iostream>
#include <string>

namespace headless {

inline void reportFailure(const std::string& what, const std::exception& e) {
    const failure::Failure f = failure::of(e);
    Logger::error(what + " failed: " + f.logText());
    std::cerr << what << " failed: " << f.userText << "\n";
}

} // namespace headless
