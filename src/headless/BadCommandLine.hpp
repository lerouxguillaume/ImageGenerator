#pragma once
// A command line that cannot be run as typed: a flag the command does not
// have, a value that is not one, a name that is in no list. Thrown while the
// flags are read, before anything is loaded; the command line's main says it
// once with the help's hint and exits 1.
//
// Its own type, not std::invalid_argument (which it was): the headless rules
// and the standard library throw that one too (std::stoi, a size under 1), and
// such a failure during a run was then called a bad command line.
#include <stdexcept>

namespace headless {

struct BadCommandLine : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace headless
