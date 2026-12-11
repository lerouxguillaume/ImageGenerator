#pragma once
// A failure the user is told about, and the two ways it travels.
//
// The policy (docs/build_system.md, "Errors"):
//   - a headless rule returns Result<T> for what a user can cause (a file, a
//     setting, a record) and throws only for a broken invariant;
//   - the code that runs models throws; what it knows how to say in the app's
//     words it throws as an Error, which carries a Failure;
//   - the edge of a job or of a command turns whatever was thrown into a
//     Failure with of(): the banner and the terminal get userText, the log
//     gets logText().
//
// Header only and below everything: no logger, no file.
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace failure {

// Only what a caller acts on differently.
enum class Kind {
    Input,      // something the user gave or owns: a file, a setting, a record
    CardFull,   // the graphics card had no room
    Other,
};

struct Failure {
    Kind        kind = Kind::Other;
    std::string userText;   // for the banner and the terminal: the app's words
    std::string detail;     // for the log: what the machine said; may be empty

    // The log's text: the user's, then the detail when it says more.
    std::string logText() const {
        if (detail.empty() || detail == userText) return userText;
        return userText + " (" + detail + ")";
    }
};

inline Failure input(std::string userText, std::string detail = {}) {
    return {Kind::Input, std::move(userText), std::move(detail)};
}
inline Failure other(std::string userText, std::string detail = {}) {
    return {Kind::Other, std::move(userText), std::move(detail)};
}

// A Failure thrown. what() is the user's text, so that code which knows only
// std::exception still shows the right words.
class Error : public std::runtime_error {
public:
    explicit Error(Failure f) : std::runtime_error(f.userText), failure_(std::move(f)) {}
    const Failure& failure() const noexcept { return failure_; }

private:
    Failure failure_;
};

// What was thrown, as a Failure: an Error gives its own; of anything else only
// the text is known.
inline Failure of(const std::exception& e) {
    if (const auto* error = dynamic_cast<const Error*>(&e)) return error->failure();
    return other(e.what());
}

// For a catch (...): something that is not a std::exception was thrown, and
// the caller's own words are all there is to say.
inline Failure unknown(std::string userText) {
    return other(std::move(userText), "unknown error");
}

// A value, or why there is none.
template <class T>
class [[nodiscard]] Result {
public:
    Result(T value) : held_(std::in_place_index<0>, std::move(value)) {}          // NOLINT(google-explicit-constructor)
    Result(Failure failure) : held_(std::in_place_index<1>, std::move(failure)) {} // NOLINT(google-explicit-constructor)

    bool     ok() const noexcept { return held_.index() == 0; }
    explicit operator bool() const noexcept { return ok(); }

    // Asked of the wrong side, these throw std::bad_variant_access: a broken
    // invariant of the caller, which did not look at ok().
    T&             value() &      { return std::get<0>(held_); }
    const T&       value() const& { return std::get<0>(held_); }
    T&&            value() &&     { return std::get<0>(std::move(held_)); }
    const Failure& failure() const { return std::get<1>(held_); }

    // For the code that throws: the value, or the failure as an Error.
    T orThrow() && {
        if (!ok()) throw Error(std::get<1>(std::move(held_)));
        return std::get<0>(std::move(held_));
    }

private:
    std::variant<T, Failure> held_;
};

// Done, or why not.
template <>
class [[nodiscard]] Result<void> {
public:
    Result() = default;
    Result(Failure failure) : failure_(std::move(failure)) {}   // NOLINT(google-explicit-constructor)

    bool     ok() const noexcept { return !failure_.has_value(); }
    explicit operator bool() const noexcept { return ok(); }

    // As above: std::bad_optional_access when there is no failure.
    const Failure& failure() const {
        if (!failure_) throw std::bad_optional_access();
        return *failure_;
    }

    void orThrow() && {
        if (failure_) throw Error(std::move(*failure_));
    }

private:
    std::optional<Failure> failure_;
};

} // namespace failure
