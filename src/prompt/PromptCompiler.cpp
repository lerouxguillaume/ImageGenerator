#include "PromptCompiler.hpp"
#include <cstdio>
#include <string>

namespace {

void append(std::string& out, const std::string& part) {
    if (part.empty()) return;
    if (!out.empty()) out += ", ";
    out += part;
}

std::string formatToken(const Token& t) {
    if (std::abs(t.weight - 1.0f) < 0.001f)
        return t.value;
    // Format only the number in a fixed buffer; the token text is unbounded
    // (a fixed "(%s:%.2f)" buffer used to truncate long tokens and drop the ")").
    char num[32];
    std::snprintf(num, sizeof(num), "%.2f", t.weight);
    return "(" + t.value + ":" + num + ")";
}

} // namespace

namespace PromptCompiler {

std::string compile(const Prompt& p, ModelType /*model*/) {
    std::string out;

    if (p.subject)
        append(out, formatToken(*p.subject));

    for (const auto& t : p.positive)
        append(out, formatToken(t));

    return out;
}

std::string compileNegative(const Prompt& p) {
    std::string out;
    for (const auto& t : p.negative)
        append(out, formatToken(t));
    return out;
}

} // namespace PromptCompiler
