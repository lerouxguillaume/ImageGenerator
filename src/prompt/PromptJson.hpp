#pragma once
#include "Prompt.hpp"
#include <nlohmann/json.hpp>

// ADL hooks for nlohmann_json — must be in the same namespace as Token/Prompt (global).

inline void to_json(nlohmann::json& j, const Token& t) {
    j = {{"value", t.value}, {"weight", t.weight}};
}

// Lenient token read: a JSON object with a string "value" and an optional
// numeric "weight", or a bare string (legacy format). Returns false — leaving
// `t` untouched — for anything else.
inline bool tokenFromJson(const nlohmann::json& j, Token& t) {
    if (j.is_string()) { t = Token{j.get<std::string>(), 1.0f}; return true; }
    if (!j.is_object()) return false;
    const auto v = j.find("value");
    if (v != j.end() && !v->is_string()) return false;
    const auto w = j.find("weight");
    if (w != j.end() && !w->is_number()) return false;
    t.value  = v != j.end() ? v->get<std::string>() : std::string{};
    t.weight = w != j.end() ? w->get<float>() : 1.0f;
    return true;
}

inline void from_json(const nlohmann::json& j, Token& t) {
    t = Token{};
    tokenFromJson(j, t);
}

inline void to_json(nlohmann::json& j, const Prompt& p) {
    j = nlohmann::json::object();
    if (p.subject) j["subject"] = *p.subject;
    j["positive"] = p.positive;
    j["negative"] = p.negative;
}

// Lenient prompt read: wrong-typed parts (a non-array token list, a malformed
// token) are skipped instead of throwing, so one bad value in presets.json does
// not discard every preset. Returns the number of parts that were dropped.
inline int promptFromJsonLenient(const nlohmann::json& j, Prompt& p) {
    if (!j.is_object()) return 1;
    int skipped = 0;
    if (const auto s = j.find("subject"); s != j.end()) {
        Token t;
        if (tokenFromJson(*s, t)) p.subject = t;
        else ++skipped;
    }
    const auto readList = [&](const char* key, std::vector<Token>& out) {
        const auto it = j.find(key);
        if (it == j.end()) return;
        if (!it->is_array()) { ++skipped; return; }
        for (const auto& e : *it) {
            Token t;
            if (tokenFromJson(e, t)) out.push_back(std::move(t));
            else ++skipped;
        }
    };
    readList("positive", p.positive);
    readList("negative", p.negative);
    return skipped;
}

inline void from_json(const nlohmann::json& j, Prompt& p) {
    p = Prompt{};
    promptFromJsonLenient(j, p);
}
