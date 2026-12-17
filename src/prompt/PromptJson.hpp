#pragma once
#include "Prompt.hpp"
#include "PromptBlocks.hpp"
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
    // Written only for a prompt in blocks: a classic prompt keeps the old shape.
    if (!p.blocks.empty()) {
        auto arr = nlohmann::json::array();
        for (const auto& b : p.blocks) arr.push_back({{"name", b.name}, {"count", b.count}});
        j["blocks"] = std::move(arr);
    }
}

// Lenient prompt read: wrong-typed parts (a non-array token list, a malformed
// token) are skipped instead of throwing, so one bad value in an image's data does
// not discard the whole prompt. Returns the number of parts that were dropped.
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
    // The cut into blocks. One that is wrong-typed, or that does not fit the
    // token list, is dropped whole: the prompt is then a classic one.
    if (const auto it = j.find("blocks"); it != j.end()) {
        bool ok = it->is_array();
        if (ok) for (const auto& e : *it) {
            const auto n = e.is_object() ? e.find("name")  : e.end();
            const auto c = e.is_object() ? e.find("count") : e.end();
            if (!e.is_object() || n == e.end() || !n->is_string()
                || c == e.end() || !c->is_number_integer()) { ok = false; break; }
            p.blocks.push_back({n->get<std::string>(), c->get<int>()});
        }
        if (!ok || !prompt_blocks::valid(p)) { p.blocks.clear(); ++skipped; }
    }
    return skipped;
}

inline void from_json(const nlohmann::json& j, Prompt& p) {
    p = Prompt{};
    promptFromJsonLenient(j, p);
}
