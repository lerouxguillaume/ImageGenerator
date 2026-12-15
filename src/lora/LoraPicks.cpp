#include "LoraPicks.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <utility>

namespace lora_catalog {

namespace {
const std::string kOne = "1";
const std::string kNone;
const Words       kNoWords;
} // namespace

std::optional<Asked> strengthAsked(std::string_view text) {
    const std::size_t equals = text.rfind('=');
    if (equals == std::string_view::npos || equals == 0) return std::nullopt;
    slider::Value value(kStrengths, 1.0);
    if (!value.type(text.substr(equals + 1))) return std::nullopt;
    return Asked{std::string(text.substr(0, equals)), value.value()};
}

std::string Picks::textOf(float strength) {
    char text[32];
    std::snprintf(text, sizeof text, "%.4g", static_cast<double>(strength));
    return text;
}

float Picks::strengthOf(const std::string& text) {
    try {
        return std::stof(text);
    } catch (const std::exception&) {
        // Not a number (a field being typed): strength 0.
        return 0.f;
    }
}

void Picks::refill(const Catalog& catalog) {
    std::vector<std::string> before = files();
    std::vector<std::string> now;
    now.reserve(catalog.loras.size());
    for (const Entry& entry : catalog.loras) now.push_back(entry.path);
    const std::vector<std::size_t> from = carriedFrom(before, now);

    std::vector<Row> rows(catalog.loras.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i].entry = catalog.loras[i];
        if (i < from.size() && from[i] != kNotCarried && from[i] < rows_.size()) {
            rows[i].ticked   = rows_[from[i]].ticked;
            rows[i].strength = rows_[from[i]].strength;
            rows[i].text     = std::move(rows_[from[i]].text);
        }
    }
    rows_ = std::move(rows);
    ++revision_;
}

std::vector<std::string> Picks::files() const {
    std::vector<std::string> out;
    out.reserve(rows_.size());
    for (const Row& row : rows_) out.push_back(row.entry.path);
    return out;
}

bool Picks::shown(std::size_t i) const {
    if (i >= rows_.size()) return false;
    const Family of = rows_[i].entry.family;
    return of == Family::Unknown || family_ == Family::Unknown || of == family_;
}

const std::string& Picks::strengthText(std::size_t i) const { return i < rows_.size() ? rows_[i].text : kOne; }
const std::string& Picks::path(std::size_t i) const { return i < rows_.size() ? rows_[i].entry.path : kNone; }
const Words&       Picks::words(std::size_t i) const { return i < rows_.size() ? rows_[i].entry.words : kNoWords; }

std::string Picks::name(std::size_t i) const {
    return i < rows_.size() ? std::filesystem::path(rows_[i].entry.path).stem().string() : std::string();
}

std::string Picks::file(std::size_t i) const {
    return i < rows_.size() ? std::filesystem::path(rows_[i].entry.path).filename().string() : std::string();
}

Family Picks::family(std::size_t i) const { return i < rows_.size() ? rows_[i].entry.family : Family::Unknown; }

int Picks::tickedCount() const {
    int n = 0;
    for (std::size_t i = 0; i < rows_.size(); ++i)
        if (rows_[i].ticked && shown(i)) ++n;
    return n;
}

void Picks::toggle(std::size_t i) {
    if (i >= rows_.size()) return;
    rows_[i].ticked = !rows_[i].ticked;
    ++revision_;
}

void Picks::setStrengthText(std::size_t i, const std::string& text) {
    if (i >= rows_.size()) return;
    rows_[i].text     = text;
    rows_[i].strength = strengthOf(text);
}

void Picks::replaceShown(const std::vector<Pick>& picks) {
    for (std::size_t i = 0; i < rows_.size(); ++i)
        if (shown(i)) rows_[i].ticked = false;
    for (const Pick& pick : picks) {
        if (pick.index >= rows_.size()) continue;
        Row& row     = rows_[pick.index];
        row.ticked   = true;
        row.strength = pick.strength;
        row.text     = textOf(pick.strength);
    }
    ++revision_;
}

bool Picks::tickByName(const std::string& file) {
    const int found = findByName(files(), file);
    if (found < 0 || static_cast<std::size_t>(found) >= rows_.size()) return false;
    Row& row     = rows_[static_cast<std::size_t>(found)];
    row.ticked   = true;
    row.strength = 1.0f;
    row.text     = kOne;
    ++revision_;
    return true;
}

std::vector<LoraEntry> Picks::forRun() const {
    std::vector<LoraEntry> out;
    for (std::size_t i = 0; i < rows_.size(); ++i)
        if (rows_[i].ticked && shown(i)) out.push_back({rows_[i].entry.path, rows_[i].strength});
    return out;
}

} // namespace lora_catalog
