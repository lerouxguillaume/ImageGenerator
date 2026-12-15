#pragma once
// The LoRA list of the window and what is ticked in it: the files of the LoRA
// folder, the tick and the strength of each, and which of them the selected
// model can take. The only way to change a tick or a strength.
//
//  - A tick and a strength follow their file: refill() with the folder read
//    again keeps them for a file that is still there; a new file starts
//    unticked at 1.
//  - The list shows the LoRAs of the selected model's family and those whose
//    family the file does not tell (setFamily). A tick on a LoRA the list does
//    not show is kept, for when a model of its family is selected again; it
//    does not count meanwhile: tickedCount() and forRun() take the shown ones.
//  - A strength is kept as it was typed and as a number: what is not a number
//    yet ("", ".") counts as 0. A strength the list sets itself (an image
//    reused, "Try it") is written the one way strengthText gives.
//
// revision() moves whenever the list or one of its values changed otherwise
// than by setStrengthText: a view that keeps a text field per row writes its
// fields again then, and not under the user's typing.
#include "LoraCatalog.hpp"
#include "../family/ModelFamily.hpp"
#include "../sd/core/LoraEntry.hpp"
#include "../slider/SliderValue.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lora_catalog {

// The slider of a strength: 0 to 2 by steps of 0.05; a typed one down to -2 (a
// LoRA made to go both ways).
inline constexpr slider::Range kStrengths{0.0, 2.0, 0.05, false, 2.0};

constexpr Family familyOf(ModelType type) { return type == ModelType::SDXL ? Family::Sdxl : Family::Sd15; }

// "FILE=0.8", as the window's command takes a strength; nothing when it is not
// that. The last "=" counts: a file's name may have one. The strength is taken
// into kStrengths.
struct Asked {
    std::string file;
    double      strength = 1.0;
};
std::optional<Asked> strengthAsked(std::string_view text);

class Picks {
public:
    // One LoRA to tick, by its row.
    struct Pick {
        std::size_t index    = 0;
        float       strength = 1.0f;
    };

    void refill(const Catalog& catalog);
    // The selected model's family; Unknown (no model): every file is shown.
    void setFamily(Family family) { family_ = family; }

    std::size_t size() const { return rows_.size(); }
    bool        empty() const { return rows_.empty(); }
    // Every file, shown or not, in the list's order (its rows' indices).
    std::vector<std::string> files() const;

    // A row past the end: not shown, not ticked, strength 1, no words.
    bool               shown(std::size_t i) const;
    bool               ticked(std::size_t i) const { return i < rows_.size() && rows_[i].ticked; }
    float              strength(std::size_t i) const { return i < rows_.size() ? rows_[i].strength : 1.0f; }
    const std::string& strengthText(std::size_t i) const;
    const std::string& path(std::size_t i) const;
    std::string        name(std::size_t i) const;   // the file name without its extension
    std::string        file(std::size_t i) const;   // the file name: what a LoRA is named by
    Family             family(std::size_t i) const;
    const Words&       words(std::size_t i) const;
    // The ticks that count: on a shown row.
    int tickedCount() const;

    void toggle(std::size_t i);
    void setStrengthText(std::size_t i, const std::string& text);

    // An image reused: its LoRAs replace the ticks of the shown rows, each with
    // its strength; the ticks of the other family stay. A row past the end is
    // left out.
    void replaceShown(const std::vector<Pick>& picks);
    // "Try it": the LoRA of that file name (whatever its folder) ticked at 1,
    // the other ticks kept. False when it is not in the list.
    bool tickByName(const std::string& file);

    // What a run takes: the ticked and shown LoRAs, in the list's order.
    std::vector<LoraEntry> forRun() const;

    unsigned revision() const { return revision_; }

    // A strength as the list writes it ("1", "0.8", "1.25").
    static std::string textOf(float strength);
    // The number a typed strength counts as; 0 when it is not one yet.
    static float       strengthOf(const std::string& text);

private:
    struct Row {
        Entry       entry;
        bool        ticked   = false;
        float       strength = 1.0f;
        std::string text     = "1";
    };
    std::vector<Row> rows_;
    Family           family_   = Family::Unknown;
    unsigned         revision_ = 0;
};

} // namespace lora_catalog
