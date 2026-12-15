#pragma once
#include "Prompt.hpp"
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

// A prompt written in blocks: one text per part of the picture instead of one
// long line. The blocks are a cut of the prompt's flat token list
// (Prompt::blocks), so a prompt in blocks compiles to the same string as the
// classic prompt made of the block texts joined in order.
namespace prompt_blocks {

inline constexpr std::size_t kCount = 6;
// Order of the fields and of the compiled string. CLIP reads 75 tokens: what
// comes last is cut first.
inline constexpr std::array<const char*, kCount> kNames =
    {"character", "outfit", "pose", "scene", "lighting", "style"};
inline constexpr std::array<const char*, kCount> kLabels =
    {"Character", "Outfit", "Pose", "Scene", "Lighting", "Style"};

using Texts = std::array<std::string, kCount>;

// The prompt of six block texts (each a comma-separated list, weights as in a
// classic prompt) and the negative text. All six blocks are recorded, the
// empty ones with a count of 0.
Prompt fromTexts(const Texts& texts, const std::string& negative);

// Whether `p` carries a usable cut: known names in the order of kNames, none
// twice, counts that add up to the token list. An empty cut is not one.
bool valid(const Prompt& p);

// The six texts of a prompt with a valid cut (empty texts otherwise).
Texts toTexts(const Prompt& p);

// The block texts as one classic prompt text: the non-empty ones, joined.
std::string join(const Texts& texts);

} // namespace prompt_blocks

namespace prompt_blocks {

// The texts of the PROMPT card's fields: the classic field, the six blocks and
// the negative (the same in both forms). The card's fields hold them; Form
// takes them and says what to write back.
struct Fields {
    std::string classic;
    Texts       blocks;
    std::string negative;
    bool operator==(const Fields&) const = default;
};

// Which form the PROMPT card is in, Classic or Blocks, and what a change of
// form or a prompt loaded does to its fields. Headless, so the window (SFML
// now, Qt after the port) keeps only the fields and the focus.
class Form {
public:
    bool blocks() const { return blocks_; }
    // The form kept in the settings, at start (the fields are empty then).
    void restore(bool blocks) { blocks_ = blocks; joinedAtSwitch_.clear(); }

    // The prompt of the fields in the current form; in Blocks it carries the
    // cut into blocks.
    Prompt      prompt(const Fields& f) const;
    // The positive prompt as one text, in either form.
    std::string positiveText(const Fields& f) const;

    // Classic → Blocks: the blocks come back as they were when the classic text
    // has not changed since Blocks was left; otherwise the whole text goes to
    // the first block (Character). Blocks → Classic: the blocks joined.
    Fields switchTo(bool blocks, Fields current);
    // A prompt loaded (a preset, Reuse): Blocks when it carries a cut, the
    // classic field then holding the same prompt (a switch to Classic and back
    // keeps the blocks); otherwise Classic, with its text compiled.
    Fields load(const Prompt& p);
    // Two texts loaded as a classic prompt: the form becomes Classic, the
    // blocks empty.
    Fields loadClassic(const std::string& positive, const std::string& negative);
    // A positive text put in without changing the form (the model's default
    // prompt): in Blocks it goes to the first block, the others emptied.
    Fields withPositive(Fields current, const std::string& positive) const;

    // A word of a LoRA in the prompt (any field of the current form): as a
    // word of its own, "man" is not in "woman"; capitals do not count.
    bool   holds(const Fields& f, std::string_view word) const;
    // The word put at the end of the text (in Blocks, of the first block);
    // the fields as they are when the prompt holds it, or when it is blank.
    Fields withWord(Fields current, std::string_view word) const;

private:
    bool        blocks_ = false;
    // The classic text the blocks were joined into when Blocks was last left
    // (or a prompt in blocks was loaded).
    std::string joinedAtSwitch_;
};

} // namespace prompt_blocks
