#include "PromptDraft.hpp"

#include "../prompt/PromptParser.hpp"

namespace window {

void PromptDraft::edit(const QString& positive, const QString& negative) {
    const bool before = prompt_.saysNothing();
    prompt_           = PromptParser::parse(positive.toStdString(), negative.toStdString());
    if (prompt_.saysNothing() != before) emit saysNothingChanged();
}

}  // namespace window
