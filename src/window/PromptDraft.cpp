#include "PromptDraft.hpp"

#include "../prompt/PromptParser.hpp"

namespace window {

void PromptDraft::edit(const QString& positive, const QString& negative) {
    prompt_ = PromptParser::parse(positive.toStdString(), negative.toStdString());
}

}  // namespace window
