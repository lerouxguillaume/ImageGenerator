#include "PromptDraft.hpp"

#include "Session.hpp"
#include "../prompt/PromptCardCounts.hpp"

#include <cstddef>

namespace window {

PromptDraft::PromptDraft(Session& session, QObject* parent) : QObject(parent), session_(session) {
    form_.restore(session_.settings.get().promptBlocks);
}

void PromptDraft::edit(int field, const QString& text) {
    std::string* held = nullptr;
    if (field == OneText) held = &fields_.classic;
    else if (field == Negative) held = &fields_.negative;
    else if (field >= FirstBlock && field < FirstBlock + static_cast<int>(prompt_blocks::kCount))
        held = &fields_.blocks[static_cast<std::size_t>(field - FirstBlock)];
    std::string now = text.toStdString();
    if (!held || *held == now) return;
    *held = std::move(now);
    read();
}

bool PromptDraft::holds(const QString& word, int) const { return form_.holds(fields_, word.toStdString()); }

void PromptDraft::setBlocks(bool blocks) {
    if (blocks == form_.blocks()) return;
    const prompt_blocks::Fields fields = form_.switchTo(blocks, fields_);
    session_.settings.change([blocks](AppConfig& config) { config.promptBlocks = blocks; });
    put(fields);
    emit formChanged();
}

void PromptDraft::loaded(const prompt_blocks::Fields& fields) {
    const bool blocks = form_.blocks();
    if (blocks != session_.settings.get().promptBlocks)
        session_.settings.change([blocks](AppConfig& config) { config.promptBlocks = blocks; });
    // Not out of sight: it counts.
    negativeOpen_ = !fields.negative.empty();
    put(fields);
    emit formChanged();
}

void PromptDraft::setNegativeOpen(bool open) {
    if (open == negativeOpen_) return;
    negativeOpen_ = open;
    emit formChanged();
}

bool PromptDraft::addWord(const QString& word) {
    const prompt_blocks::Fields fields = form_.withWord(fields_, word.toStdString());
    if (fields == fields_) return false;
    put(fields);
    return true;
}

void PromptDraft::readModel() { read(); }

void PromptDraft::put(const prompt_blocks::Fields& fields) {
    const prompt_blocks::Fields before = fields_;
    fields_ = fields;
    const auto write = [this](int field, const std::string& was, const std::string& now) {
        if (was != now) emit written(field, QString::fromStdString(now));
    };
    write(OneText, before.classic, fields.classic);
    for (std::size_t i = 0; i < prompt_blocks::kCount; ++i)
        write(FirstBlock + static_cast<int>(i), before.blocks[i], fields.blocks[i]);
    write(Negative, before.negative, fields.negative);
    read();
}

void PromptDraft::read() {
    const Prompt prompt = form_.prompt(fields_);
    const bool   before = saysNothing_;
    saysNothing_        = prompt.saysNothing();
    count_.clear();
    tooLong_ = false;
    if (const models::Entry* model = session_.models.current(); model && !saysNothing_) {
        const ModelDefaults* defaults = session_.settings.get().modelDefaults(model->id);
        const prompt::CardCounts counts =
            prompt::cardCounts(prompt, defaults ? defaults->qualityBoosters : std::vector<std::string>{},
                               session_.tokenizer(), model->type, std::nullopt);
        if (counts.prompt) {
            count_   = QString::fromStdString(prompt::countText(*counts.prompt));
            tooLong_ = counts.prompt->dropped > 0;
        }
    }
    ++edits_;
    emit edited();
    if (saysNothing_ != before) emit saysNothingChanged();
}

QStringList PromptDraft::labels() const {
    QStringList out;
    for (const char* label : prompt_blocks::kLabels) out.push_back(QString::fromUtf8(label));
    return out;
}

QStringList PromptDraft::names() const {
    QStringList out;
    for (const char* name : prompt_blocks::kNames) out.push_back(QString::fromUtf8(name));
    return out;
}

}  // namespace window
