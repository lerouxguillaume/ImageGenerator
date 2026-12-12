#pragma once
// What the window's objects share and no page sees: the settings, the model
// list with its selection, the tokenizer, the process's pipeline. No Qt here.
// For the window's thread only.
#include "../config/SettingsStore.hpp"
#include "../models/ModelSelection.hpp"

class ClipTokenizer;
namespace sd { class Pipeline; }

namespace window {

class Session {
public:
    // Reads the settings and the model list as a start does (an import that
    // was cut is repaired first, as before a command that reads the models).
    explicit Session(sd::Pipeline& pipeline);

    sd::Pipeline&     pipeline;
    settings::Store   settings;
    models::Selection models;

    // The process's CLIP tokenizer; null when its files cannot be read
    // (logged once, not tried again).
    const ClipTokenizer* tokenizer();

private:
    const ClipTokenizer* tokenizer_       = nullptr;
    bool                 tokenizerFailed_ = false;
};

}  // namespace window
