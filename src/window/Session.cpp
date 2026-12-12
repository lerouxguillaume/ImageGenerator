#include "Session.hpp"

#include "../import/ImportedModelRegistry.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/ort/SdLoader.hpp"

#include <exception>
#include <string>

namespace window {

Session::Session(sd::Pipeline& pipelineOfProcess) : pipeline(pipelineOfProcess), settings("config.json") {
    const AppConfig& config = settings.get();
    model_store::repairAtStart(model_store::modelsDir(), platform::appPath(config.controlnetDir));
    const ImportedModelRegistry registry(model_store::registryPath());
    models.refill(registry, config.lastModelId);
    const models::Entry* selected = models.current();
    Logger::info("Window: " + std::to_string(models.list().size()) + " models in the list, selected: "
                 + (selected ? selected->displayName + " (" + selected->id + ")" : std::string("none")));
}

const ClipTokenizer* Session::tokenizer() {
    if (!tokenizer_ && !tokenizerFailed_) {
        try {
            tokenizer_ = &sd::clipTokenizer();
        } catch (const std::exception& e) {
            tokenizerFailed_ = true;
            Logger::error(std::string("The tokenizer's files cannot be read: ") + e.what());
        }
    }
    return tokenizer_;
}

}  // namespace window
