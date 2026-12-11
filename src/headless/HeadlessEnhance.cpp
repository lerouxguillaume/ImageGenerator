#include "HeadlessEnhance.hpp"

#include "BadCommandLine.hpp"
#include "BusyCard.hpp"
#include "CommandFailure.hpp"
#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "GenerateFlags.hpp"
#include "HeadlessArgs.hpp"
#include "Interrupt.hpp"
#include "../llm/EnhanceRequest.hpp"
#include "../llm/EnhancementApply.hpp"
#include "../llm/PromptEnhancerFactory.hpp"
#include "../managers/Logger.hpp"
#include "../platform/AtomicFile.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/core/SdModelConfig.hpp"   // readModelConfig(): the model's family

#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

using namespace headless;

int runEnhance(int argc, char** argv) {
    for (const char* flag : {"--model", "--prompt", "--negative", "--instruction", "--llm-dir", "--json"})
        requireAtMostOnce(argc, argv, flag, "an enhance takes one");
    const std::string modelId     = argValue(argc, argv, "--model", "");
    const std::string prompt      = argValue(argc, argv, "--prompt", "");
    const std::string negative    = argValue(argc, argv, "--negative", "");
    const std::string instruction = argValue(argc, argv, "--instruction", "");
    if (modelId.empty() || prompt.empty()) throw BadCommandLine("enhance needs --model and --prompt");

    // Nothing else matters on a build without the library (the Linux ones).
    if (!OrtLlmEnhancer::builtIn()) {
        Logger::error("enhance failed: this build has no language model");
        std::cerr << "enhance failed: this build has no language model\n";
        return 1;
    }

    const Settings settings = readSettings(argc, argv);
    std::cout << settingsLine(settings) << "\n";
    const ModelChoice model = modelOfId(modelId, "--model");

    // The folder: the flag, else the one of the settings when Enhance is on there.
    const PromptEnhancerConfig& configured = settings.config.promptEnhancer;
    std::filesystem::path llmDir;
    if (const char* named = argValue(argc, argv, "--llm-dir")) {
        llmDir = named;
    } else if (configured.enabled && !configured.modelDir.empty()) {
        llmDir = platform::appPath(configured.modelDir);
    } else {
        throw BadCommandLine("enhance: the settings have no language model (Settings, LLM folder); "
                             "--llm-dir DIR names its folder");
    }

    std::string modelHint;
    if (const auto it = settings.config.modelConfigs.find(model.id); it != settings.config.modelConfigs.end())
        modelHint = it->second.llmHint;

    try {
        const ModelType  family  = sd::readModelConfig(model.dir).orThrow().type;
        const LLMRequest request = llm::requestFor(prompt, instruction, modelHint, family);

        // The language model takes about 3 GB of the card.
        if (busyCardRefused(argc, argv, "enhance")) return kBusyCardExitCode;

        // The name the window's Enhance gives its lines (EnhancerSession).
        const Logger::ThreadTag tag("llm");
        Logger::info("=== enhance ===");
        Logger::info("model=" + model.id + "  llm=" + llmDir.string() + "  instruction=\""
                     + request.instruction + "\"" + (instruction.empty() && !modelHint.empty() ? " (the model's hint)" : ""));
        Logger::info("prompt=" + prompt + (negative.empty() ? "" : "  negative=" + negative));

        const std::unique_ptr<IPromptEnhancer> enhancer = PromptEnhancerFactory::create(true, llmDir.string());
        if (!enhancer->isAvailable()) {
            Logger::error("enhance failed: the language model could not be loaded from " + llmDir.string());
            std::cerr << "enhance failed: the language model could not be loaded from " << shownPath(llmDir)
                      << " (the log says why)\n";
            return 1;
        }
        const LLMResponse answer = enhancer->transform(request, stopToken());
        if (stopAsked()) return kStoppedExitCode;

        const std::optional<llm::PromptTexts> applied = llm::applyEnhancement(prompt, prompt, negative, answer);
        if (!applied.has_value()) {
            const std::string why = answer.error.empty() ? "unknown error" : answer.error;
            Logger::error("enhance failed: " + why);
            std::cerr << "enhance failed: " << why << "\n";
            return 1;
        }
        const llm::PromptTexts& texts = applied.value();
        for (const std::string& dropped : texts.droppedNegatives)
            Logger::info("Enhance: negative left out (sentence or subject): " + dropped);
        Logger::info("positive=" + texts.positive + "  negative=" + texts.negative);

        std::cout << "positive: " << texts.positive << "\n"
                  << "negative: " << texts.negative << "\n";
        for (const std::string& dropped : texts.droppedNegatives)
            std::cout << "negative left out: " << dropped << "\n";

        if (const char* jsonFile = argValue(argc, argv, "--json")) {
            nlohmann::json document;
            document["model"]       = model.id;
            document["instruction"] = request.instruction;
            document["positive"]    = texts.positive;
            document["negative"]    = texts.negative;
            document["leftOut"]     = texts.droppedNegatives;
            if (!platform::writeFileAtomic(jsonFile, document.dump(2) + "\n")) {
                std::cout << "enhance FAILED: " << jsonFile << " could not be written\n";
                return 1;
            }
            std::cout << "Written: " << shownPath(jsonFile) << "\n";
        }
    } catch (const BadCommandLine&) {
        throw;
    } catch (const std::exception& e) {
        reportFailure("enhance", e);
        return 1;
    }
    std::cout << "enhance OK\n";
    return 0;
}
