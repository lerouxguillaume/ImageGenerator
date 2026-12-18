#include "TrainChecks.hpp"
#include "../family/ModelFamily.hpp"

#include <algorithm>
#include <cmath>

namespace train {

namespace {

std::string_view trimmed(std::string_view s) {
    const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && blank(s.front())) s.remove_prefix(1);
    while (!s.empty() && blank(s.back())) s.remove_suffix(1);
    return s;
}

// "1 image has", "4 images have".
std::string images(std::size_t n, std::string_view one, std::string_view many) {
    return std::to_string(n) + (n == 1 ? " image " : " images ") + std::string(n == 1 ? one : many);
}

// The first names of a list, for a message: "a.png, b.png, c.png and 4 more".
std::string named(const std::vector<std::string>& names) {
    constexpr std::size_t kShown = 3;
    std::string text;
    for (std::size_t i = 0; i < names.size() && i < kShown; ++i) text += (i ? ", " : "") + names[i];
    if (names.size() > kShown) text += " and " + std::to_string(names.size() - kShown) + " more";
    return text;
}

std::string gb(std::int64_t mb) {
    const std::int64_t tenths = (mb * 10 + 512) / 1024;
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GB";
}

} // namespace

PresetNumbers numbersOf(Preset) {
    // One set for both: an outfit or an object goes through the same chain as
    // a character, with other captions.
    return {};
}

std::string captionWithTrigger(std::string_view caption, std::string_view trigger) {
    trigger = trimmed(trigger);
    if (trigger.empty()) return std::string(caption);
    std::string_view rest = caption;
    while (true) {
        const std::size_t comma = rest.find(',');
        if (trimmed(rest.substr(0, comma)) == trigger) return std::string(caption);
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
    }
    return std::string(trigger) + (caption.empty() ? std::string() : ", " + std::string(caption));
}

ImageSize trainedSize(ImageSize image) {
    if (!image.known()) return {};
    constexpr double kMaxArea = 1024.0 * 1024.0;
    constexpr int    kStep    = 64;
    const double scale = std::min(1.0, std::sqrt(kMaxArea / (static_cast<double>(image.width) * image.height)));
    // Python's round(): to the even one of two neighbours, as nearbyint here.
    const int w = std::max(1, static_cast<int>(std::nearbyint(image.width * scale)));
    const int h = std::max(1, static_cast<int>(std::nearbyint(image.height * scale)));
    return {w / kStep * kStep, h / kStep * kStep};
}

int stepsOf(const Settings& settings) {
    return settings.steps > 0 ? settings.steps : numbersOf(settings.preset).steps;
}

int filesOf(int steps) { return std::clamp(steps, 0, kFilesOfARun); }

std::string aboutDuration(double seconds) {
    if (seconds < 60.0) return "about " + std::to_string(std::max(1, static_cast<int>(std::lround(seconds)))) + " s";
    const long minutes = std::lround(seconds / 60.0);
    if (minutes < 60) return "about " + std::to_string(minutes) + " min";
    const long h = minutes / 60, m = minutes % 60;
    return "about " + std::to_string(h) + " h" + (m ? " " + std::to_string(m) + " min" : "");
}

bool CheckReport::has(Finding finding) const {
    const auto is = [&](const Message& m) { return m.finding == finding; };
    return std::any_of(blockers.begin(), blockers.end(), is) || std::any_of(warnings.begin(), warnings.end(), is);
}

namespace {
std::string runFilesWords(const CheckInput& in) {
    return std::string("the files of its training") + (in.sheetExists ? " and their sheet" : "");
}
} // namespace

std::string whatReplacingTakes(const CheckInput& in) {
    if (in.loraExists)
        return std::string("replaces the LoRA")
             + (in.runFilesExist ? " and removes " + runFilesWords(in) : in.sheetExists ? " and removes the sheet made of its files" : "");
    return in.runFilesExist ? "removes " + runFilesWords(in) : std::string();
}

CheckReport checkTraining(const CheckInput& in) {
    CheckReport report;
    const auto block = [&](Finding f, std::string text) { report.blockers.push_back({f, std::move(text)}); };
    const auto warn  = [&](Finding f, std::string text) { report.warnings.push_back({f, std::move(text)}); };
    const PresetNumbers numbers = numbersOf(in.settings.preset);

    // ── The images that go in ─────────────────────────────────────────────────
    std::vector<std::string> noCaption, tooSmall, notReadable, small, twice, tooLong;
    std::vector<const DatasetImage*> used;
    std::vector<const ImageFacts*>   usedFacts;
    for (std::size_t i = 0; i < in.dataset.images.size(); ++i) {
        const DatasetImage& image = in.dataset.images[i];
        if (image.leftOut) continue;                       // the user's own choice: nothing to say
        if (!image.hasCaption()) { noCaption.push_back(image.name); continue; }
        const ImageFacts facts = i < in.facts.size() ? in.facts[i] : ImageFacts{};
        if (!facts.size.known()) { notReadable.push_back(image.name); continue; }
        const ImageSize trained = trainedSize(facts.size);
        if (std::min(trained.width, trained.height) < kMinTrainedSide) { tooSmall.push_back(image.name); continue; }

        if (std::min(facts.size.width, facts.size.height) < kSmallSide) small.push_back(image.name);
        const bool seen = std::any_of(usedFacts.begin(), usedFacts.end(),
                                      [&](const ImageFacts* other) { return other->sameFileAs(facts); });
        if (seen) twice.push_back(image.name);
        if (in.countTokens
            && in.countTokens(captionWithTrigger(image.caption, in.settings.trigger)) > kCaptionTokens)
            tooLong.push_back(image.name);

        used.push_back(&image);
        usedFacts.push_back(i < in.facts.size() ? &in.facts[i] : nullptr);
        report.images.push_back(image.name);
    }
    // usedFacts holds a pointer per used image; a missing one cannot be, since
    // an image without facts is not readable and was passed over above.

    // ── What cannot be passed ─────────────────────────────────────────────────
    if (!validDatasetName(in.settings.name))
        block(Finding::NameNotValid,
              in.settings.name.empty() ? "The LoRA needs a name."
                                       : "\"" + in.settings.name + "\" cannot be a file name.");
    if (!in.modelType || !modelfamily::of(*in.modelType).trainable)
        block(Finding::NotSdxl, "Only an SDXL model can be trained on for now.");
    if (!in.checkpointFound)
        block(Finding::CheckpointMissing,
              in.checkpointPath.empty()
                  ? "The model's original .safetensors file is not known: the training reads it, not the app's export."
                  : "The model's original file is no longer there: " + in.checkpointPath);
    else if (in.checkpointKind != CheckpointKind::Checkpoint) {
        const char* is = "not a model the app knows";
        switch (in.checkpointKind) {
            case CheckpointKind::NotSafetensors: is = "not a .safetensors file"; break;
            case CheckpointKind::Lora:           is = "a LoRA, not a model"; break;
            case CheckpointKind::Vae:            is = "a VAE, not a model"; break;
            case CheckpointKind::ControlNet:     is = "a ControlNet, not a model"; break;
            case CheckpointKind::Checkpoint:
            case CheckpointKind::NotKnown:       break;
        }
        block(Finding::CheckpointNotAModel,
              std::string("The model's original file is ") + is + ": " + in.checkpointPath);
    } else if (in.checkpointFamily && in.modelType && *in.checkpointFamily != *in.modelType)
        block(Finding::CheckpointOtherFamily,
              std::string("The model's original file is of another family (")
                  + modelfamily::of(*in.checkpointFamily).name + ", the model is "
                  + modelfamily::of(*in.modelType).name + "): " + in.checkpointPath);
    if (!in.cudaPackages)
        block(Finding::LightPackages,
              "The training needs the Python packages for the graphics card, which are not installed (Settings, "
              "\"Python packages\").");
    if (in.datasetIsOutputFolder)
        block(Finding::DatasetIsOutputFolder,
              "The dataset is the output folder: every image made would be trained on. Choose a folder made for it.");
    if (report.images.empty())
        block(Finding::NoUsableImage, in.dataset.images.empty()
                                          ? "The dataset has no image."
                                          : "No image of the dataset can be used: each needs a caption.");

    // ── What is only said ─────────────────────────────────────────────────────
    if (!noCaption.empty())
        warn(Finding::NoCaption, images(noCaption.size(), "has", "have") + " no caption and "
                                     + (noCaption.size() == 1 ? "is" : "are") + " not used: " + named(noCaption));
    if (!notReadable.empty())
        warn(Finding::NotReadable, images(notReadable.size(), "is", "are") + " not a readable PNG, JPEG or WebP and "
                                       + (notReadable.size() == 1 ? "is" : "are") + " not used: " + named(notReadable));
    if (!tooSmall.empty())
        warn(Finding::TooSmallToTrain, images(tooSmall.size(), "is", "are") + " under "
                                           + std::to_string(kMinTrainedSide) + " pixels on a side and "
                                           + (tooSmall.size() == 1 ? "is" : "are") + " not used: " + named(tooSmall));

    const int count = static_cast<int>(report.images.size());
    const std::string range = std::to_string(numbers.minImages) + " to " + std::to_string(numbers.maxImages);
    if (count > 0 && count < numbers.minImages)
        warn(Finding::TooFewImages, images(report.images.size(), "is", "are") + " few (" + range
                                        + " is usual): the result may not be good.");
    if (count > numbers.maxImages)
        warn(Finding::TooManyImages, images(report.images.size(), "is", "are") + " many (" + range
                                         + " is usual): the result may not be good, and the training is long.");

    if (!tooLong.empty())
        warn(Finding::CaptionTooLong, images(tooLong.size(), "has", "have") + " a caption of more than "
                                          + std::to_string(kCaptionTokens)
                                          + " tokens: the end is not read. " + named(tooLong));
    if (used.size() > 1
        && std::all_of(used.begin(), used.end(),
                       [&](const DatasetImage* image) { return image->caption == used.front()->caption; }))
        warn(Finding::CaptionsAllTheSame,
             "Every caption is the same: the training cannot tell what changes from an image to the next.");
    if (trimmed(in.settings.trigger).empty())
        warn(Finding::NoTriggerWord, "No trigger word: the LoRA will have no word to call it by.");
    if (!small.empty())
        warn(Finding::SmallImages, images(small.size(), "is", "are") + " under " + std::to_string(kSmallSide)
                                       + " pixels on the shorter side (an image is never enlarged): " + named(small));
    if (!twice.empty())
        warn(Finding::SameFileTwice, images(twice.size(), "is", "are") + " the same file as another one: " + named(twice));

    if (in.card.detected) {
        const std::int64_t needed = kCardNeededMb + gpu::kDefaultMarginMb;
        if (in.card.totalMb < needed)
            warn(Finding::CardSmall, "The card has " + gb(in.card.totalMb) + "; the training took "
                                         + gb(kCardNeededMb) + " on the one it was measured on.");
        else if (in.card.freeMb() < needed)
            warn(Finding::CardBusy, "Only " + gb(in.card.freeMb()) + " of the card is free; the training took "
                                        + gb(kCardNeededMb) + ". Close what else uses the card.");
    }
    if (in.systemFreeMb >= 0 && in.systemFreeMb < kSystemNeededMb)
        warn(Finding::SystemMemoryShort, "Only " + gb(in.systemFreeMb) + " of system memory is free; loading the model took about "
                                             + gb(7600) + ".");
    const int steps = stepsOf(in.settings);
    const int files = filesOf(steps);
    const std::int64_t diskNeeded = kEpochFileMb * files + kDiskMarginMb;
    if (in.diskFreeMb >= 0 && in.diskFreeMb < diskNeeded)
        warn(Finding::DiskShort, "Only " + gb(in.diskFreeMb) + " is free on the LoRA folder's disk; the "
                                     + std::to_string(files) + (files == 1 ? " file" : " files") + " of the run take about "
                                     + gb(kEpochFileMb * files) + ".");
    if (in.loraExists || in.runFilesExist) {
        // What goes: the LoRA of the list at the end of a run that ends well,
        // the files of the training before and their sheet at the start.
        const std::string runFiles = runFilesWords(in);
        warn(Finding::LoraExists,
             in.loraExists ? "A LoRA named \"" + in.settings.name + "\" is already there: it will be replaced"
                                 + (in.runFilesExist ? ", and " + runFiles + " removed." : in.sheetExists ? ", and the sheet made of its files removed." : ".")
                           : "A training named \"" + in.settings.name + "\" was already started: " + runFiles + " will be removed.");
    }

    // ── Steps and time ────────────────────────────────────────────────────────
    if (count > 0) {
        report.steps     = steps;
        report.files     = files;
        report.seenTimes = static_cast<double>(steps) / count;
        report.seconds  = report.steps * kSecondsPerStep + kSecondsAround;
        report.timeText = aboutDuration(report.seconds);
    }
    return report;
}

} // namespace train
