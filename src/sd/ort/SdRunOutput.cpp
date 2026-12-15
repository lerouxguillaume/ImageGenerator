#include "SdRunOutput.hpp"
#include "../../family/ModelFamily.hpp"
#include "../../gallery/ImageFile.hpp"
#include "../../gallery/RecordNote.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include "../../managers/Logger.hpp"
#include "../../sampling/SdSampler.hpp"
#include "../../sampling/SdScheduler.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

namespace sd {

// A NumPy .npy file (version 1.0): float32, little-endian, of the given shape
// (its values must multiply to the count).
void writeNpy(const std::string& path, const std::vector<float>& values, const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    std::string dims;
    for (const std::size_t d : shape) { count *= d; dims += std::to_string(d) + ", "; }
    if (values.empty() || count != values.size()) {
        Logger::error("Not saved: " + path + ": " + std::to_string(values.size()) + " values for (" + dims + ")");
        return;
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + header.size() + 1) % 64 != 0) header.push_back(' ');
    header.push_back('\n');
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const unsigned char length[2] = {static_cast<unsigned char>(header.size() & 0xff),
                                     static_cast<unsigned char>(header.size() >> 8)};
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(length), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (out) Logger::info("Saved: " + path + " (" + dims + ")");
    else     Logger::error("Not saved: cannot write " + path);
}

gallery::GenerationRecord::Hires recordOfHires(const GenerationParams& params, const HiresPlan& hires,
                                               bool vaeEncoderAvailable) {
    gallery::GenerationRecord::Hires out;
    out.enabled  = true;
    out.mode     = hiresModeName(params.hires.mode, vaeEncoderAvailable);
    out.scale    = hires.scale;
    out.strength = params.hires.strength;
    out.steps    = params.hires.steps;
    out.width    = hires.latentW * 8;
    out.height   = hires.latentH * 8;
    if (out.mode == "upscaler") {
        out.upscaler     = params.hires.upscaler.id;
        out.upscalerName = params.hires.upscaler.name;
    }
    return out;
}

// With the values this run uses. No source from the caller: no data (see
// GenerationParams::source).
std::optional<gallery::GenerationRecord> buildRecord(const GenerationParams& params,
                                                     const ModelConfig&      cfg,
                                                     const std::string&      prompt,
                                                     const std::string&      neg_prompt,
                                                     int64_t                 imgSeed,
                                                     int                     num_steps,
                                                     const HiresPlan&        hires,
                                                     bool                    vaeEncoderAvailable,
                                                     bool                    img2imgOn,
                                                     bool                    inpaintOn,
                                                     const controlnet::ImageSpec& controlSpec,
                                                     const outpaint::Sides&  added,
                                                     const std::vector<region::Region>& regions,
                                                     float                   regionBase) {
    if (!params.source) return std::nullopt;
    std::optional<gallery::GenerationRecord> record;
    {
        record.emplace();
        record->prompt           = params.source->prompt;
        record->modelId          = params.source->modelId;
        record->modelName        = params.source->modelName;
        record->modelType        = modelfamily::of(cfg.type).id;
        record->compiledPrompt   = prompt;
        record->compiledNegative = neg_prompt;
        record->seed             = imgSeed;
        record->steps            = num_steps;
        record->sampler          = samplerId(params.sampler);
        record->schedule         = scheduleId(params.schedule);
        record->cfg              = params.guidanceScale;
        record->negativeCfg      = params.negativeGuidanceScale;
        record->cfgRescale       = params.cfgRescale;
        record->width            = cfg.image_w;
        record->height           = cfg.image_h;
        record->regions          = regions;
        record->regionBase       = regionBase;
        for (const auto& lora : params.loras)
            record->loras.push_back(
                {std::filesystem::path(lora.path).filename().string(), lora.scale});
        if (hires.on) record->hires = recordOfHires(params, hires, vaeEncoderAvailable);
        if (img2imgOn)
            record->img2img = {true,
                               std::filesystem::path(params.initImagePath).filename().string(),
                               std::max(0.0f, std::min(params.strength, 1.0f)),
                               inpaintOn,
                               inpaintOn ? std::string(inpaint::maskFillId(params.maskFill)) : std::string(),
                               inpaintOn && params.maskFeather >= 0
                                   ? std::min(params.maskFeather, inpaint::kMaxFeather) : -1,
                               inpaintOn && params.maskFill == MaskFill::Colour
                                   ? inpaint::hexOfColour(params.maskFillColour) : std::string(),
                               // A mask painted in the window has no file.
                               inpaintOn ? std::filesystem::path(params.maskPath).filename().string()
                                         : std::string(),
                               added};
    }
    if (params.control.enabled()) {
        const std::filesystem::path dir(params.control.modelDir);
        // A folder given with a separator at its end has no last part.
        const std::string id = dir.has_filename() ? dir.filename().string()
                                                  : dir.parent_path().filename().string();
        record->control = {true, id,
                           params.control.modelName.empty() ? id : params.control.modelName,
                           std::filesystem::path(params.control.imagePath).filename().string(),
                           controlSpec,
                           std::clamp(params.control.strength, 0.0f, 2.0f)};
    }
    return record;
}

void saveImage(const cv::Mat& img, const std::string& outPath,
               const gallery::GenerationRecord* record, failure::Notes* notes) {
    // A failed save must surface as a generation error — never report success
    // for an image that is not on disk (disk full, unwritable output dir, ...).
    std::vector<uchar> encBuf;
    if (!cv::imencode(".png", img, encBuf))
        throw std::runtime_error("Could not encode the image as PNG: " + outPath);
    // Generation data, as text chunks in the encoded file. An image without
    // them is still a good image: a failure here is logged and noted for the
    // user, never thrown.
    if (record) {
        try {
            if (!gallery::embedRecord(encBuf, *record))
                gallery::recordNotWritten(outPath, gallery::kUnexpectedPngLayout, notes);
        } catch (const std::exception& e) {
            gallery::recordNotWritten(outPath, e.what(), notes);
        }
    }
    gallery::writeImageFile(outPath, encBuf.data(), encBuf.size()).orThrow();
    Logger::info("Image saved: " + outPath);
}

} // namespace sd
