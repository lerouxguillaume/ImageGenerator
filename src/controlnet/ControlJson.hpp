#pragma once
#include "ControlImageSpec.hpp"

#include <nlohmann/json.hpp>

// The JSON of ControlImageSpec.hpp: the one writer and reader of the card
// (config.json, presets.json) and of the image spec in the generation data of
// a PNG. Headless, covered by domain_tests.
namespace controlnet {

// The card as an object: "id", "image", "method" ("none" / "canny"),
// "edgeDetail", "strength".
nlohmann::json cardToJson(const CardSettings& card);

// Lenient, field by field: a missing field keeps the value `card` has, a
// wrong-typed one too and adds one to `skipped`. A "method" this version does
// not know counts as wrong-typed. Files written before "method" existed hold
// "detectEdges" (true = canny): it is read when "method" is absent.
void cardFromJson(const nlohmann::json& j, CardSettings& card, int& skipped);

// The spec inside the "controlnet" block of a PNG's generation data:
// "preprocess" (absent for AsGiven), and for canny "cannyLow" / "cannyHigh".
void writeRecordFields(nlohmann::json& block, const ImageSpec& spec);

// Lenient: a "preprocess" that is absent, not a string or not known gives
// AsGiven; thresholds that are absent give 0 (not recorded).
ImageSpec readRecordFields(const nlohmann::json& block);

} // namespace controlnet
