#pragma once
// The exported UNets declare their text input as 77 tokens long, but nothing in
// the graph depends on that length (checked 2026-12-04 on SD 1.5 and SDXL
// exports). Freeing the declared length, in memory, is what lets a prompt of
// several 77-token chunks reach the UNet (docs/10_pipeline/pipeline_orchestration.md).
// No ONNX Runtime here: covered by the headless domain tests.
#include <optional>
#include <string>
#include <vector>

namespace sd {

// The bytes of an ONNX graph file with the second dimension of the input
// `inputName` made free, and the shapes recorded at export time (value_info)
// left out so that ONNX Runtime infers them again. The weights are not in
// these bytes (external data) and are not touched.
// nullopt when there is nothing to change or the file is not understood: no
// such input, a length that is already free, a malformed file. The caller then
// loads the file as it is.
std::optional<std::vector<char>> freeTextLength(const std::vector<char>& onnxBytes,
                                                const std::string& inputName = "encoder_hidden_states");

} // namespace sd
