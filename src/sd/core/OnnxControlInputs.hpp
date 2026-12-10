#pragma once
// A ControlNet gives one correction per skip connection of the UNet and one for
// its middle block; each is added to a tensor inside the UNet. The exported
// UNets have no input for them. They are added here, in memory, when the UNet
// is loaded, so no model has to be imported again (roadmap.md, "ControlNet").
// No ONNX Runtime here: covered by the headless domain tests.
#include <optional>
#include <string>
#include <vector>

namespace sd {

// The names of the added inputs. They are also the output names of an exported
// ControlNet (scripts/export_controlnet.py).
inline std::string controlDownInputName(int i) { return "down_block_residual_" + std::to_string(i); }
inline constexpr const char* kControlMidInputName = "mid_block_residual";

// The bytes of a UNet graph file with one input per skip connection
// (down_block_residual_0 .. N-1, in the order of diffusers) and one for the
// middle block (mid_block_residual), each added to the tensor the up blocks
// read. Each input has a default of zero (an initializer of the same name, of
// shape [1,1,1,1]): a run that does not feed them gets the same UNet, so one
// session serves runs with and without a ControlNet.
//
// The places are found from the structure, not from tensor names (they vary):
// the skip connections are the second input of the nodes
// `/unet/up_blocks.<b>/Concat[_<k>]`, the middle block's output is the first
// input of the first of them. The shapes recorded at export time (value_info)
// are left out so that ONNX Runtime infers them again. The weights are not in
// these bytes (external data) and are not touched.
//
// nullopt when there is nothing to change or the file is not understood: the
// inputs are already there, no such Concat nodes (an export that did not keep
// the block names), a malformed file. The caller then loads the graph as it
// is, and that model runs without ControlNet.
std::optional<std::vector<char>> addControlInputs(const std::vector<char>& onnxBytes);

} // namespace sd
