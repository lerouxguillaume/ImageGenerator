#pragma once
// The tools beside the image of Create, one of them in hand: what the mouse
// does on the image, and what the row above it offers. Headless: the window
// only shows it (window::ImageTools). A tool joins the table when it is built.
#include <string_view>

namespace create {

// Select: the image is looked at, and the mouse changes nothing on it.
enum class Tool { Select };

struct ToolSpec {
    Tool             tool;
    std::string_view id;   // its command is create.<id>
};
inline constexpr ToolSpec kTools[] = {
    {Tool::Select, "select"},
};

constexpr std::string_view idOf(Tool tool) {
    for (const ToolSpec& spec : kTools)
        if (spec.tool == tool) return spec.id;
    return {};
}

class Toolbox {
public:
    Tool tool() const { return tool_; }
    void take(Tool tool) { tool_ = tool; }

private:
    Tool tool_ = Tool::Select;
};

}  // namespace create
