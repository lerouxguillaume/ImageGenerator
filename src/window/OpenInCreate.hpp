#pragma once
// "Open in Create": an image's generation data put back in the panel, so that
// Generate makes that image again. What can be is gallery::planReuse's and
// create::openedOf's; here each part is handed to its owner, and a notice says
// what could not.
#include "../notice/NoticeList.hpp"

#include <functional>
#include <string>

namespace window {

class DiskWatch;
class Guide;
class ImageTools;
class LoraChoice;
class ModelChoice;
class PromptDraft;
class RegionBoxes;
class RunSettings;
class Session;
class ShownImage;

struct CreateParts {
    Session&     session;
    DiskWatch&   disk;
    PromptDraft& draft;
    ModelChoice& model;
    LoraChoice&  loras;
    RunSettings& run;
    Guide&       guide;
    RegionBoxes& regions;
    ImageTools&  tools;
    ShownImage&  shown;
    std::function<long long()> cardMb;
    std::function<void(notice::Kind, const std::string& title, const std::string& text)> raise;
};

// The image becomes the one Create shows; one that was being redrawn is let
// go, with what was painted on it. False: the file has no generation data, and
// nothing changed.
bool openInCreate(const std::string& file, const CreateParts& create);

}  // namespace window
