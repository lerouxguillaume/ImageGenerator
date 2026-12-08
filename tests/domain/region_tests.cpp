#include "TestSupport.hpp"

#include "headless/HeadlessArgs.hpp"
#include "region/RegionPlan.hpp"
#include "sd/TextReuse.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

// A prompt per region: the rectangles, the text of a region, the weight of each
// run in each latent cell (docs/10_pipeline/regional_prompt.md).
void testRegionPlan() {
    using region::Region;
    using region::Weights;

    const Region left{0.0f, 0.0f, 0.5f, 1.0f, "an elf"};
    const Region right{0.5f, 0.0f, 1.0f, 1.0f, "a wolf"};

    // What can be run.
    region::check({}, 0.0f);
    region::check({}, 5.0f);                         // no region: the base is not looked at
    region::check({left, right}, 0.0f);
    region::check({left}, region::kMaxBase);
    CHECK(throws([&] { region::check({left, right, left, right, left}, 0.0f); }));        // more than 4
    CHECK(throws([&] { region::check({Region{-0.1f, 0.0f, 0.5f, 1.0f, "a"}}, 0.0f); }));
    CHECK(throws([&] { region::check({Region{0.0f, 0.0f, 1.5f, 1.0f, "a"}}, 0.0f); }));
    CHECK(throws([&] { region::check({Region{0.5f, 0.0f, 0.5f, 1.0f, "a"}}, 0.0f); }));   // no width
    CHECK(throws([&] { region::check({Region{0.6f, 0.0f, 0.4f, 1.0f, "a"}}, 0.0f); }));   // right before left
    CHECK(throws([&] { region::check({Region{0.0f, 0.0f, 0.5f, 0.01f, "a"}}, 0.0f); }));  // too thin
    CHECK(throws([&] { region::check({Region{0.0f, 0.0f, 0.5f, 1.0f, "  "}}, 0.0f); }));  // no text
    CHECK(throws([&] { region::check({Region{0.0f, 0.0f, std::nanf(""), 1.0f, "a"}}, 0.0f); }));
    CHECK(throws([&] { region::check({left}, 1.0f); }));
    CHECK(throws([&] { region::check({left}, -0.1f); }));
    CHECK(throws([&] { region::check({left}, std::nanf("")); }));

    // The text of a region: its own, then the main prompt.
    CHECK(region::textOf("forest at dusk, storybook", left) == "an elf, forest at dusk, storybook");
    CHECK(region::textOf(" , forest at dusk, ", left) == "an elf, forest at dusk");
    CHECK(region::textOf("", left) == "an elf");
    CHECK(region::textOf(" , ", left) == "an elf");

    CHECK(region::softCells(64, 64) == 4);
    CHECK(region::softCells(128, 96) == 6);
    CHECK(region::softCells(16, 16) == 2);

    const auto at = [](const std::vector<float>& map, int w, int x, int y) {
        return map[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)];
    };
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-4f; };
    // In every cell the weights add up to 1.
    const auto addsUp = [&](const Weights& w) {
        for (std::size_t i = 0; i < w.rest.size(); ++i) {
            float sum = w.rest[i];
            for (const auto& map : w.regions) sum += map[i];
            if (!near(sum, 1.0f)) return false;
        }
        return true;
    };

    // Two halves, 64 x 64: each has its side, the border between them is soft
    // over 4 cells, and the main prompt alone is not run.
    {
        const Weights w = region::weights({left, right}, 64, 64, 0.0f);
        CHECK(w.regions.size() == 2 && w.regions[0].size() == 64u * 64u && w.rest.size() == 64u * 64u);
        CHECK(!w.restUsed);
        CHECK(addsUp(w));
        CHECK(near(at(w.regions[0], 64, 0, 0), 1.0f) && near(at(w.regions[1], 64, 0, 0), 0.0f));
        CHECK(near(at(w.regions[0], 64, 63, 63), 0.0f) && near(at(w.regions[1], 64, 63, 63), 1.0f));
        CHECK(near(at(w.regions[0], 64, 29, 10), 1.0f));        // 2.5 cells inside: past the soft border
        CHECK(near(at(w.regions[0], 64, 31, 10), 0.625f));      // half a cell inside
        CHECK(near(at(w.regions[0], 64, 32, 10), 0.375f));      // half a cell outside
        CHECK(near(at(w.regions[1], 64, 31, 10), 0.375f));
        CHECK(near(at(w.regions[0], 64, 34, 10), 0.0f));
        // The top and the bottom are the image's own border: not softened.
        CHECK(near(at(w.regions[0], 64, 5, 0), 1.0f) && near(at(w.regions[0], 64, 5, 63), 1.0f));
    }
    // A base weight: the main prompt alone has it everywhere, the regions share the rest.
    {
        const Weights w = region::weights({left, right}, 64, 64, 0.25f);
        CHECK(w.restUsed);
        CHECK(addsUp(w));
        CHECK(near(at(w.rest, 64, 0, 0), 0.25f) && near(at(w.rest, 64, 32, 32), 0.25f));
        CHECK(near(at(w.regions[0], 64, 0, 0), 0.75f));
    }
    // One region in a corner: what it does not cover goes to the main prompt.
    {
        const Region corner{0.0f, 0.0f, 0.5f, 0.5f, "a lantern"};
        const Weights w = region::weights({corner}, 64, 64, 0.0f);
        CHECK(w.restUsed);
        CHECK(addsUp(w));
        CHECK(near(at(w.regions[0], 64, 5, 5), 1.0f) && near(at(w.rest, 64, 5, 5), 0.0f));
        CHECK(near(at(w.regions[0], 64, 60, 60), 0.0f) && near(at(w.rest, 64, 60, 60), 1.0f));
        CHECK(near(at(w.regions[0], 64, 5, 60), 0.0f));          // under it
    }
    // Two regions over each other: each has half of the shared cells.
    {
        const Region whole{0.0f, 0.0f, 1.0f, 1.0f, "a meadow"};
        const Weights w = region::weights({whole, left}, 64, 64, 0.0f);
        CHECK(!w.restUsed);
        CHECK(addsUp(w));
        CHECK(near(at(w.regions[0], 64, 5, 5), 0.5f) && near(at(w.regions[1], 64, 5, 5), 0.5f));
        CHECK(near(at(w.regions[0], 64, 60, 5), 1.0f) && near(at(w.regions[1], 64, 60, 5), 0.0f));
    }
    // Another grid (the hires pass, a wide image): the same regions.
    {
        const Weights w = region::weights({left, right}, 192, 96, 0.0f);
        CHECK(w.regions[0].size() == 192u * 96u);
        CHECK(addsUp(w) && !w.restUsed);
        CHECK(near(at(w.regions[0], 192, 10, 90), 1.0f) && near(at(w.regions[1], 192, 180, 90), 1.0f));
    }
    // No grid, no map; no region, everything to the main prompt.
    CHECK(region::weights({left}, 0, 0, 0.0f).rest.empty());
    {
        const Weights w = region::weights({}, 8, 8, 0.0f);
        CHECK(w.regions.empty() && w.restUsed && near(w.rest[0], 1.0f));
    }

    CHECK(region::describe(left) == "left 0 to 0.5, top 0 to 1: an elf");

    // On the command line.
    CHECK((headless::regionOf("0,0,0.5,1:an elf") == left));
    CHECK((headless::regionOf("0.5,0,1,1: a wolf ") == right));
    CHECK((headless::regionOf("0,0,1,0.25:a sign that reads 12:30")
           == Region{0.0f, 0.0f, 1.0f, 0.25f, "a sign that reads 12:30"}));
    for (const char* bad : {"", "an elf", "0,0,0.5,1", "0,0,0.5,1:", "0,0,0.5,1: ", "0,0,0.5:an elf",
                            "0,0,0.5,1,1:an elf", "0,0,half,1:an elf", "0,0,0.5x,1:an elf", "0,,0.5,1:an elf",
                            "0, 0,0.5,1:an elf"})
        CHECK(throws([bad] { headless::regionOf(bad); }));
    CHECK(headless::regionBaseOf("0") == 0.0f);
    CHECK(near(headless::regionBaseOf("0.25"), 0.25f));
    for (const char* bad : {"", "1", "-0.1", "much", "0.2x", "nan"})
        CHECK(throws([bad] { headless::regionBaseOf(bad); }));

    // The kept text of the last run: the regions' texts are part of what it is.
    {
        sd::KeptText kept;
        kept.valid       = true;
        kept.prompt      = "a forest";
        kept.negative    = "blurry";
        CHECK(kept.matches("a forest", "blurry"));
        CHECK(!kept.matches("a forest", "blurry", {"a forest, an elf"}));
        kept.regionTexts = {"a forest, an elf", "a forest, a wolf"};
        CHECK(!kept.matches("a forest", "blurry"));
        CHECK(kept.matches("a forest", "blurry", {"a forest, an elf", "a forest, a wolf"}));
        CHECK(!kept.matches("a forest", "blurry", {"a forest, a wolf", "a forest, an elf"}));
        const sd::TextStepState state{false, false, false, false};
        CHECK(sd::planTextStep(kept, "a forest", "blurry", state, kept.regionTexts).reuse);
        CHECK(!sd::planTextStep(kept, "a forest", "blurry", state).reuse);
    }
}
