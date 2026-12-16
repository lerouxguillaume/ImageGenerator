#include "TestSupport.hpp"

#include "job/GenerationJobBuilder.hpp"
#include "gallery/ImageMetadata.hpp"
#include "gallery/RecordSummary.hpp"
#include "headless/HeadlessArgs.hpp"
#include "presets/PresetManager.hpp"
#include "region/RegionBoxes.hpp"
#include "region/RegionPlan.hpp"
#include "sd/core/RecordParams.hpp"
#include "sd/core/TextReuse.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

// A prompt per region: the rectangles, the text of a region, the weight of each
// run in each latent cell.
void testRegionPlan(const fs::path& tmp) {
    using region::Region;
    using region::Weights;

    const Region left{0.0f, 0.0f, 0.5f, 1.0f, "an elf"};
    const Region right{0.5f, 0.0f, 1.0f, 1.0f, "a wolf"};

    // What can be run.
    CHECK(region::check({}, 0.0f).ok());
    CHECK(region::check({}, 5.0f).ok());                         // no region: the base is not looked at
    CHECK(region::check({left, right}, 0.0f).ok());
    CHECK(region::check({left}, region::kMaxBase).ok());
    CHECK(!region::check({left, right, left, right, left}, 0.0f));        // more than 4
    CHECK(!region::check({Region{-0.1f, 0.0f, 0.5f, 1.0f, "a"}}, 0.0f));
    CHECK(!region::check({Region{0.0f, 0.0f, 1.5f, 1.0f, "a"}}, 0.0f));
    CHECK(!region::check({Region{0.5f, 0.0f, 0.5f, 1.0f, "a"}}, 0.0f));   // no width
    CHECK(!region::check({Region{0.6f, 0.0f, 0.4f, 1.0f, "a"}}, 0.0f));   // right before left
    CHECK(!region::check({Region{0.0f, 0.0f, 0.5f, 0.01f, "a"}}, 0.0f));  // too thin
    CHECK(!region::check({Region{0.0f, 0.0f, 0.5f, 1.0f, "  "}}, 0.0f));  // no text
    CHECK(!region::check({Region{0.0f, 0.0f, std::nanf(""), 1.0f, "a"}}, 0.0f));
    CHECK(!region::check({left}, 1.0f));
    CHECK(!region::check({left}, -0.1f));
    CHECK(!region::check({left}, std::nanf("")));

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

    // Where a region is, in words.
    CHECK(region::place(left) == "left half" && region::place(right) == "right half");
    CHECK(region::place(Region{0.0f, 0.0f, 1.0f, 0.5f, "a"}) == "top half");
    CHECK(region::place(Region{0.0f, 0.5f, 1.0f, 1.0f, "a"}) == "bottom half");
    CHECK(region::place(Region{0.0f, 0.0f, 1.0f, 1.0f, "a"}) == "whole image");
    CHECK(region::place(Region{0.25f, 0.0f, 0.75f, 0.5f, "a"}) == "25 to 75 % across, 0 to 50 % down");
    // The three columns of the card, as the command line writes them too.
    CHECK(region::place(Region{0.0f, 0.0f, 0.3333f, 1.0f, "a"}) == "left third");
    CHECK(region::place(Region{0.3333f, 0.0f, 0.6667f, 1.0f, "a"}) == "middle third");
    CHECK(region::place(Region{0.6667f, 0.0f, 1.0f, 1.0f, "a"}) == "right third");
    for (const Region& part : region::fromCard({region::Layout::Columns3, {"a", "b", "c"}}))
        CHECK(region::place(part).ends_with(" third"));
    CHECK(region::place(Region{0.0f, 0.0f, 0.3333f, 0.5f, "a"}) == "0 to 33 % across, 0 to 50 % down");

    // Four decimals: what the generation data keeps, and what a run uses.
    CHECK((region::rounded(left) == left));
    CHECK(region::rounded(1.0f / 3.0f) == 0.3333f);
    CHECK((region::rounded(Region{1.0f / 3.0f, 0.0f, 2.0f / 3.0f, 1.0f, "a"}) == Region{0.3333f, 0.0f, 0.6667f, 1.0f, "a"}));

    // In the generation data: written only for a run with regions, read back
    // as run, shown in the Info column, given again to a run made from the
    // image, and said by Reuse, which cannot set them.
    {
        gallery::GenerationRecord r;
        r.compiledPrompt = "a forest";
        CHECK(gallery::recordToJson(r).find("region") == std::string::npos);
        CHECK(gallery::recordToParametersText(r).find("Regions") == std::string::npos);
        CHECK(gallery::planReuse(r, {}, 0, {}).notes.size() == 1);        // the model only

        const Region third{1.0f / 3.0f, 0.0f, 2.0f / 3.0f, 1.0f, "a lantern: lit"};
        r.regions    = {left, region::rounded(third)};
        r.regionBase = 0.2f;
        const auto back = gallery::recordFromJson(gallery::recordToJson(r));
        CHECK(back && back->regions == r.regions && back->regionBase == 0.2f);
        CHECK(gallery::recordToParametersText(r).find(", Regions: 2") != std::string::npos);

        GenerationParams p;
        sd::applyRecord(*back, p);
        CHECK(p.regions == r.regions && p.regionBase == 0.2f);
        sd::applyRecord(gallery::GenerationRecord{}, p);                  // an image without: none
        CHECK(p.regions.empty() && p.regionBase == 0.0f);

        std::vector<std::string> rows;
        for (const auto& row : gallery::summarize(r, true))
            if (row.label == "REGION") rows.push_back(row.value);
        // The weight of the prompt alone has its own row, after the regions.
        CHECK(rows.size() == 3);
        CHECK(rows.size() == 3 && rows[0] == "left half: an elf");
        CHECK(rows.size() == 3 && rows[1] == "middle third: a lantern: lit");
        CHECK(rows.size() == 3 && rows[2] == "everywhere: the prompt alone at 0.2");
        r.regionBase = 0.0f;
        rows.clear();
        for (const auto& row : gallery::summarize(r, true))
            if (row.label == "REGION") rows.push_back(row.value);
        CHECK(rows.size() == 2);
        r.regionBase = 0.2f;

        // The region of a point, for the detailer: the one that holds it, the
        // smallest when several do, none outside them all.
        {
            const region::Region half{0.0f, 0.0f, 0.5f, 1.0f, "an elf"};
            const region::Region corner{0.0f, 0.0f, 0.3f, 0.3f, "a bird"};
            const std::vector<region::Region> both{half, corner};
            const region::Region* found = region::regionAt(both, 0.4f, 0.5f);
            CHECK(found && found->text == "an elf");
            found = region::regionAt(both, 0.1f, 0.1f);
            CHECK(found && found->text == "a bird");
            CHECK(region::regionAt(both, 0.8f, 0.5f) == nullptr);
            CHECK(region::regionAt({}, 0.5f, 0.5f) == nullptr);
            // One region that is no layout's part: the note in the singular.
            gallery::GenerationRecord one;
            one.regions = {corner};
            const auto notes = gallery::planReuse(one, {}, 0, {}).notes;
            CHECK(!notes.empty()
                  && notes.back() == "Made with 1 region that is not a layout of the Regions card: not restored");
        }

        // Reuse: these two are not the parts of one layout of the card.
        const auto plan = gallery::planReuse(r, {}, 0, {});
        CHECK(!plan.regions && plan.notes.size() == 2
              && plan.notes.back() == "Made with 2 regions that are not a layout of the Regions card: not restored");
        // The two halves are: the card comes back, and the weight of the
        // prompt alone, which the card does not have, is said.
        r.regions = {right, left};
        const auto halves = gallery::planReuse(r, {}, 0, {});
        CHECK(halves.regions && halves.regions->layout == region::Layout::Columns2
              && halves.regions->texts[0] == "an elf" && halves.regions->texts[1] == "a wolf");
        CHECK(halves.notes.size() == 2 && halves.notes.back() == "Regions: the weight of the prompt alone (0.2) is not restored");
        r.regionBase = 0.0f;
        CHECK(gallery::planReuse(r, {}, 0, {}).notes.size() == 1);
        r.regions = {left, region::rounded(third)};

        // No base: no key. Regions that cannot be run (a hand-made file): none.
        r.regionBase = 0.0f;
        CHECK(gallery::recordToJson(r).find("regionBase") == std::string::npos);
        const auto broken = gallery::recordFromJson(
            R"({"version":1,"regions":[{"left":0.6,"top":0,"right":0.4,"bottom":1,"text":"a"}],"regionBase":0.2})");
        CHECK(broken && broken->regions.empty() && broken->regionBase == 0.0f);
    }

    // The layouts of the REGIONS card.
    {
        using region::Card;
        using region::Layout;
        CHECK(region::partCount(Layout::Columns2) == 2 && region::partCount(Layout::Columns3) == 3
              && region::partCount(Layout::Rows2) == 2);
        CHECK(std::string(region::partLabel(Layout::Columns3, 1)) == "Middle"
              && std::string(region::partLabel(Layout::Rows2, 1)) == "Bottom"
              && std::string(region::partLabel(Layout::Columns2, 1)) == "Right");
        for (Layout layout : region::kLayouts)
            CHECK(region::layoutFromId(region::layoutId(layout)) == layout);
        CHECK(!region::layoutFromId("") && !region::layoutFromId("grid"));

        // One region per part with a text, in the order of the parts.
        CHECK((region::fromCard({Layout::Columns2, {"an elf", "a wolf", "kept, not used"}})
               == std::vector<Region>{left, right}));
        CHECK((region::fromCard({Layout::Rows2, {"a sky", "a sea"}})
               == std::vector<Region>{{0.0f, 0.0f, 1.0f, 0.5f, "a sky"}, {0.0f, 0.5f, 1.0f, 1.0f, "a sea"}}));
        const auto thirds = region::fromCard({Layout::Columns3, {"a", "b", "c"}});
        CHECK(thirds.size() == 3 && thirds[0].x1 == 0.3333f && thirds[1].x0 == 0.3333f
              && thirds[1].x1 == 0.6667f && thirds[2].x1 == 1.0f);
        CHECK(region::check(thirds, 0.0f).ok());
        // A part left empty gives no region; no text at all, none.
        CHECK((region::fromCard({Layout::Columns2, {"", "a wolf"}}) == std::vector<Region>{right}));
        CHECK(region::fromCard({Layout::Columns2, {" ", ""}}).empty());
        CHECK(region::fromCard({Layout::Columns2, {"", "", "only the third"}}).empty());

        // Another layout chosen on the card: two parts are the first and the
        // last text, the middle one is put aside and comes back (QA pass 20, D1).
        {
            const Card three{Layout::Columns3, {"an elf", "a wolf", "a knight"}};
            const Card two = region::withLayout(three, Layout::Columns2);
            CHECK((two == Card{Layout::Columns2, {"an elf", "a knight", "a wolf"}}));
            CHECK(region::fromCard(two).size() == 2 && region::fromCard(two)[1].text == "a knight");
            CHECK(region::withLayout(two, Layout::Columns3) == three);
            CHECK((region::withLayout(three, Layout::Rows2) == Card{Layout::Rows2, {"an elf", "a knight", "a wolf"}}));
            CHECK((region::withLayout(two, Layout::Rows2) == Card{Layout::Rows2, {"an elf", "a knight", "a wolf"}}));
            CHECK(region::withLayout(three, Layout::Columns3) == three);
            // Two texts to three columns: the right one stays on the right.
            CHECK((region::withLayout(Card{Layout::Columns2, {"an elf", "a wolf"}}, Layout::Columns3)
                   == Card{Layout::Columns3, {"an elf", "", "a wolf"}}));
        }

        // Back from regions to the card.
        for (const Card& card : {Card{Layout::Columns2, {"an elf", "a wolf"}}, Card{Layout::Columns3, {"a", "b", "c"}},
                                 Card{Layout::Rows2, {"a sky", "a sea"}}, Card{Layout::Columns3, {"", "b", ""}},
                                 Card{Layout::Columns2, {"", "a wolf"}}})
            CHECK(region::cardOf(region::fromCard(card)) == card);
        CHECK((region::cardOf({right, left}) == Card{Layout::Columns2, {"an elf", "a wolf"}}));   // any order
        CHECK(!region::cardOf({}));
        CHECK(!region::cardOf({left, left}));                                   // the same part twice
        CHECK(!region::cardOf({left, Region{0.0f, 0.5f, 1.0f, 1.0f, "a"}}));    // parts of two layouts
        CHECK(!region::cardOf({Region{0.0f, 0.0f, 0.4f, 1.0f, "a"}}));          // no layout's part

        // The job: the card's regions when it is on, none when it is off, and
        // never a weight for the prompt alone.
        jobbuilder::Request request;
        request.regionCard       = {Layout::Columns2, {"an elf", "a wolf"}};
        request.panel.regions    = {right};       // stale state: not the card's
        request.panel.regionBase = 0.3f;
        CHECK(jobbuilder::build(request).job.params.regions.empty());
        CHECK(jobbuilder::build(request).job.params.regionBase == 0.0f);
        request.regionsOn = true;
        CHECK((jobbuilder::build(request).job.params.regions == std::vector<Region>{left, right}));
        CHECK(jobbuilder::build(request).job.params.regionBase == 0.0f);
        request.regionCard.texts = {"", "", ""};
        CHECK(jobbuilder::build(request).job.params.regions.empty());
    }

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

    // In a preset: the card when it was on, with its texts; a preset saved
    // without it has none.
    {
        const std::string path = (tmp / "region_presets.json").string();
        std::string withId, withoutId;
        {
            PresetManager pm(path);
            GenerationSettings g;
            g.dsl.subject = Token{"forest", 1.0f};
            withoutId = pm.createFromGeneration(g, "plain").id;
            g.regions = {true, {region::Layout::Columns3, {"an elf, (silver hair:1.3)", "", "a wolf"}}};
            withId = pm.createFromGeneration(g, "three").id;
        }
        PresetManager pm(path);
        const auto all = pm.getAllPresets();
        CHECK(all.size() == 2);
        for (const Preset& p : all) {
            if (p.id == withoutId) CHECK(!p.regions.enabled);
            if (p.id == withId)
                CHECK(p.regions.enabled && p.regions.card.layout == region::Layout::Columns3
                      && p.regions.card.texts[0] == "an elf, (silver hair:1.3)"
                      && p.regions.card.texts[1].empty() && p.regions.card.texts[2] == "a wolf");
        }
    }
}

// The boxes of the window (RegionBoxes.hpp): drawn, moved, sized, their texts,
// the layouts, and what a run takes of them.
void testRegionBoxes() {
    using region::Boxes;
    using region::Layout;
    using Hold = Boxes::Hold;
    constexpr float n = 0.02f;   // how near an edge is taken
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-3f; };
    const auto isAt = [near](const region::Region& r, float x0, float y0, float x1, float y1) {
        return near(r.x0, x0) && near(r.y0, y0) && near(r.x1, x1) && near(r.y1, y1);
    };
    const auto drag = [](Boxes& b, float x0, float y0, float x1, float y1) {
        b.press(x0, y0, n, n);
        b.dragTo(x1, y1);
        return b.release();
    };

    Boxes b;
    CHECK(b.empty() && b.selected() == -1 && b.whyNotRun().empty() && b.costNote(true).empty());
    // A click, or a drag too small, draws nothing.
    CHECK(!drag(b, 0.3f, 0.3f, 0.3f, 0.3f) && !drag(b, 0.3f, 0.3f, 0.5f, 0.32f) && b.empty());
    // Drawn from any corner; selected, and waiting for its text.
    CHECK(drag(b, 0.5f, 0.6f, 0.2f, 0.2f) && b.all().size() == 1 && b.selected() == 0);
    CHECK(isAt(b.all()[0], 0.2f, 0.2f, 0.5f, 0.6f) && !b.whyNotRun().empty());
    CHECK(b.setText(0, " , ") && !b.whyNotRun().empty());
    CHECK(b.setText(0, "an elf") && b.whyNotRun().empty() && !b.setText(1, "x") && !b.setText(-1, "x"));
    // What the mouse is on: the edges of the one selected alone.
    CHECK(b.holdAt(0.35f, 0.4f, n, n) == Hold::Inside && b.holdAt(0.8f, 0.8f, n, n) == Hold::Nothing);
    CHECK(b.holdAt(0.21f, 0.4f, n, n) == Hold::Left && b.holdAt(0.49f, 0.59f, n, n) == Hold::BottomRight);
    // Moved, whole inside the image, its size and text kept.
    CHECK(!drag(b, 0.35f, 0.4f, 0.45f, 0.5f) && isAt(b.all()[0], 0.3f, 0.3f, 0.6f, 0.7f));
    drag(b, 0.45f, 0.5f, 5.0f, 0.5f);
    CHECK(isAt(b.all()[0], 0.7f, 0.3f, 1.0f, 0.7f) && b.all()[0].text == "an elf");
    // Sized by an edge and by a corner, never too small nor turned over.
    drag(b, 0.7f, 0.5f, 0.4f, 0.1f);
    CHECK(isAt(b.all()[0], 0.4f, 0.3f, 1.0f, 0.7f));
    drag(b, 0.4f, 0.3f, 2.0f, 2.0f);
    CHECK(isAt(b.all()[0], 0.94f, 0.64f, 1.0f, 0.7f) && region::check(b.all(), 0.0f).ok());
    // An edge let go near the image's border is on it.
    drag(b, 0.94f, 0.64f, 0.005f, 0.008f);
    CHECK(isAt(b.all()[0], 0.0f, 0.0f, 1.0f, 0.7f));

    // While it is drawn it does not go away again; a press on nothing selects
    // nothing.
    b.clear();
    b.press(0.5f, 0.5f, n, n);
    CHECK(!b.dragTo(0.52f, 0.52f) && b.dragTo(0.8f, 0.8f) && b.dragTo(0.49f, 0.8f) && b.all().size() == 1);
    CHECK(region::check({{b.all()[0].x0, b.all()[0].y0, b.all()[0].x1, b.all()[0].y1, "a"}}, 0.0f).ok());
    CHECK(b.release() && !b.release());
    b.press(0.1f, 0.1f, n, n);
    CHECK(b.selected() == -1 && !b.release() && b.all().size() == 1);

    // Of two boxes the smaller one is taken; by its number too.
    b.clear();
    drag(b, 0.1f, 0.1f, 0.9f, 0.9f);
    b.press(0.0f, 0.95f, n, n);
    b.release();
    drag(b, 0.95f, 0.05f, 0.3f, 0.3f);
    CHECK(b.all().size() == 2 && b.select(0) && !b.select(2));
    b.press(0.5f, 0.2f, n, n);
    CHECK(b.selected() == 1);
    b.release();
    CHECK(b.remove(0) && b.all().size() == 1 && b.selected() == -1 && !b.remove(1));

    // No more than a run takes.
    b.clear();
    for (int i = 0; i < region::kMaxRegions + 1; ++i) {
        const float x = 0.2f * static_cast<float>(i);
        drag(b, x + 0.02f, 0.1f, x + 0.15f, 0.5f);
    }
    CHECK(static_cast<int>(b.all().size()) == region::kMaxRegions && b.full());

    // The layouts: their parts; the texts follow, the middle one put aside.
    b.clear();
    b.setLayout(Layout::Columns3);
    CHECK(b.all().size() == 3 && b.selected() == 0);
    b.setText(0, "a");
    b.setText(1, "b");
    b.setText(2, "c");
    CHECK(region::cardOf(b.all())->layout == Layout::Columns3);
    b.setLayout(Layout::Columns2);
    CHECK(b.all().size() == 2 && b.all()[0].text == "a" && b.all()[1].text == "c");
    b.setText(1, "d");
    b.setLayout(Layout::Rows2);
    CHECK(b.all()[1].text == "d" && near(b.all()[1].y0, 0.5f));
    b.setLayout(Layout::Columns3);
    CHECK(b.all()[0].text == "a" && b.all()[1].text == "b" && b.all()[2].text == "d");
    // From boxes of one's own: in their order.
    CHECK(b.selected() == 0);
    drag(b, 0.3333f, 0.5f, 0.2f, 0.5f);
    b.setLayout(Layout::Columns2);
    CHECK(b.all()[0].text == "a" && b.all()[1].text == "b");

    // The time: the prompt alone runs too where no box is.
    CHECK(b.costNote(true) == "About 1.5 times as long" && b.costNote(false) == "About 2 times as long");
    b.remove(1);
    CHECK(b.costNote(true) == "About 1.5 times as long");
}
