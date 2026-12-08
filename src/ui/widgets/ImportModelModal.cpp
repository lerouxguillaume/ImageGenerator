#include "ImportModelModal.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "../Buttons.hpp"
#include "../Helpers.hpp"
#include "../Theme.h"
#include "../../import/ImportPlan.hpp"

// m:ss formatter for the elapsed caption.
static std::string fmtClock(double seconds) {
    if (seconds < 0.0) seconds = 0.0;
    const int total = static_cast<int>(std::lround(seconds));
    const int m = total / 60;
    const int s = total % 60;
    return std::to_string(m) + ":" + (s < 10 ? "0" : "") + std::to_string(s);
}

// ── Sync from importer ────────────────────────────────────────────────────────

void ImportModelModal::syncFrom(const ModelImporter& importer) {
    importerState_ = importer.getState();
    statusMsg_     = importer.getStatusMsg();
    inspection_    = importer.getInspectionResult();
    verifyChecks_  = importer.getVerifyChecks();
    elapsed_       = importer.getElapsedSeconds();
    stoppedPhase_  = importer.getStoppedPhase();
    exportLogPath_ = importer.getExportLogPath().string();
    importer.getExportProgress(exportStep_, exportTotal_);

    latestLog_ = import_plan::statusLine(importer.getLogLines());
}

// Checklist row of a phase (0 = Analyze … 4 = Verify), -1 for the others.
static int stepIndexOf(ModelImporter::State s) {
    switch (s) {
        case ModelImporter::State::Analyzing:       return 0;
        case ModelImporter::State::SettingUpPython: return 1;
        case ModelImporter::State::Exporting:       return 2;
        case ModelImporter::State::Validating:      return 3;
        case ModelImporter::State::Verifying:       return 4;
        default:                                    return -1;
    }
}

// ── Overall progress fraction (0..1) across all phases ─────────────────────────

float ImportModelModal::overallProgress() const {
    const int expectedVerify =
        inspection_.architecture == SafetensorsInfo::Architecture::SDXL ? 4 : 3;
    switch (importerState_) {
        case ModelImporter::State::Idle:            return 0.0f;
        case ModelImporter::State::Analyzing:       return 0.02f;
        case ModelImporter::State::SettingUpPython: return 0.06f;
        case ModelImporter::State::Exporting: {
            float f = exportTotal_ > 0
                          ? static_cast<float>(exportStep_) / static_cast<float>(exportTotal_)
                          : 0.25f;
            return 0.10f + 0.72f * std::min(1.0f, std::max(0.0f, f));
        }
        case ModelImporter::State::Validating:      return 0.85f;
        case ModelImporter::State::Verifying: {
            float f = static_cast<float>(verifyChecks_.size())
                    / static_cast<float>(expectedVerify);
            return 0.88f + 0.11f * std::min(1.0f, f);
        }
        case ModelImporter::State::Done:            return 1.0f;
        case ModelImporter::State::Failed:
        case ModelImporter::State::Cancelled:
            // Freeze roughly where it stopped.
            switch (stoppedPhase_) {
                case ModelImporter::State::Analyzing:       return 0.02f;
                case ModelImporter::State::SettingUpPython: return 0.06f;
                case ModelImporter::State::Validating:      return 0.85f;
                case ModelImporter::State::Verifying:       return 0.90f;
                default:                                    return 0.45f;
            }
    }
    return 0.0f;
}

// ── Progress bar (elapsed time, a moving highlight while running, marquee for setup) ──

void ImportModelModal::drawProgressBar(sf::RenderWindow& win, float x, float y, float w) {
    auto& theme        = Theme::instance();
    const auto& colors = theme.colors();
    sf::Font& font     = theme.getFont();

    const bool running   = importing();
    const bool failed    = importerState_ == ModelImporter::State::Failed;
    const bool cancelled = importerState_ == ModelImporter::State::Cancelled;
    const bool done      = importerState_ == ModelImporter::State::Done;

    // Phase caption (left) + elapsed time (right). No time estimate: the steps are
    // too uneven for one that holds (it said "~14:35 left" for a 1:15 import).
    const char* phaseName = "Ready to import";
    switch (importerState_) {
        case ModelImporter::State::Analyzing:       phaseName = "Analyzing file";        break;
        case ModelImporter::State::SettingUpPython: phaseName = "Setting up Python";     break;
        case ModelImporter::State::Exporting:       phaseName = "Exporting ONNX";        break;
        case ModelImporter::State::Validating:      phaseName = "Validating files";      break;
        case ModelImporter::State::Verifying:       phaseName = "Verifying inference";   break;
        case ModelImporter::State::Done:            phaseName = "Done";                  break;
        case ModelImporter::State::Failed:          phaseName = "Failed";                break;
        case ModelImporter::State::Cancelled:       phaseName = "Cancelled";             break;
        default: break;
    }
    std::string leftCap = phaseName;
    if (importerState_ == ModelImporter::State::Exporting && exportTotal_ > 0)
        leftCap += "  (" + std::to_string(exportStep_) + "/" + std::to_string(exportTotal_) + ")";

    const float frac = overallProgress();
    std::string rightCap;
    if (running || done || failed || cancelled)
        rightCap = fmtClock(elapsed_) + " elapsed";

    Helpers::drawText(win, font, leftCap,
                      failed ? colors.red
                             : (done ? colors.green : (cancelled ? colors.muted : colors.text)),
                      x, y, 13, true);
    if (!rightCap.empty()) {
        const float approxW = static_cast<float>(rightCap.size()) * 6.2f;
        Helpers::drawText(win, font, rightCap, colors.muted,
                          x + w - approxW, y + 1.f, 12, false);
    }

    // Bar track + fill.
    const float barY = y + 22.f;
    const float barH = 12.f;
    Helpers::drawRect(win, {x, barY, w, barH}, colors.surfaceInset, colors.border, 1.f);

    const sf::Color fillCol = failed ? colors.red
                            : (done ? colors.green : (cancelled ? colors.muted : colors.blue));
    if (importerState_ == ModelImporter::State::SettingUpPython) {
        // Unknown duration → indeterminate marquee so it still feels alive.
        const float segW = w * 0.28f;
        const float span = w - segW;
        float t = std::fmod(static_cast<float>(elapsed_) * 90.f, 2.f * span);
        if (t > span) t = 2.f * span - t;  // ping-pong
        Helpers::drawRect(win, {x + t + 1.f, barY + 1.f, segW - 2.f, barH - 2.f},
                          fillCol, fillCol, 0.f);
    } else if (frac > 0.0f) {
        const float fw = std::max(2.f, (w - 2.f) * frac);
        Helpers::drawRect(win, {x + 1.f, barY + 1.f, fw, barH - 2.f}, fillCol, fillCol, 0.f);
        if (running) {
            // The fill only moves when a step ends, and the UNet step is most of
            // an import: a lighter band sweeps the fill so the bar never looks
            // stuck. It says "working", not how much is left.
            const float bandW = std::min(70.f, fw);
            const float pos   = std::fmod(static_cast<float>(elapsed_) * 140.f, fw + bandW) - bandW;
            const float left  = std::max(0.f, pos);
            const float right = std::min(fw, pos + bandW);
            if (right > left) {
                const sf::Color band(255, 255, 255, 70);
                Helpers::drawRect(win, {x + 1.f + left, barY + 1.f, right - left, barH - 2.f},
                                  band, band, 0.f);
            }
        }
    }
}

// ── Checklist (green ✓ done · blue ▶ active · red ✗ failed · • pending) ───────

// The marks are drawn, not written: the tick, the cross and the triangle are
// characters the font taken on Windows (Arial) does not have, and each showed
// as an empty box there (QA pass 16, M1).
namespace {

enum class Mark { Tick, Cross, Play };

// A stroke from a to b, `thick` wide.
void drawStroke(sf::RenderWindow& win, sf::Vector2f a, sf::Vector2f b, float thick, sf::Color col) {
    const sf::Vector2f d = b - a;
    const float len = std::sqrt(d.x * d.x + d.y * d.y);
    if (len <= 0.f) return;
    const sf::Vector2f n{-d.y / len * thick * 0.5f, d.x / len * thick * 0.5f};
    sf::ConvexShape quad(4);
    quad.setPoint(0, a + n);
    quad.setPoint(1, b + n);
    quad.setPoint(2, b - n);
    quad.setPoint(3, a - n);
    quad.setFillColor(col);
    win.draw(quad);
}

// A mark in the square of side `s` whose top left corner is (x, y).
void drawMark(sf::RenderWindow& win, Mark mark, sf::Color col, float x, float y, float s) {
    const float thick = std::max(1.5f, s * 0.17f);
    switch (mark) {
        case Mark::Tick:
            drawStroke(win, {x + s * 0.08f, y + s * 0.55f}, {x + s * 0.40f, y + s * 0.86f}, thick, col);
            drawStroke(win, {x + s * 0.36f, y + s * 0.86f}, {x + s * 0.94f, y + s * 0.14f}, thick, col);
            break;
        case Mark::Cross:
            drawStroke(win, {x + s * 0.14f, y + s * 0.14f}, {x + s * 0.86f, y + s * 0.86f}, thick, col);
            drawStroke(win, {x + s * 0.86f, y + s * 0.14f}, {x + s * 0.14f, y + s * 0.86f}, thick, col);
            break;
        case Mark::Play: {
            sf::ConvexShape tri(3);
            tri.setPoint(0, {x + s * 0.20f, y + s * 0.10f});
            tri.setPoint(1, {x + s * 0.90f, y + s * 0.50f});
            tri.setPoint(2, {x + s * 0.20f, y + s * 0.90f});
            tri.setFillColor(col);
            win.draw(tri);
            break;
        }
    }
}

} // namespace

void ImportModelModal::drawChecklist(sf::RenderWindow& win, float x, float y, float w) {
    auto& theme        = Theme::instance();
    const auto& colors = theme.colors();
    sf::Font& font     = theme.getFont();

    static const char* kSteps[] = {
        "Analyze file", "Set up Python", "Export ONNX", "Validate files", "Verify inference"};
    // A ControlNet has no inference check: its list ends at "Validate files".
    const int kN = inspection_.modelType == SafetensorsInfo::ModelType::ControlNet ? 4 : 5;

    // Current step index, and whether the run failed or was cancelled there.
    // An ended run marks the phase the importer says it stopped in (it used to
    // be guessed: "Export ONNX" unless verify results existed, which was wrong
    // for a cancel during setup or early in verification).
    const bool failed    = importerState_ == ModelImporter::State::Failed;
    const bool cancelled = importerState_ == ModelImporter::State::Cancelled;
    int cur = -1;
    if (importerState_ == ModelImporter::State::Done) cur = 5;
    else if (failed || cancelled)                     cur = stepIndexOf(stoppedPhase_);
    else                                              cur = stepIndexOf(importerState_);
    const bool stopped = failed || cancelled;

    // Animated ellipsis on the active step for a sense of life.
    const int dots = static_cast<int>(elapsed_ * 2.0) % 4;
    const std::string ell(static_cast<size_t>(dots), '.');

    const float rowH = 26.f;
    float ly = y;
    for (int i = 0; i < kN; ++i) {
        const bool isDone   = cur >= 0 && i < cur;
        const bool isActive = i == cur && !stopped;
        const bool isFail   = i == cur && failed;
        const bool isCancel = i == cur && cancelled;

        // Pending and cancelled keep a character every font has.
        if (isDone)        drawMark(win, Mark::Tick,  colors.green, x, ly + 4.f, 12.f);
        else if (isFail)   drawMark(win, Mark::Cross, colors.red,   x, ly + 4.f, 12.f);
        else if (isActive) drawMark(win, Mark::Play,  colors.blue,  x, ly + 4.f, 12.f);
        else Helpers::drawText(win, font, isCancel ? "–" : "•", colors.muted, x, ly, 15, true);
        std::string label = kSteps[i];
        if (isActive) label += ell;
        if (isCancel) label += "  (cancelled)";
        Helpers::drawText(win, font, label,
                          (isDone || isActive || isFail || isCancel) ? colors.text : colors.muted,
                          x + 24.f, ly + 1.f, 14, isActive || isFail);

        ly += rowH;

        // Verification sub-items nest under "Verify inference".
        if (i == 4 && !verifyChecks_.empty()) {
            for (const auto& c : verifyChecks_) {
                using Status = ModelImporter::VerifyCheck::Status;
                const sf::Color scol = c.status == Status::Warn ? colors.injury
                                     : c.status == Status::Fail ? colors.red
                                     : c.status == Status::Skip ? colors.muted : colors.green;
                if (c.status == Status::Warn || c.status == Status::Skip)
                    Helpers::drawText(win, font, c.status == Status::Warn ? "!" : "–", scol, x + 26.f, ly, 13, true);
                else
                    drawMark(win, c.status == Status::Fail ? Mark::Cross : Mark::Tick, scol, x + 26.f, ly + 4.f, 10.f);
                Helpers::drawText(win, font, c.name, scol, x + 42.f, ly + 1.f, 12, false);

                // Reason, clipped to the remaining width.
                const float detailX = x + 42.f + 118.f;
                const size_t maxCh   = static_cast<size_t>((x + w - detailX) / 6.0f);
                std::string detail   = c.detail;
                if (maxCh > 1 && detail.size() > maxCh)
                    detail = detail.substr(0, maxCh - 1) + "…";
                Helpers::drawText(win, font, detail, colors.muted, detailX, ly + 1.f, 12, false);
                ly += 20.f;
            }
        }
    }
}

// ── Render ────────────────────────────────────────────────────────────────────

void ImportModelModal::render(sf::RenderWindow& win) {
    auto& theme        = Theme::instance();
    const auto& colors = theme.colors();
    const auto& type   = theme.typography();
    sf::Font& font     = theme.getFont();

    const float winW = static_cast<float>(win.getSize().x);
    const float winH = static_cast<float>(win.getSize().y);
    const float cx   = winW / 2.f;
    const float cy   = winH / 2.f;

    // Dim overlay
    sf::RectangleShape dim({winW, winH});
    dim.setFillColor(colors.overlay);
    win.draw(dim);

    // Modal box
    const float mW = 720.f;
    const float mH = 540.f;
    const float mX = cx - mW / 2.f;
    const float mY = cy - mH / 2.f;
    modalRect_ = {mX, mY, mW, mH};
    Helpers::drawRect(win, modalRect_, colors.panel, colors.border, 1.f);
    Helpers::drawText(win, font, "Import Model", colors.gold,
                      mX + 20.f, mY + 18.f, type.subsectionTitle, true);

    const float pad  = 20.f;
    const float rowH = 32.f;
    const float labelW = 70.f;
    float curY = mY + 54.f;

    // ── File row ─────────────────────────────────────────────────────────────
    Helpers::drawText(win, font, "File", colors.muted,
                      mX + pad, curY + 8.f, type.sectionTitle, false);

    const float fieldW  = mW - pad * 2.f - labelW - 80.f;
    const float fieldX  = mX + pad + labelW;
    fileFieldRect_ = {fieldX, curY, fieldW, rowH};
    Helpers::drawRect(win, fileFieldRect_, colors.surfaceInset, colors.border, 1.f);

    // Clip the file path text if too long (show tail)
    const std::string displayPath = filePath.empty() ? "No file selected…" : filePath;
    Helpers::drawText(win, font,
                      displayPath.size() > 60
                          ? "…" + displayPath.substr(displayPath.size() - 57)
                          : displayPath,
                      filePath.empty() ? colors.muted : colors.text,
                      fieldX + 6.f, curY + 9.f, type.sectionTitle, false);

    btnBrowse_ = {fieldX + fieldW + 8.f, curY, 68.f, rowH};
    drawButton(win, btnBrowse_, "Browse", colors.panel2, colors.text, false, 12, font);

    curY += rowH + 10.f;

    // ── Arch row (read-only — architecture is always inferred) ────────────────
    Helpers::drawText(win, font, "Arch", colors.muted,
                      mX + pad, curY + 8.f, type.sectionTitle, false);

    const sf::FloatRect archField = {mX + pad + labelW, curY, fieldW + 76.f, rowH};
    Helpers::drawRect(win, archField, colors.surfaceInset, colors.border, 1.f);

    const bool isControlNet =
        inspection_.valid && inspection_.modelType == SafetensorsInfo::ModelType::ControlNet;
    const bool familyKnown =
        inspection_.valid
        && inspection_.architecture != SafetensorsInfo::Architecture::Unknown;
    // A LoRA is not imported: said here, before Import refuses it (QA pass 17
    // saw "SD 1.5 · F16 (auto-detected)" for one, as for a model).
    const bool isLora =
        inspection_.valid && inspection_.modelType == SafetensorsInfo::ModelType::LoRA;
    const bool archDetected = (familyKnown || isControlNet) && !isLora;
    // "ControlNet  ·  SD 1.5  ·  F16": what the file is comes first, as it
    // decides where the import goes (the ControlNet folder, not the models).
    std::string archText = "Auto-detected from file on import";
    if (archDetected) {
        archText.clear();
        if (isControlNet) archText = "ControlNet  ·  ";
        if (familyKnown)  archText += std::string(inspection_.architectureName()) + "  ·  ";
        archText += inspection_.dtype + "   (auto-detected)";
    } else if (isLora) {
        archText = "LoRA  ·  not imported here (put it in the LoRA folder)";
    }
    Helpers::drawText(win, font, archText,
                      archDetected ? colors.goldLt : colors.muted,
                      archField.left + 8.f, curY + 9.f, type.sectionTitle, false);

    curY += rowH + 16.f;

    // ── Progress bar (phase caption + elapsed time + fill) ────────────────────
    drawProgressBar(win, mX + pad, curY, mW - pad * 2.f);
    curY += 46.f;

    // ── Checklist of pipeline steps ───────────────────────────────────────────
    drawChecklist(win, mX + pad, curY, mW - pad * 2.f);

    // ── Bottom buttons ────────────────────────────────────────────────────────
    const float btnW = 100.f;
    const float btnH = 34.f;
    const float btnY = mY + mH - btnH - 16.f;

    // ── Live caption above the buttons: status on Done/Failed, else last log ──
    const sf::Color statusColor = [&] {
        switch (importerState_) {
            case ModelImporter::State::Done:   return colors.green;
            case ModelImporter::State::Failed: return colors.red;
            default:                           return colors.muted;
        }
    }();
    const bool failedRun = importerState_ == ModelImporter::State::Failed;
    const bool terminal  = importerState_ != ModelImporter::State::Idle && !importing();
    // Cut on a character boundary: the text is UTF-8 (paths, "…").
    const auto clip = [](std::string t, std::size_t maxBytes) {
        if (t.size() <= maxBytes) return t;
        std::size_t n = maxBytes - 1;
        while (n > 0 && (static_cast<unsigned char>(t[n]) & 0xC0) == 0x80) --n;
        return t.substr(0, n) + "…";
    };
    // A failure names where the full script output is, under the reason. Both
    // are wrapped, not cut: one line lost the end of the reason (the useful
    // part of a long exception) and the start of the path (QA pass 5, E1).
    const bool  showLogPath = failedRun && !exportLogPath_.empty();
    const float textW = mW - pad * 2.f;
    const float lineH = 15.f;
    std::vector<std::string> pathLines;
    if (showLogPath)
        pathLines = Helpers::wrapLines(font, "Full log: " + exportLogPath_, textW, type.compact, 3);
    std::vector<std::string> captionLines;
    if (failedRun)
        captionLines = Helpers::wrapLines(font, statusMsg_, textW, type.compact, 4);
    else if (const std::string caption = clip(terminal ? statusMsg_ : latestLog_, 100);
             !caption.empty())
        captionLines.push_back(caption);
    // Laid out upwards from the buttons: the path block, a gap, the caption block.
    float textY = btnY - 26.f;
    if (!pathLines.empty()) {
        textY -= lineH * static_cast<float>(pathLines.size() - 1);
        for (std::size_t i = 0; i < pathLines.size(); ++i)
            Helpers::drawText(win, font, pathLines[i], colors.muted, mX + pad,
                              textY + lineH * static_cast<float>(i), type.compact, false);
        textY -= 18.f;
    }
    if (!captionLines.empty()) {
        textY -= lineH * static_cast<float>(captionLines.size() - 1);
        for (std::size_t i = 0; i < captionLines.size(); ++i)
            Helpers::drawText(win, font, captionLines[i], statusColor, mX + pad,
                              textY + lineH * static_cast<float>(i), type.compact, false);
    }
    btnClose_  = {mX + mW - btnW - pad, btnY, btnW, btnH};
    btnAction_ = {mX + mW - btnW * 2.f - pad - 10.f, btnY, btnW, btnH};

    // Import is offered whenever no run is in progress, also after a finished,
    // failed or cancelled one (it used to need the dialog closed and reopened).
    const bool running   = importing();
    const bool canImport = !filePath.empty() && !running;

    drawButton(win, btnAction_,
               running ? "Cancel" : "Import",
               running ? colors.red : colors.blue,
               colors.text,
               !running && !canImport,
               13, font);

    // During an import the dialog stays open (the import needs the memory the
    // generator would use): Close is drawn disabled, with the reason next to it.
    drawButton(win, btnClose_, "Close", colors.panel2, colors.text, running, 13, font);
    if (running)
        Helpers::drawText(win, font, "The dialog stays open during an import. Cancel to stop it.",
                          colors.muted, mX + pad, btnY + 9.f, type.helper, false);
}

// ── Event handling ────────────────────────────────────────────────────────────

bool ImportModelModal::handleEvent(const sf::Event& e, sf::RenderWindow& win) {
    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
        closeRequested = true;
        return true;
    }

    // Only mouse-button events carry e.mouseButton; reading it for any other
    // event type is a wrong-union-member read whose garbage result used to make
    // the caller swallow unrelated events (e.g. the window Close request).
    if (e.type != sf::Event::MouseButtonPressed && e.type != sf::Event::MouseButtonReleased)
        return false;
    if (e.type != sf::Event::MouseButtonPressed
            || e.mouseButton.button != sf::Mouse::Left)
        return modalRect_.contains(
            win.mapPixelToCoords({e.mouseButton.x, e.mouseButton.y}));

    const sf::Vector2f pos = win.mapPixelToCoords({e.mouseButton.x, e.mouseButton.y});

    if (!modalRect_.contains(pos)) return false;

    if (btnBrowse_.contains(pos))  { browseRequested = true; return true; }
    if (btnClose_.contains(pos))   { closeRequested = true; return true; }

    if (btnAction_.contains(pos)) {
        if (importing())
            cancelRequested = true;
        else if (!filePath.empty())
            importRequested = true;
        return true;
    }

    return true; // consume all clicks inside modal
}
