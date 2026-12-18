#include "WindowMain.hpp"

#include "Activity.hpp"
#include "AssistantHand.hpp"
#include "CardQuestion.hpp"
#include "Commands.hpp"
#include "DiskWatch.hpp"
#include "EngineWatch.hpp"
#include "FrameObject.hpp"
#include "GpuMeter.hpp"
#include "CompareImages.hpp"
#include "FavouriteImages.hpp"
#include "Guide.hpp"
#include "ImageActions.hpp"
#include "ImageTools.hpp"
#include "JobQueue.hpp"
#include "LibraryImages.hpp"
#include "CaptionPage.hpp"
#include "PickPage.hpp"
#include "TrainPage.hpp"
#include "DatasetImages.hpp"
#include "LibraryThumbs.hpp"
#include "LibraryView.hpp"
#include "LoraChoice.hpp"
#include "ModelChoice.hpp"
#include "Notices.hpp"
#include "OpenInCreate.hpp"
#include "Palette.hpp"
#include "PromptDraft.hpp"
#include "RegionBoxes.hpp"
#include "RunSettings.hpp"
#include "ImportPage.hpp"
#include "ModelsPage.hpp"
#include "SettingsPage.hpp"
#include "ShownImage.hpp"
#include "UpscaleChoice.hpp"
#include "Session.hpp"
#include "TrashImages.hpp"
#include "Shell.hpp"
#include "../managers/Logger.hpp"
#include "../platform/CrashTrace.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFont>
#include <QFontDatabase>
#include <QGuiApplication>
#include <QImage>
#include <QLibraryInfo>
#include <QQmlApplicationEngine>
#include <QQuickWindow>
#include <QSGRendererInterface>
#include <QString>
#include <QSysInfo>
#include <QTimer>
#include <QUrl>
#include <QVariant>

#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace window {
namespace {

// Qt's own messages (a QML error, a warning of a plugin) go to the app's log:
// Qt prints them to a console, and the window has none on Windows.
void qtMessageToLog(QtMsgType type, const QMessageLogContext& context, const QString& message) {
    std::string line = "Qt: " + message.toStdString();
    if (context.file && context.line > 0)
        line += " (" + std::string(context.file) + ":" + std::to_string(context.line) + ")";
    switch (type) {
        case QtDebugMsg:
        case QtInfoMsg:     Logger::info(line); break;
        case QtWarningMsg:  Logger::warn(line); break;
        case QtCriticalMsg:
        case QtFatalMsg:    Logger::error(line); break;
    }
}

std::string apiName(QSGRendererInterface::GraphicsApi api) {
    switch (api) {
        case QSGRendererInterface::Software:   return "software";
        case QSGRendererInterface::OpenGL:     return "OpenGL";
        case QSGRendererInterface::Direct3D11: return "Direct3D 11";
        case QSGRendererInterface::Direct3D12: return "Direct3D 12";
        case QSGRendererInterface::Vulkan:     return "Vulkan";
        case QSGRendererInterface::Metal:      return "Metal";
        default:                               return "another one (" + std::to_string(static_cast<int>(api)) + ")";
    }
}

// The text's font: every file of the program's /fonts (the weights of one
// family, listed in CMakeLists.txt) is loaded, and the family they give is
// the application's, so that no page names a font. Without them the text is
// in the system's font, and the log says so.
void loadTextFont() {
    QString family;
    int     loaded = 0;
    const QDir fonts(QStringLiteral(":/fonts"));
    for (const QString& file : fonts.entryList(QDir::Files, QDir::Name)) {
        const int id = QFontDatabase::addApplicationFont(fonts.filePath(file));
        if (id < 0) {
            Logger::warn("Window: the font " + file.toStdString() + " could not be loaded");
            continue;
        }
        ++loaded;
        if (family.isEmpty()) family = QFontDatabase::applicationFontFamilies(id).value(0);
    }
    if (family.isEmpty()) {
        Logger::warn("Window: no font of its own, the text is in the system's ("
                     + QGuiApplication::font().family().toStdString() + ")");
        return;
    }
    QFont font = QGuiApplication::font();
    font.setFamily(family);
    QGuiApplication::setFont(font);
    Logger::info("Window: text in " + family.toStdString() + ", " + std::to_string(loaded) + " weights loaded");
}

// The table's screens are Shell's in the same order, after Any: what the keys
// of a command are made with (Commands::shortcuts).
static_assert(static_cast<int>(command::Screen::Create) - 1 == Shell::Create
              && static_cast<int>(command::Screen::Library) - 1 == Shell::Library
              && static_cast<int>(command::Screen::Settings) - 1 == Shell::Settings);

// The screen of a command, as the frame names it. Any has none: Create stands
// for it and is not read.
Shell::Screen screenOf(command::Screen screen) {
    switch (screen) {
        case command::Screen::Train:    return Shell::Train;
        case command::Screen::Library:  return Shell::Library;
        case command::Screen::Models:   return Shell::Models;
        case command::Screen::Settings: return Shell::Settings;
        case command::Screen::Any:
        case command::Screen::Create:   break;
    }
    return Shell::Create;
}

// What each command of the table does (command/CommandTable.hpp), given to
// the door here, where the window's objects are all known: none of them
// knows another, or the door.
void giveCommands(Commands& commands, Shell& shell, Notices& notices, ShownImage& shown, JobQueue& jobs,
                  PromptDraft& draft, ModelChoice& model, LoraChoice& loras, RunSettings& run, CardQuestion& question,
                  ImageActions& actions, ImageTools& tools, Guide& guide, RegionBoxes& regions,
                  UpscaleChoice& upscale, LibraryImages& library, LibraryView& libraryView,
                  TrashImages& trash, CompareImages& pair, FavouriteImages& favourites,
                  SettingsPage& settings, ModelsPage& models, ImportPage& importer, DatasetImages& dataset,
                  CaptionPage& captions, TrainPage& training, PickPage& pick,
                  std::function<bool(const std::string&)> openImage,
                  Activity& activity, Palette& palette, EngineWatch& engineWatch) {
    using Ran = Commands::Ran;
    const auto instant = [&commands](std::string_view id, std::function<void()> act) {
        commands.give(id, {[act = std::move(act)](const QString&) {
                               act();
                               return Ran::Done;
                           },
                           {}});
    };
    const auto cannotRun = [&jobs, &draft, &tools, &guide, &regions] {
        if (const QString why = jobs.whyNot(); !why.isEmpty()) return why;
        if (const QString why = tools.whyNotRun(); !why.isEmpty()) return why;
        if (const QString why = guide.whyNotRun(); !why.isEmpty()) return why;
        if (const QString why = regions.whyNotRun(); !why.isEmpty()) return why;
        return draft.saysNothing() ? QStringLiteral("Type a prompt first.") : QString();
    };
    // Asked at the press and for a run that starts now: one that waits finds
    // the card as the run before leaves it, and a line left alone does not
    // stop at a question.
    const auto runOf = [&question, &jobs](const std::function<bool()>& go) {
        // The question says why nothing started.
        if (!jobs.busy() && question.ask(go)) return Ran::Failed;
        return go() ? Ran::Started : Ran::Failed;
    };
    const auto answerFirst = [] { return QStringLiteral("Answer the question first."); };
    commands.give("create.generate",
                  {[&jobs, runOf](const QString&) { return runOf([&jobs] { return jobs.generate("create.generate"); }); },
                   [&question, cannotRun, answerFirst] { return question.open() ? answerFirst() : cannotRun(); }});
    commands.give("create.vary", {[&jobs, &actions, &loras, runOf](const QString&) {
                                      return runOf([&jobs, &loras, file = actions.file()] {
                                          return jobs.vary("create.vary", file, loras.files());
                                      });
                                  },
                                  [&actions, &question, &jobs, answerFirst] {
                                      if (const QString held = jobs.cardHeld(); !held.isEmpty()) return held;
                                      return question.open() ? answerFirst() : actions.whyNotVary();
                                  }});
    commands.give("create.sharpen", {[&jobs, &actions, runOf](const QString&) {
                                         return runOf([&jobs, &actions, file = actions.file()] {
                                             return jobs.sharpen("create.sharpen", file, actions.forSharpen());
                                         });
                                     },
                                     [&actions, &question, &jobs, answerFirst] {
                                         if (const QString held = jobs.cardHeld(); !held.isEmpty()) return held;
                                         return question.open() ? answerFirst() : actions.whyNotSharpen();
                                     }});
    commands.give("create.sharpenrun",
                  {[&run](const QString&) { return run.setSharpens(!run.sharpens()) ? Ran::Done : Ran::Failed; },
                   [&run] { return run.sharpenFixed(); }});
    commands.give("create.faces", {[&jobs, &actions, runOf](const QString&) {
                                       return runOf([&jobs, &actions, file = actions.file()] {
                                           return jobs.fixFaces("create.faces", file, actions.installed());
                                       });
                                   },
                                   [&actions, &question, &jobs, answerFirst] {
                                       if (const QString held = jobs.cardHeld(); !held.isEmpty()) return held;
                                       return question.open() ? answerFirst() : actions.whyNotFaces();
                                   }});
    commands.give("create.upscale", {[&jobs, &actions, &upscale, runOf](const QString&) {
                                         // As chosen at the press.
                                         const upscale::UpscalerInfo upscaler = *upscale.upscaler();
                                         return runOf([&jobs, upscaler, factor = upscale.factor(),
                                                       file = actions.file()] {
                                             return jobs.upscale("create.upscale", file, upscaler, factor);
                                         });
                                     },
                                     [&actions, &upscale, &question, &jobs, answerFirst] {
                                         if (const QString held = jobs.cardHeld(); !held.isEmpty()) return held;
                                         if (question.open()) return answerFirst();
                                         const QString none = actions.whyNotShown();
                                         return none.isEmpty() ? upscale.whyNot() : none;
                                     }});
    commands.give("create.upscaler", {[&upscale](const QString& id) {
                                          return upscale.choose(id.toStdString()) ? Ran::Done : Ran::Failed;
                                      },
                                      [&upscale] { return upscale.whyNot(); }});
    commands.give("create.upscalefactor", {[&upscale](const QString& factor) {
                                               return upscale.setFactor(factor.toInt()) ? Ran::Done : Ran::Failed;
                                           },
                                           [&upscale] { return upscale.whyNot(); }});
    // Generate's run is what Create holds at the answer; its end is told to
    // the command that asked.
    commands.give("create.runanyway", {[&question](const QString&) {
                                           const std::function<bool()> go = question.close();
                                           return go && go() ? Ran::Done : Ran::Failed;
                                       },
                                       [&question] {
                                           return question.open() ? QString() : QStringLiteral("Nothing was asked.");
                                       }});
    commands.give("create.useseed", {[&run, &actions](const QString&) {
                                         run.lockSeed(actions.seed());
                                         return Ran::Done;
                                     },
                                     [&actions] { return actions.whyNotSeed(); }});
    commands.give("create.randomseed", {[&run](const QString&) {
                                            run.lockSeed(std::nullopt);
                                            return Ran::Done;
                                        },
                                        [&run] {
                                            return run.seedLocked() ? QString()
                                                                    : QStringLiteral("The seed is not locked.");
                                        }});
    commands.give("create.copy", {[&actions](const QString&) { return actions.copy(actions.file()) ? Ran::Done : Ran::Failed; },
                                  [&actions] { return actions.whyNotShown(); }});
    // On either screen, and then told to all who show the image.
    const auto namesOf = [](const std::vector<std::string>& files) {
        std::vector<std::string> names;
        names.reserve(files.size());
        for (const std::string& file : files) names.push_back(std::filesystem::path(file).filename().string());
        return names;
    };
    const auto remove = [&actions, &tools, &library, &trash, namesOf](const std::vector<std::string>& files) {
        const std::vector<std::string> gone = actions.remove(files);
        for (const std::string& file : gone) tools.deleted(file);
        library.removed(namesOf(gone));
        trash.readAgain();
        return gone.empty() ? Ran::Failed : Ran::Done;
    };
    commands.give("create.delete", {[&actions, remove](const QString&) { return remove({actions.file()}); },
                                    [&actions] { return actions.whyNotDelete(); }});
    commands.give("frame.undodelete", {[&actions, &library, &libraryView, &trash, namesOf](const QString&) {
                                           const std::vector<std::string> back = actions.undo();
                                           if (back.empty()) return Ran::Failed;
                                           library.restored(back);
                                           libraryView.restored(namesOf(back));
                                           trash.readAgain();
                                           return Ran::Done;
                                       },
                                       [&actions] { return actions.whyNotUndo(); }});
    // An image of another folder (one dropped) is not in the Library.
    const auto nameShown = [&actions] { return std::filesystem::path(actions.file()).filename().string(); };
    commands.give("create.info", {[&shell, &libraryView, &trash, &pair, nameShown](const QString&) {
                                      trash.setOpen(false);
                                      pair.close();
                                      libraryView.openNew(nameShown());
                                      shell.show(Shell::Library);
                                      return Ran::Done;
                                  },
                                  [&actions] { return actions.whyNotDelete(); }});
    commands.give("create.inlibrary", {[&shell, &libraryView, &trash, &pair, nameShown](const QString&) {
                                           trash.setOpen(false);
                                           pair.close();
                                           libraryView.selectNew(nameShown());
                                           shell.show(Shell::Library);
                                           return Ran::Done;
                                       },
                                       [&actions] { return actions.whyNotDelete(); }});
    const auto heart = [&favourites](const std::string& name) {
        return favourites.toggle(name) ? Ran::Done : Ran::Failed;
    };
    commands.give("create.favourite", {[heart, nameShown](const QString&) { return heart(nameShown()); },
                                       [&actions] { return actions.whyNotDelete(); }});
    commands.give("library.favourite",
                  {[heart, &libraryView](const QString&) { return heart(libraryView.name().toStdString()); },
                   [&libraryView, &trash, &pair] {
                       if (pair.isOpen()) return QStringLiteral("Press the heart of one of them.");
                       return trash.isOpen() ? QStringLiteral("It is in the trash.") : libraryView.whyNotMarked();
                   }});
    commands.give("library.heart", {[heart, &library](const QString& name) {
                                        return library::rowOf(name.toStdString(), library.images()) >= 0
                                                   ? heart(name.toStdString()) : Ran::Failed;
                                    },
                                    {}});
    commands.give("library.open", {[&libraryView](const QString& name) {
                                       return libraryView.open(name) ? Ran::Done : Ran::Failed;
                                   },
                                   {}});
    // What is asked of the Library is seen in its grid: an open image is closed.
    const auto toGrid = [&libraryView, &trash, &pair] {
        libraryView.close();
        trash.setOpen(false);
        pair.close();
    };
    commands.give("library.find", {[&library, toGrid](const QString&) {
                                       toGrid();
                                       library.askSearch();
                                       return Ran::Done;
                                   },
                                   {}});
    commands.give("library.model", {[&library, toGrid](const QString& key) {
                                        toGrid();
                                        return library.chooseModel(key) ? Ran::Done : Ran::Failed;
                                    },
                                    {}});
    commands.give("library.lora", {[&library, toGrid](const QString& key) {
                                       toGrid();
                                       return library.chooseLora(key) ? Ran::Done : Ran::Failed;
                                   },
                                   {}});
    using Switch = void (LibraryImages::*)();
    for (const auto& [id, change] : {std::pair<const char*, Switch>{"library.favourites", &LibraryImages::switchFavourites},
                                     std::pair<const char*, Switch>{"library.othertools", &LibraryImages::switchOtherTools},
                                     std::pair<const char*, Switch>{"library.showall", &LibraryImages::clearFilters}})
        commands.give(id, {[&library, toGrid, change](const QString&) {
                               toGrid();
                               (library.*change)();
                               return Ran::Done;
                           },
                           {}});
    const auto openFirst = [&libraryView] { return libraryView.whyNotOpen(); };
    commands.give("library.close", {[&libraryView, &pair](const QString&) {
                                        libraryView.close();
                                        pair.close();
                                        return Ran::Done;
                                    },
                                    [&pair, openFirst] { return pair.isOpen() ? QString() : openFirst(); }});
    for (const auto& [id, way] : {std::pair{"library.previous", -1}, std::pair{"library.next", 1}})
        commands.give(id, {[&libraryView, way](const QString&) {
                               return libraryView.step(way) ? Ran::Done : Ran::Failed;
                           },
                           [&libraryView, way] { return libraryView.whyNotStep(way); }});
    commands.give("library.tocreate", {[&shell, &libraryView, openImage = std::move(openImage)](const QString&) {
                                           if (!openImage(libraryView.file())) return Ran::Failed;
                                           shell.show(Shell::Create);
                                           return Ran::Done;
                                       },
                                       [&libraryView] { return libraryView.whyNotCreate(); }});
    commands.give("create.dropgiven",
                  {[&run](const QString& id) { return run.dropGiven(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("library.copy", {[&actions, &libraryView](const QString&) {
                                       return actions.copy(libraryView.file()) ? Ran::Done : Ran::Failed;
                                   },
                                   openFirst});
    commands.give("library.delete",
                  {[&library, &libraryView, remove](const QString&) {
                       return remove(libraryView.large() ? std::vector{libraryView.file()} : library.selectedFiles());
                   },
                   // Of those compared one is meant, and which is not known.
                   [&libraryView, &pair] {
                       return pair.isOpen() ? QStringLiteral("Press Delete under one of them.")
                                            : libraryView.whyNotDelete();
                   }});
    commands.give("library.compare", {[&libraryView, &pair](const QString&) {
                                          if (!pair.openSelected()) return Ran::Failed;
                                          libraryView.close();
                                          return Ran::Done;
                                      },
                                      [&pair] { return pair.whyNotOpen(); }});
    commands.give("library.deleteone", {[&library, &libraryView, &pair, remove](const QString& name) {
                                            const std::vector<std::string> kept = pair.without(name.toStdString());
                                            if (kept.empty()) return Ran::Failed;
                                            const Ran ran = remove({(library.folder() / name.toStdString()).string()});
                                            if (ran != Ran::Done) return ran;
                                            // Two or more go on being compared. One alone is not left
                                            // ticked: the next Delete would take it.
                                            if (kept.size() > 1) return ran;
                                            library.selectNone();
                                            libraryView.selectNew(kept.front());
                                            return ran;
                                        },
                                        {}});
    commands.give("library.turn", {[&pair](const QString&) {
                                       pair.turn();
                                       return Ran::Done;
                                   },
                                   [&pair] { return pair.isOpen() ? QString() : QStringLiteral("No images are compared."); }});
    QObject::connect(&pair, &CompareImages::openChanged, &commands, &Commands::refresh);
    commands.give("library.select", {[&library, &trash](const QString& name) {
                                         const std::string file = name.toStdString();
                                         return (trash.isOpen() ? trash.select(file) : library.select(file))
                                                    ? Ran::Done : Ran::Failed;
                                     },
                                     {}});
    commands.give("library.selectto", {[&library, &libraryView, &trash](const QString& name) {
                                           const std::string file = name.toStdString();
                                           return (trash.isOpen() ? trash.selectTo(file)
                                                                  : library.selectTo(file, libraryView.name().toStdString()))
                                                      ? Ran::Done : Ran::Failed;
                                       },
                                       {}});
    commands.give("library.selectall", {[&library, &libraryView, &trash](const QString&) {
                                            libraryView.close();
                                            if (trash.isOpen()) trash.selectAll();
                                            else library.selectAll();
                                            return Ran::Done;
                                        },
                                        {}});
    commands.give("library.unselect", {[&library, &trash](const QString&) {
                                           library.selectNone();
                                           trash.selectNone();
                                           return Ran::Done;
                                       },
                                       [&library, &trash] {
                                           return library.selected() + trash.selected() > 0 ? QString()
                                                                         : QStringLiteral("No image is selected.");
                                       }});
    commands.give("library.sheet", {[&jobs, &library](const QString&) {
                                        if (!jobs.sheet("library.sheet", library.selectedFiles())) return Ran::Failed;
                                        library.selectNone();
                                        return Ran::Started;
                                    },
                                    [&libraryView, &jobs] {
                                        if (const QString held = jobs.cardHeld(); !held.isEmpty()) return held;
                                        return libraryView.whyNotSheet();
                                    }});
    const auto lastSheet = std::make_shared<std::string>();
    QObject::connect(&jobs, &JobQueue::sheetMade, &commands, [&commands, &notices, lastSheet](const QString& file) {
        *lastSheet = std::filesystem::path(file.toStdString()).filename().string();
        commands.refresh();
        notices.post(notice::Kind::Done, "Sheet saved", "", {"library.showsheet", "Show"});
    });
    commands.give("library.showsheet", {[&shell, &libraryView, &trash, lastSheet](const QString&) {
                                            trash.setOpen(false);
                                            libraryView.openNew(*lastSheet);
                                            shell.show(Shell::Library);
                                            return Ran::Done;
                                        },
                                        [lastSheet] {
                                            return lastSheet->empty() ? QStringLiteral("No sheet was made yet.")
                                                                      : QString();
                                        }});
    commands.give("library.trash", {[&library, &libraryView, &trash](const QString&) {
                                        // What is no longer seen is not selected.
                                        library.selectNone();
                                        trash.setOpen(libraryView.large() || !trash.isOpen());
                                        libraryView.close();
                                        return Ran::Done;
                                    },
                                    {}});
    commands.give("library.restore", {[&actions, &library, &trash](const QString&) {
                                          const std::vector<std::string> back = actions.restore(trash.selectedImages());
                                          library.restored(back);
                                          trash.readAgain();
                                          return back.empty() ? Ran::Failed : Ran::Done;
                                      },
                                      [&trash] {
                                          return trash.selected() > 0
                                                     ? QString() : QStringLiteral("Select images of the trash first.");
                                      }});
    QObject::connect(&trash, &TrashImages::changed, &commands, &Commands::refresh);
    QObject::connect(&library, &LibraryImages::selectionChanged, &commands, &Commands::refresh);
    commands.give("create.putdown", {[&tools](const QString&) {
                                         tools.putDown();
                                         return Ran::Done;
                                     },
                                     [&tools] {
                                         return tools.tool().isEmpty() ? QStringLiteral("No tool is in hand.")
                                                                       : QString();
                                     }});
    commands.give("create.paint", {[&tools](const QString&) {
                                       tools.takePaint();
                                       return Ran::Done;
                                   },
                                   [&tools] { return tools.whyNotPaint(); }});
    commands.give("create.extend", {[&tools](const QString&) {
                                        tools.takeExtend();
                                        return Ran::Done;
                                    },
                                    [&tools] { return tools.whyNotExtend(); }});
    const auto extendFirst = [&tools] { return tools.extend() ? QString() : QStringLiteral("Take Extend first."); };
    commands.give("create.extendside", {[&tools](const QString& side) {
                                            return tools.toggleSide(side) ? Ran::Done : Ran::Failed;
                                        },
                                        extendFirst});
    commands.give("create.extendamount", {{}, extendFirst});
    commands.give("create.guide", {[&tools](const QString&) {
                                       tools.takeGuide();
                                       return Ran::Done;
                                   },
                                   [&guide] { return guide.whyNot(); }});
    const auto guideFirst = [&tools] { return tools.guide() ? QString() : QStringLiteral("Take Guide first."); };
    const auto ofGuide = [&commands, &guide, guideFirst](std::string_view id, bool (Guide::*set)(const QString&)) {
        commands.give(id, {[&guide, set](const QString& value) {
                               return (guide.*set)(value) ? Ran::Done : Ran::Failed;
                           },
                           guideFirst});
    };
    ofGuide("create.guidepicture", &Guide::setPicture);
    ofGuide("create.guidekind", &Guide::setKind);
    ofGuide("create.guidenet", &Guide::setNet);
    ofGuide("create.guideway", &Guide::setWay);
    ofGuide("create.guidedetector", &Guide::setDetector);
    commands.give("create.guidestrength", {{}, guideFirst});
    commands.give("create.guidedetail", {{}, [&guide, guideFirst] {
                                             if (const QString why = guideFirst(); !why.isEmpty()) return why;
                                             return guide.readsEdges()
                                                        ? QString()
                                                        : QStringLiteral("No edges are looked for in the picture.");
                                         }});
    commands.give("create.guideshown", {[&guide, &actions](const QString&) {
                                            return guide.setPicture(QString::fromStdString(actions.file()))
                                                       ? Ran::Done : Ran::Failed;
                                        },
                                        [&actions, guideFirst] {
                                            const QString why = guideFirst();
                                            return why.isEmpty() ? actions.whyNotShown() : why;
                                        }});
    // With any tool in hand: the chip that says a guide is on takes it away.
    commands.give("create.guideremove", {[&guide](const QString&) {
                                             guide.remove();
                                             return Ran::Done;
                                         },
                                         [&guide] {
                                             return guide.hasPicture() ? QString()
                                                                       : QStringLiteral("There is no guide.");
                                         }});
    instant("create.regions", [&tools] { tools.takeRegions(); });
    const auto regionsFirst = [&tools] {
        return tools.regions() ? QString() : QStringLiteral("Take Regions first.");
    };
    const auto boxFirst = [&regions, regionsFirst] {
        const QString why = regionsFirst();
        return !why.isEmpty() || regions.selected() >= 0 ? why : QStringLiteral("Select a box first.");
    };
    commands.give("create.regionlayout", {[&regions](const QString& name) {
                                              return regions.setLayout(name) ? Ran::Done : Ran::Failed;
                                          },
                                          regionsFirst});
    commands.give("create.regionselect", {[&regions](const QString& number) {
                                              return regions.select(number) ? Ran::Done : Ran::Failed;
                                          },
                                          regionsFirst});
    commands.give("create.regiontext", {{}, boxFirst});
    commands.give("create.regionremove", {[&regions](const QString&) {
                                              regions.removeSelected();
                                              return Ran::Done;
                                          },
                                          boxFirst});
    // With any tool in hand: the chip that says how many there are.
    commands.give("create.regionsclear", {[&regions](const QString&) {
                                              regions.clear();
                                              return Ran::Done;
                                          },
                                          [&regions] {
                                              return regions.count() > 0 ? QString()
                                                                         : QStringLiteral("There is no region.");
                                          }});
    const auto paintFirst = [&tools] { return tools.paint() ? QString() : QStringLiteral("Take Paint first."); };
    const auto ofPaint    = [&commands, paintFirst](std::string_view id, std::function<void()> act) {
        commands.give(id, {[act = std::move(act)](const QString&) {
                               act();
                               return Ran::Done;
                           },
                           paintFirst});
    };
    ofPaint("create.brush", [&tools] { tools.setErases(false); });
    ofPaint("create.erase", [&tools] { tools.setErases(true); });
    ofPaint("create.smallerbrush", [&tools] { tools.stepBrush(-1); });
    ofPaint("create.largerbrush", [&tools] { tools.stepBrush(1); });
    commands.give("create.brushsize", {{}, paintFirst});
    // Not behind the back of who looks at a result.
    const auto sourceFirst = [&tools] {
        return tools.redraws() && !tools.sourceShown() ? QStringLiteral("Show the source first.") : QString();
    };
    commands.give("create.undostroke", {[&tools](const QString&) {
                                            tools.undoStroke();
                                            return Ran::Done;
                                        },
                                        [&tools, paintFirst, sourceFirst] {
                                            if (const QString why = paintFirst(); !why.isEmpty()) return why;
                                            if (const QString why = sourceFirst(); !why.isEmpty()) return why;
                                            return tools.edit().mask().canUndo()
                                                       ? QString()
                                                       : QStringLiteral("No stroke to undo.");
                                        }});
    commands.give("create.clearpaint", {[&tools](const QString&) {
                                            tools.clearPaint();
                                            return Ran::Done;
                                        },
                                        [&tools, sourceFirst] {
                                            if (const QString why = sourceFirst(); !why.isEmpty()) return why;
                                            return tools.edit().painted() ? QString()
                                                                          : QStringLiteral("Nothing is painted.");
                                        }});
    commands.give("create.fill", {[&tools](const QString& name) {
                                      return tools.setFill(name) ? Ran::Done : Ran::Failed;
                                  },
                                  paintFirst});
    commands.give("create.fillcolour", {{}, [&tools, paintFirst] {
                                            if (const QString why = paintFirst(); !why.isEmpty()) return why;
                                            return tools.fillIsColour()
                                                       ? QString()
                                                       : QStringLiteral("The painted area does not start from a colour.");
                                        }});
    commands.give("create.softedge", {[&tools](const QString& asked) {
                                          return tools.setSoftEdge(asked) ? Ran::Done : Ran::Failed;
                                      },
                                      paintFirst});
    commands.give("create.recolourcolour", {{}, paintFirst});
    // Not through runOf: it takes nothing of the card, so there is no question.
    commands.give("create.recolour", {[&jobs](const QString&) {
                                          return jobs.recolour("create.recolour") ? Ran::Started : Ran::Failed;
                                      },
                                      [&tools, &question, &jobs, answerFirst] {
                                          if (const QString held = jobs.cardHeld(); !held.isEmpty()) return held;
                                          if (question.open()) return answerFirst();
                                          return tools.edit().painted()
                                                     ? QString()
                                                     : QStringLiteral("Paint the area to recolour first.");
                                      }});
    // Pressed on the image it starts from already, it stops, as Keep does.
    commands.give("create.redraw", {[&tools](const QString&) {
                                        if (tools.sourceShown()) tools.stop();
                                        else tools.redraw();
                                        return Ran::Done;
                                    },
                                    [&tools] { return tools.sourceShown() ? QString() : tools.whyNotRedraw(); }});
    const auto redrawsNot = [&tools] {
        return tools.redraws() ? QString() : QStringLiteral("No image is being redrawn.");
    };
    commands.give("create.change", {{}, redrawsNot});
    commands.give("create.stopredraw", {[&tools](const QString&) {
                                            tools.stop();
                                            return Ran::Done;
                                        },
                                        redrawsNot});
    commands.give("create.source", {[&tools, &shown](const QString&) {
                                        const std::string file = tools.edit().source();
                                        shown.change([&file](create::ImageStrip& strip) { strip.showOther(file); });
                                        return Ran::Done;
                                    },
                                    redrawsNot});
    commands.give("create.show", {[&shown, &tools](const QString& file) {
                                      bool there = false;
                                      shown.change([&](create::ImageStrip& strip) {
                                          there = strip.pick(file.toStdString());
                                      });
                                      if (there) tools.lookAtImage();
                                      return there ? Ran::Done : Ran::Failed;
                                  },
                                  {}});
    commands.give("create.watch", {[&shown, &tools](const QString&) {
                                       shown.change([](create::ImageStrip& strip) { strip.watch(); });
                                       tools.lookAtImage();
                                       return Ran::Done;
                                   },
                                   [&shown] {
                                       return shown.running() ? QString() : QStringLiteral("Nothing is running.");
                                   }});
    commands.give("create.dontrun", {[&question](const QString&) {
                                         question.close();
                                         return Ran::Done;
                                     },
                                     [&question] {
                                         return question.open() ? QString() : QStringLiteral("Nothing was asked.");
                                     }});
    commands.give("create.count",
                  {[&run](const QString& count) { return run.setImages(count) ? Ran::Done : Ran::Failed; },
                   [&run] { return run.imagesFixed(); }});
    commands.give("create.sheet", {[&run](const QString&) {
                                       run.setSheet(!run.sheet());
                                       return Ran::Done;
                                   },
                                   [&run] {
                                       if (run.seedLocked()) return run.imagesFixed();
                                       return run.images() > 1 ? QString()
                                                               : QStringLiteral("One image has no sheet.");
                                   }});
    commands.give("create.cancel", {[&jobs](const QString&) {
                                        jobs.cancel();
                                        return Ran::Done;
                                    },
                                    [&jobs] {
                                        if (!jobs.busy()) return QStringLiteral("Nothing is running.");
                                        return jobs.stopping() ? QStringLiteral("It is stopping.") : QString();
                                    }});
    commands.give("create.model",
                  {[&model](const QString& id) { return model.select(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("create.addlora", {[&loras](const QString& file) { return loras.add(file) ? Ran::Done : Ran::Failed; },
                                     [&loras] { return loras.whyNot(); }});
    commands.give("create.droplora",
                  {[&loras](const QString& file) { return loras.drop(file) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("create.lorastrength", {[&loras](const QString& asked) {
                                              return loras.setStrengthAsked(asked) ? Ran::Done : Ran::Failed;
                                          },
                                          {}});
    commands.give("create.addword",
                  {[&draft](const QString& word) { return draft.addWord(word) ? Ran::Done : Ran::Failed; }, {}});
    instant("create.simple", [&draft] { draft.setBlocks(false); });
    instant("create.blocks", [&draft] { draft.setBlocks(true); });
    instant("create.keepout", [&draft] { draft.setNegativeOpen(!draft.negativeOpen()); });
    // A field of the other form is not on screen: who wants to type there
    // changes the form first.
    commands.give("create.prompt", {{}, [&draft] {
                                        return draft.blocks() ? QStringLiteral("The prompt is in blocks.") : QString();
                                    }});
    for (const char* name : prompt_blocks::kNames)
        commands.give(std::string("create.") + name,
                      {{}, [&draft] {
                           return draft.blocks() ? QString() : QStringLiteral("The prompt is in one text.");
                       }});
    commands.give("create.size", {[&run](const QString& name) { return run.setSize(name) ? Ran::Done : Ran::Failed; },
                                  [&run] { return run.sizeFixed(); }});
    instant("create.tune", [&run] { run.setTuneOpen(!run.tuneOpen()); });
    // A file's path (a drop's too: ShownImage::fileOf), or a URL when what
    // was dropped is not a file.
    commands.give("create.image", {[&shown](const QString& file) {
                                       const QUrl url(file);
                                       const bool isUrl = url.isValid() && url.scheme().size() > 1;
                                       return shown.drop(isUrl ? url : QUrl::fromLocalFile(file)) ? Ran::Done
                                                                                                  : Ran::Failed;
                                   },
                                   {}});
    instant("nav.create", [&shell] { shell.show(Shell::Create); });
    instant("nav.train", [&shell] { shell.show(Shell::Train); });
    // All of it, on the image looked at last.
    instant("nav.library", [&shell, &libraryView, &trash, &pair] {
        libraryView.close();
        trash.setOpen(false);
        pair.close();
        shell.show(Shell::Library);
    });
    instant("nav.models", [&shell] { shell.show(Shell::Models); });
    instant("nav.settings", [&shell] { shell.show(Shell::Settings); });
    instant("nav.assistant", [&shell] { shell.setAssistantOpen(!shell.assistantOpen()); });
    commands.give("settings.choose",
                  {[&settings](const QString& id) { return settings.choose(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("settings.open",
                  {[&settings](const QString& id) { return settings.open(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("settings.python", {[&settings](const QString&) {
                                          return settings.pythonButton(true) ? Ran::Done : Ran::Failed;
                                      },
                                      [&settings, &training, &importer] {
                                          if (training.running()) return QStringLiteral("A training is running.");
                                          // An import takes the packages only at its Python step:
                                          // refused from its start (QA pass 44). Cancel stays.
                                          if (importer.running() && !settings.pythonRunning())
                                              return QStringLiteral("An import is running.");
                                          return settings.whyNotPython(true);
                                      }});
    commands.give("settings.pythonother", {[&settings](const QString&) {
                                               return settings.pythonButton(false) ? Ran::Done : Ran::Failed;
                                           },
                                           [&settings, &training, &importer] {
                                               if (training.running()) return QStringLiteral("A training is running.");
                                               if (importer.running() && !settings.pythonRunning())
                                                   return QStringLiteral("An import is running.");
                                               return settings.whyNotPython(false);
                                           }});
    QObject::connect(&settings, &SettingsPage::pythonChanged, &commands, &Commands::refresh);
    commands.give("models.tab",
                  {[&models](const QString& id) { return models.showTab(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("models.use",
                  {[&models](const QString& id) { return models.use(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("models.forget",
                  {[&models](const QString& id) { return models.forget(id) ? Ran::Done : Ran::Failed; }, {}});
    commands.give("models.open",
                  {[&models](const QString& folder) { return models.open(folder) ? Ran::Done : Ran::Failed; }, {}});
    instant("models.import", [&importer] { importer.setOpen(true); });
    instant("import.back", [&importer] { importer.setOpen(false); });
    commands.give("import.choose", {[&importer](const QString&) { return importer.choose() ? Ran::Done : Ran::Failed; },
                                    [&importer] {
                                        return importer.running() ? QStringLiteral("An import is running.") : QString();
                                    }});
    commands.give("import.start", {[&importer](const QString&) { return importer.start() ? Ran::Done : Ran::Failed; },
                                   [&importer, &training] {
                                       if (training.running()) return QStringLiteral("A training is running.");
                                       return importer.whyNotStart();
                                   }});
    commands.give("import.cancel",
                  {[&importer](const QString&) { return importer.cancel() ? Ran::Done : Ran::Failed; },
                   [&importer] { return importer.whyNotCancel(); }});
    commands.give("import.use", {[&importer](const QString&) { return importer.use() ? Ran::Done : Ran::Failed; },
                                 [&importer] {
                                     return importer.done() && !importer.controlNet()
                                                ? QString()
                                                : QStringLiteral("No model was imported.");
                                 }});
    commands.give("import.log", {[&importer](const QString&) { return importer.openLog() ? Ran::Done : Ran::Failed; },
                                 [&importer] {
                                     return importer.logPath().isEmpty() ? QStringLiteral("No log to open.")
                                                                         : QString();
                                 }});
    QObject::connect(&importer, &ImportPage::changed, &commands, &Commands::refresh);
    commands.give("train.dataset", {[&dataset](const QString& folder) {
                                        return dataset.openFolder(folder) ? Ran::Done : Ran::Failed;
                                    },
                                    {}});
    instant("train.openfolder", [&dataset] { dataset.chooseFolder(); });
    commands.give("train.newdataset", {[&dataset](const QString& name) {
                                           return dataset.newDataset(name) ? Ran::Done : Ran::Failed;
                                       },
                                       {}});
    commands.give("train.showfolder",
                  {[&dataset](const QString&) { return dataset.showFolder() ? Ran::Done : Ran::Failed; },
                   [&dataset] { return dataset.whyNotOpen(); }});
    commands.give("train.add", {[&dataset](const QString&) { return dataset.chooseFiles() ? Ran::Done : Ran::Failed; },
                                [&dataset] { return dataset.whyNotOpen(); }});
    commands.give("train.addfiles",
                  {[&dataset](const QString& paths) { return dataset.addFiles(paths) ? Ran::Done : Ran::Failed; },
                   [&dataset] { return dataset.whyNotOpen(); }});
    commands.give("train.leaveout", {[&dataset](const QString& name) {
                                         return dataset.switchLeftOut(name) ? Ran::Done : Ran::Failed;
                                     },
                                     [&dataset] { return dataset.whyNotOpen(); }});
    QObject::connect(&dataset, &DatasetImages::changed, &commands, &Commands::refresh);
    commands.give("train.images", {[&dataset, &captions](const QString&) {
                                       if (!captions.leave()) return Ran::Failed;
                                       dataset.setStep(DatasetImages::Images);
                                       return Ran::Done;
                                   },
                                   [&dataset] { return dataset.whyNotOpen(); }});
    commands.give("train.captions",
                  {[&captions](const QString&) { return captions.showFirst() ? Ran::Done : Ran::Failed; },
                   [&dataset] {
                       if (const QString why = dataset.whyNotOpen(); !why.isEmpty()) return why;
                       return dataset.count() > 0 ? QString() : QStringLiteral("The dataset has no image yet.");
                   }});
    commands.give("train.caption",
                  {[&captions](const QString& name) { return captions.show(name) ? Ran::Done : Ran::Failed; },
                   [&dataset] { return dataset.whyNotOpen(); }});
    commands.give("train.captiontext", {{}, [&captions] { return captions.whyNotMove(); }});
    commands.give("train.previous", {[&captions](const QString&) { return captions.previous() ? Ran::Done : Ran::Failed; },
                                     [&captions] {
                                         if (const QString why = captions.whyNotMove(); !why.isEmpty()) return why;
                                         return captions.hasPrevious() ? QString() : QStringLiteral("It is the first image.");
                                     }});
    commands.give("train.next", {[&captions](const QString&) { return captions.next() ? Ran::Done : Ran::Failed; },
                                 [&captions] {
                                     if (const QString why = captions.whyNotMove(); !why.isEmpty()) return why;
                                     return captions.hasNext() ? QString() : QStringLiteral("It is the last image.");
                                 }});
    commands.give("train.nextwithout",
                  {[&captions](const QString&) { return captions.nextWithout() ? Ran::Done : Ran::Failed; },
                   [&captions] {
                       if (const QString why = captions.whyNotMove(); !why.isEmpty()) return why;
                       return captions.hasNextWithout() ? QString() : QStringLiteral("Every other image has a caption.");
                   }});
    commands.give("train.fromprompt",
                  {[&captions](const QString&) { return captions.fromPrompt() ? Ran::Done : Ran::Failed; },
                   [&captions] {
                       if (const QString why = captions.whyNotMove(); !why.isEmpty()) return why;
                       return captions.offersPrompt() ? QString() : QStringLiteral("The image records no prompt.");
                   }});
    QObject::connect(&captions, &CaptionPage::changed, &commands, &Commands::refresh);
    commands.give("train.train", {[&dataset, &captions](const QString&) {
                                      if (!captions.leave()) return Ran::Failed;
                                      dataset.setStep(DatasetImages::Train);
                                      return Ran::Done;
                                  },
                                  [&dataset] { return dataset.whyNotOpen(); }});
    const auto fields = [&training] { return training.whyNotFields(); };
    commands.give("train.name", {{}, fields});
    commands.give("train.trigger", {{}, fields});
    commands.give("train.length", {{}, fields});
    commands.give("train.learns",
                  {[&training](const QString& kind) { return training.setLearns(kind) ? Ran::Done : Ran::Failed; },
                   fields});
    commands.give("train.model",
                  {[&training](const QString& id) { return training.setModel(id) ? Ran::Done : Ran::Failed; }, fields});
    commands.give("train.checkpoint",
                  {[&training](const QString&) { return training.chooseCheckpoint() ? Ran::Done : Ran::Failed; },
                   [&training, fields] {
                       if (const QString why = fields(); !why.isEmpty()) return why;
                       return training.model() >= 0 ? QString() : QStringLiteral("Import an SDXL model first.");
                   }});
    commands.give("train.check", {[&training](const QString&) {
                                      training.checkAgain();
                                      return Ran::Done;
                                  },
                                  fields});
    commands.give("train.start",
                  {[&training](const QString&) { return training.start() ? Ran::Done : Ran::Failed; },
                   [&training] { return training.whyNotStart(); }});
    commands.give("train.stop", {[&training](const QString&) { return training.stop() ? Ran::Done : Ran::Failed; },
                                 [&training] { return training.whyNotStop(); }});
    commands.give("train.removefiles", {[&training](const QString& name) {
                                            return training.remove(name, train::RunRemoval::FilesOnly) ? Ran::Done
                                                                                                       : Ran::Failed;
                                        },
                                        [&training] { return training.whyNotRemove(); }});
    commands.give("train.delete", {[&training](const QString& name) {
                                       return training.remove(name, train::RunRemoval::Everything) ? Ran::Done
                                                                                                   : Ran::Failed;
                                   },
                                   [&training] { return training.whyNotRemove(); }});
    commands.give("train.sheetafter",
                  {[&pick](const QString& on) { return pick.setSheetAfter(on) ? Ran::Done : Ran::Failed; }, {}});
    const auto pickOffered = [&dataset, &pick] {
        if (const QString why = dataset.whyNotOpen(); !why.isEmpty()) return why;
        return pick.offered() ? QString() : QStringLiteral("No training of this dataset has files yet.");
    };
    commands.give("train.pick", {[&dataset, &captions](const QString&) {
                                     if (!captions.leave()) return Ran::Failed;
                                     dataset.setStep(DatasetImages::Pick);
                                     return Ran::Done;
                                 },
                                 pickOffered});
    commands.give("train.pickrun", {[&captions, &pick](const QString& name) {
                                        if (!captions.leave()) return Ran::Failed;
                                        return pick.choose(name) ? Ran::Done : Ran::Failed;
                                    },
                                    pickOffered});
    commands.give("train.sheetprompt", {{}, pickOffered});
    commands.give("train.sheetseed", {{}, pickOffered});
    commands.give("train.makesheet", {[&pick](const QString&) { return pick.make() ? Ran::Done : Ran::Failed; },
                                      [&pick] { return pick.whyNotMake(); }});
    commands.give("train.stopsheet", {[&pick](const QString&) { return pick.stopSheet() ? Ran::Done : Ran::Failed; },
                                      [&pick] { return pick.whyNotStop(); }});
    commands.give("train.pickimage",
                  {[&pick](const QString& index) { return pick.pick(index) ? Ran::Done : Ran::Failed; }, pickOffered});
    commands.give("train.use", {[&pick](const QString&) { return pick.use() ? Ran::Done : Ran::Failed; },
                                [&pick] { return pick.whyNotUse(); }});
    commands.give("train.undouse", {[&pick](const QString&) { return pick.undoUse() ? Ran::Done : Ran::Failed; },
                                    [&pick] { return pick.whyNotUndo(); }});
    commands.give("train.tryit", {[&pick](const QString&) { return pick.tryIt() ? Ran::Done : Ran::Failed; },
                                  [&pick] { return pick.whyNotTry(); }});
    for (const auto signal : {&PickPage::changed, &PickPage::sheetChanged})
        QObject::connect(&pick, signal, &commands, &Commands::refresh);
    for (const auto signal : {&TrainPage::formChanged, &TrainPage::checksChanged, &TrainPage::runChanged})
        QObject::connect(&training, signal, &commands, &Commands::refresh);
    QObject::connect(&jobs, &JobQueue::changed, &commands, &Commands::refresh);
    QObject::connect(&dataset, &DatasetImages::stepChanged, &commands, &Commands::refresh);
    commands.give("library.todataset", {[&dataset](const QString& folder) {
                                            return dataset.addSelected(folder) ? Ran::Done : Ran::Failed;
                                        },
                                        [&library] {
                                            return library.selected() > 0 ? QString()
                                                                          : QStringLiteral("Select images first.");
                                        }});
    commands.give("library.todatasetchoose", {[&dataset](const QString&) {
                                                  return dataset.addSelected({}) ? Ran::Done : Ran::Failed;
                                              },
                                              [&library] {
                                                  return library.selected() > 0
                                                             ? QString()
                                                             : QStringLiteral("Select images first.");
                                              }});
    instant("assistant.hide", [&shell] { shell.setAssistantOpen(false); });
    instant("frame.activity", [&activity] { activity.setOpen(!activity.open()); });
    instant("activity.close", [&activity] { activity.setOpen(false); });
    commands.give("activity.remove", {[&jobs](const QString& id) {
                                          return jobs.removeWaiting(id.toInt()) ? Ran::Done : Ran::Failed;
                                      },
                                      {}});
    commands.give("activity.clear", {[&jobs](const QString&) {
                                         jobs.clearWaiting();
                                         return Ran::Done;
                                     },
                                     [&jobs] {
                                         return jobs.waiting() > 0 ? QString() : QStringLiteral("Nothing is waiting.");
                                     }});
    instant("frame.search", [&palette] { palette.setOpen(true); });
    instant("search.close", [&palette] { palette.setOpen(false); });
    instant(engine::kRetryCommand, [&engineWatch] { engineWatch.retry(); });
    commands.give("notice.close", {[&notices](const QString& id) {
                                       notices.close(id.toInt());
                                       return Ran::Done;
                                   },
                                   {}});
    // What a command is offered on: the job, a prompt that says something, a
    // model that takes other sizes than its own, a LoRA left to add, the
    // question of a card in use.
    QObject::connect(&question, &CardQuestion::changed, &commands, &Commands::refresh);
    QObject::connect(&jobs, &JobQueue::changed, &commands, &Commands::refresh);
    QObject::connect(&draft, &PromptDraft::saysNothingChanged, &commands, &Commands::refresh);
    QObject::connect(&draft, &PromptDraft::formChanged, &commands, &Commands::refresh);
    QObject::connect(&run, &RunSettings::changed, &commands, &Commands::refresh);
    QObject::connect(&loras, &LoraChoice::listChanged, &commands, &Commands::refresh);
    QObject::connect(&upscale, &UpscaleChoice::changed, &commands, &Commands::refresh);
    QObject::connect(&tools, &ImageTools::changed, &commands, &Commands::refresh);
    QObject::connect(&guide, &Guide::changed, &commands, &Commands::refresh);
    QObject::connect(&libraryView, &LibraryView::changed, &commands, &Commands::refresh);
    QObject::connect(&regions, &RegionBoxes::changed, &commands, &Commands::refresh);
    QObject::connect(&commands, &Commands::changed, &palette, &Palette::refresh);
    QObject::connect(&actions, &ImageActions::changed, &commands, &Commands::refresh);
    QObject::connect(&jobs, &JobQueue::ended, &commands,
                     [&commands](const QString& id, bool done) { commands.jobEnded(id.toStdString(), done); });
    QObject::connect(&jobs, &JobQueue::dropped, &commands,
                     [&commands](const QString& id) { commands.jobEnded(id.toStdString(), false); });
    commands.complete();
}

int runWindow(char* program, const RunOptions& options, sd::Pipeline& pipeline) {
#if defined(__linux__)
    // Without a display Qt ends the process itself (an abort, which the crash
    // handler would log as a crash): said here in its place. QT_QPA_PLATFORM
    // names another way to draw (offscreen), which needs none.
    if (qEnvironmentVariableIsEmpty("DISPLAY") && qEnvironmentVariableIsEmpty("WAYLAND_DISPLAY")
        && qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        Logger::error("Window: no display to open it on (DISPLAY and WAYLAND_DISPLAY are not set). "
                      "The commands need none: image_generator help");
        return 1;
    }
#endif
    QElapsedTimer sinceStart;
    sinceStart.start();
    qInstallMessageHandler(qtMessageToLog);

    // Qt is given the program's name alone: the command line is the app's
    // (headless/CommandLine.hpp), and Qt reads none of its own flags from it.
    int   argc   = 1;
    char* argv[] = {program, nullptr};
    QGuiApplication app(argc, argv);
    QGuiApplication::setApplicationName("ImageGenerator");
    QGuiApplication::setApplicationDisplayName("Image Generator");

    Logger::info(std::string("Window: Qt ") + qVersion() + " (built against " + QT_VERSION_STR + "), "
                 + QSysInfo::prettyProductName().toStdString() + ", platform plugin "
                 + QGuiApplication::platformName().toStdString());
    const auto folder = [](QLibraryInfo::LibraryPath which) {
        return QDir::toNativeSeparators(QLibraryInfo::path(which)).toStdString();
    };
    Logger::info("Window: plugins read from " + folder(QLibraryInfo::PluginsPath) + ", QML modules from "
                 + folder(QLibraryInfo::QmlImportsPath));
    loadTextFont();

    // The objects the pages read, made before the engine and gone after it:
    // a page never outlives what it is bound to. The job queue asks the
    // prompt through a function, so that neither object knows the other.
    Session       session(pipeline);
    AssistantHand hand;
    Notices       notices;
    Shell         shell;
    GpuMeter      gpuMeter;
    PromptDraft   draft(session);
    const auto    raise = [&notices](notice::Kind kind, const std::string& title, const std::string& text) {
        notices.post(kind, title, text);
    };
    ModelChoice   model(session, raise);
    RunSettings   run(session);
    LoraChoice    loras(session);
    QObject::connect(&model, &ModelChoice::changed, &run, &RunSettings::readModel);
    QObject::connect(&model, &ModelChoice::changed, &loras, &LoraChoice::readModel);
    QObject::connect(&model, &ModelChoice::changed, &draft, &PromptDraft::readModel);
    DiskWatch     disk(session);
    QObject::connect(&disk, &DiskWatch::modelsChanged, &model, &ModelChoice::readAgain);
    QObject::connect(&disk, &DiskWatch::lorasChanged, &loras, [&disk, &loras] { loras.refill(disk.loras()); });
    // A field behind a fold is in sight before the assistant types there.
    QObject::connect(&hand, &AssistantHand::controlChanged, &run, [&hand, &run, &draft] {
        if (hand.control() == QLatin1String("create.negative")) draft.setNegativeOpen(true);
        if (hand.control() == QLatin1String("create.steps") || hand.control() == QLatin1String("create.guidance")
            || hand.control() == QLatin1String("create.seed"))
            run.setTuneOpen(true);
    });
    ShownImage    shown(raise);
    ImageTools    tools(session, shown, raise);
    QObject::connect(&model, &ModelChoice::changed, &tools, &ImageTools::readModel);
    // A redraw has the size of its source, and no pass that sharpens.
    QObject::connect(&tools, &ImageTools::changed, &run, [&tools, &run] {
        run.setSource(tools.redraws() ? std::optional(tools.edit().sourceSize()) : std::nullopt,
                      tools.edit().extend());
    });
    Guide         guide(session, raise);
    QObject::connect(&model, &ModelChoice::changed, &guide, &Guide::readModel);
    QObject::connect(&disk, &DiskWatch::controlNetsChanged, &guide,
                     [&disk, &guide] { guide.refill(disk.controlNets()); });
    QObject::connect(&disk, &DiskWatch::detectorsChanged, &guide,
                     [&disk, &guide] { guide.refillDetectors(disk.detectors()); });
    QObject::connect(&tools, &ImageTools::changed, &guide, [&tools, &guide] { guide.setInHand(tools.guide()); });
    // Its ControlNets are gone, with the model or from the folder.
    QObject::connect(&guide, &Guide::changed, &tools, [&tools, &guide] {
        if (tools.guide() && !guide.installed()) tools.putDown();
    });
    // The preview has the size of the run.
    const auto guideRun = [&run, &guide] {
        const create::Run now = run.run();
        guide.setRun(now.size, now.steps);
    };
    QObject::connect(&run, &RunSettings::changed, &guide, guideRun);
    guideRun();
    RegionBoxes   regions;
    const auto guided = [&run, &regions] { regions.setGuided(run.guidance() != 1.0); };
    QObject::connect(&run, &RunSettings::changed, &regions, guided);
    guided();
    // The weight of the prompt over the regions of an opened image goes with them.
    QObject::connect(&regions, &RegionBoxes::changed, &run, [&run, &regions] {
        if (regions.count() == 0) run.dropGiven(QStringLiteral("regions"));
    });
    JobQueue      jobs(session,
                       {[&draft] { return draft.prompt(); }, [&run] { return run.run(); },
                        [&loras] { return loras.forRun(); }, [&gpuMeter] { return gpuMeter.cardMb(); },
                        [&tools]() -> const edit::Session& { return tools.edit(); },
                        [&guide]() -> const controlnet::CardState& { return guide.card(); },
                        [&regions] { return regions.boxes().all(); }},
                       raise,
                       {[&shown, &tools](bool asked, const std::string& source) {
                            shown.change([asked, &source](create::ImageStrip& strip) {
                                if (asked) strip.runStarted(source);
                                else strip.nextStarted(source);
                            });
                            // Not for one that waited: another guide may be
                            // in the making by then.
                            if (asked) tools.lookAtImage();
                        },
                        [&shown](const std::string& file) {
                            shown.change([&file](create::ImageStrip& strip) { strip.wrote(file); });
                        },
                        [&shown](const std::string& left) {
                            shown.change([&left](create::ImageStrip& strip) { strip.runEnded(left); });
                        }},
                       options.seed);
    QObject::connect(&jobs, &JobQueue::changed, &guide, [&jobs, &guide] { guide.setBusy(jobs.busy()); });
    UpscaleChoice upscale(session);
    FavouriteImages favourites(session, notices);
    ImageActions  actions(session, shown, notices, favourites, [&loras] { return loras.files(); },
                          [&disk] { return disk.detectors(); }, [&upscale] { return upscale.upscaler(); },
                          [&gpuMeter] { return gpuMeter.cardMb(); });
    QObject::connect(&disk, &DiskWatch::detectorsChanged, &actions, &ImageActions::changed);
    // What an image can be given goes by the models and the files too.
    QObject::connect(&upscale, &UpscaleChoice::changed, &actions, &ImageActions::changed);
    QObject::connect(&model, &ModelChoice::changed, &actions, &ImageActions::changed);
    QObject::connect(&loras, &LoraChoice::listChanged, &actions, &ImageActions::changed);
    QObject::connect(&disk, &DiskWatch::upscalersChanged, &upscale,
                     [&disk, &upscale] { upscale.refill(disk.upscalers()); });
    // Whether there is a model at all is what Generate is offered on.
    QObject::connect(&model, &ModelChoice::changed, &jobs, &JobQueue::changed);
    LibraryImages library(session, favourites);
    LibraryView   libraryView(session, library, favourites);
    TrashImages   trash(session);
    CompareImages pair(session, library, favourites);
    // One opened large from another screen, or by the search, is what is shown.
    QObject::connect(&libraryView, &LibraryView::largeSwitched, &pair, [&libraryView, &pair] {
        if (libraryView.large()) pair.close();
    });
    // Another folder, or an image deleted or restored by another program.
    QObject::connect(&library, &LibraryImages::folderRead, &trash, &TrashImages::readAgain);
    QObject::connect(&shell, &Shell::screenChanged, &library,
                     [&shell, &library] { library.setShown(shell.screen() == Shell::Library); });
    DatasetImages dataset(
        session,
        [&notices](notice::Kind kind, const std::string& title, const std::string& text,
                   const notice::Action& action) { notices.post(kind, title, text, action); },
        [&library] { return library.selectedFiles(); });
    QObject::connect(&shell, &Shell::screenChanged, &dataset,
                     [&shell, &dataset] { dataset.setShown(shell.screen() == Shell::Train); });
    // Files added to its folder by hand are seen when the window comes back.
    QObject::connect(&app, &QGuiApplication::applicationStateChanged, &dataset, [&dataset](Qt::ApplicationState state) {
        if (state == Qt::ApplicationActive) dataset.readAgain();
    });
    CaptionPage   captions(session, dataset, raise);
    // Leaving Train writes the caption being written; the image stays shown.
    QObject::connect(&shell, &Shell::screenChanged, &captions, [&shell, &captions] {
        if (shell.screen() != Shell::Train) captions.write();
    });
    QObject::connect(&app, &QCoreApplication::aboutToQuit, &captions, [&captions] { captions.write(); });
    CardQuestion  question(pipeline, options.busyCard);
    EngineWatch   engineWatch(
        pipeline, [&notices](notice::Kind kind, const std::string& title, const std::string& text,
                             const notice::Action& action) { notices.post(kind, title, text, action); });
    Activity      activity(notices, jobs, engineWatch);
    SettingsPage  settings(session, raise, [&gpuMeter] { return gpuMeter.reading(); },
                           [&activity](const QString& title, const QString& note) { activity.setTask(title, note); });
    QObject::connect(&shell, &Shell::screenChanged, &settings,
                     [&shell, &settings] { settings.setShown(shell.screen() == Shell::Settings); });
    QObject::connect(&gpuMeter, &GpuMeter::changed, &settings, &SettingsPage::readCard);
    ModelsPage    models(session, disk, model, loras, upscale, raise, [&shell] { shell.show(Shell::Create); });
    QObject::connect(&shell, &Shell::screenChanged, &models,
                     [&shell, &models] { models.setShown(shell.screen() == Shell::Models); });
    QObject::connect(&models, &ModelsPage::modelsWritten, &model, &ModelChoice::readAgain);
    ImportPage    importer(
        session, pipeline, raise,
        [&activity](const QString& title, const QString& note, const QString& cancel) {
            activity.setTask(title, note, cancel);
        },
        // The list's file and the guides' folder: read now, the watch would in a second.
        [&model, &disk, &engineWatch] {
            model.readAgain();
            disk.lookNow();
            engineWatch.start();   // the first model of the list: its engine from now on
        },
        [&model, &shell](const std::string& id) {
            if (!model.select(QString::fromStdString(id))) return false;
            shell.show(Shell::Create);
            return true;
        });
    TrainPage     training(
        session, pipeline, dataset, jobs, raise,
        [&activity](const QString& title, const QString& note, const QString& cancel) {
            activity.setTask(title, note, cancel);
        },
        // The import and a change of the Python packages use what the training
        // uses, and Activity's one place for a task of the frame.
        [&importer, &settings] {
            if (importer.running()) return QStringLiteral("An import is running.");
            if (settings.pythonRunning()) return QStringLiteral("The Python packages are being changed.");
            return QString();
        },
        // A LoRA written or removed: the list read now, the watch would in a second.
        [&disk] { disk.lookNow(); });
    // While a training runs the card is its own: every job is refused.
    jobs.setCardHolder([&training] { return training.cardHolder(); });
    const auto trainingShown = [&shell, &dataset, &training] {
        training.setShown(shell.screen() == Shell::Train && dataset.step() == DatasetImages::Train);
    };
    QObject::connect(&shell, &Shell::screenChanged, &training, trainingShown);
    QObject::connect(&dataset, &DatasetImages::stepChanged, &training, trainingShown);
    PickPage      pick(
        session, pipeline, dataset, training, jobs,
        [&notices](notice::Kind kind, const std::string& title, const std::string& text,
                   const notice::Action& action) { notices.post(kind, title, text, action); },
        // What Create holds that the images of a sheet take (EpochSheet's sheetParams).
        [&session, &run, &draft](const std::string& modelId) {
            const create::Run now = run.run();
            train::SheetBasis basis;
            basis.panel.numSteps      = now.steps;
            basis.panel.guidanceScale = now.guidance;
            basis.panel.width         = now.size.w;
            basis.panel.height        = now.size.h;
            if (now.given.sampling) {
                basis.panel.sampler  = now.given.sampling->sampler;
                basis.panel.schedule = now.given.sampling->schedule;
            }
            basis.panel.negativeGuidanceScale = now.given.negativeGuidance;
            basis.panel.cfgRescale            = now.given.rescale;
            if (const models::Entry* selected = session.models.current()) {
                basis.sameModel   = selected->id == modelId;
                basis.panelSdxl   = selected->type == ModelType::SDXL;
                basis.screenModel = selected->displayName;
            }
            const AppConfig& config = session.settings.get();
            basis.defaults       = config.modelDefaults(modelId);
            basis.globalSteps    = config.defaultNumSteps;
            basis.globalGuidance = config.defaultGuidanceScale;
            basis.negative       = draft.negative();
            return basis;
        },
        // Try it: Create on its model, the LoRA ticked, its word in the prompt.
        [&model, &loras, &draft, &shell, &notices](const std::string& modelId, const std::string& loraFile,
                                                   const std::string& trigger) {
            if (!model.select(QString::fromStdString(modelId))) return;
            const QString file = QString::fromStdString(std::filesystem::path(loraFile).filename().string());
            const std::vector<std::string> files = loras.files();
            const bool listed = std::any_of(files.begin(), files.end(), [&file](const std::string& f) {
                return QString::fromStdString(std::filesystem::path(f).filename().string()) == file;
            });
            if (!listed)
                notices.post(notice::Kind::Error, "Not in the LoRA list yet",
                             file.toStdString() + " is not in the list yet: try again in a moment.", {});
            else
                loras.add(file);   // false: it is ticked already
            if (!trigger.empty()) draft.addWord(QString::fromStdString(trigger));
            shell.show(Shell::Create);
        },
        [&disk] { disk.lookNow(); });
    QObject::connect(&training, &TrainPage::trained, &pick, &PickPage::trained);
    // The trainings are read with the screen: the header offers Pick the best
    // by them, before the Train step is opened.
    QObject::connect(&shell, &Shell::screenChanged, &training, [&shell, &training] {
        if (shell.screen() == Shell::Train) training.refreshRuns();
    });
    const auto pickShown = [&shell, &dataset, &pick] {
        pick.setShown(shell.screen() == Shell::Train && dataset.step() == DatasetImages::Pick);
    };
    QObject::connect(&shell, &Shell::screenChanged, &pick, pickShown);
    QObject::connect(&dataset, &DatasetImages::stepChanged, &pick, pickShown);
    QObject::connect(&run, &RunSettings::changed, &pick, &PickPage::basisChanged);
    QObject::connect(&model, &ModelChoice::changed, &pick, &PickPage::basisChanged);
    // The search and the door name each other through functions: the search
    // is made first, and asks a door that is there by the time it is opened.
    Commands* door = nullptr;
    Palette   palette([&door](const QString& id) { return door ? door->whyNot(id.toStdString()) : QString(); },
                      [&door](const QString& id) {
                          if (door) door->ask(id, QString(), command::Origin::Palette);
                      });
    Commands      commands({[&hand](const QString& name, Commands::Then then) {
                                return hand.press(name, std::move(then));
                            },
                            [&hand](const QString& name, const QString& text, Commands::Then then) {
                                return hand.type(name, text, std::move(then));
                            },
                            [&shell](command::Screen screen) { return shell.screen() == screenOf(screen); },
                            [&shell](command::Screen screen) { shell.show(screenOf(screen)); },
                            [&palette] { return palette.open(); }});
    door = &commands;
    // The page of the design system has no action of the app: its commands
    // are given nothing, and its samples are controls without a command.
    if (!options.components)
        giveCommands(commands, shell, notices, shown, jobs, draft, model, loras, run, question, actions, tools, guide, regions,
                     upscale, library, libraryView, trash, pair, favourites, settings, models, importer, dataset, captions,
                     training, pick,
                     [&](const std::string& file) {
                         return openInCreate(file, {session, disk, draft, model, loras, run, guide, regions, tools,
                                                    shown, [&gpuMeter] { return gpuMeter.cardMb(); }, raise});
                     },
                     activity,
                     palette, engineWatch);
    if (!options.components) disk.start();
    // Another folder of a list: read now. Another image folder is read by the
    // Library when it is shown (LibraryImages::look).
    QObject::connect(&settings, &SettingsPage::folderChanged, &disk, [&disk](settings::Folder changed) {
        if (changed != settings::Folder::Images) disk.lookNow();
    });

    QQmlApplicationEngine engine;
    engine.addImageProvider(QLatin1String(LibraryThumbs::kName), new LibraryThumbs);   // the engine's from here
    // The objects of the whole frame, which any page names without being
    // handed them. Create's own are properties of its pages.
    lendToPages(engine, HandForPages::kName, &hand);
    lendToPages(engine, NoticesForPages::kName, &notices);
    lendToPages(engine, GpuMeterForPages::kName, &gpuMeter);
    lendToPages(engine, ActivityForPages::kName, &activity);
    lendToPages(engine, ShellForPages::kName, &shell);
    lendToPages(engine, CommandsForPages::kName, &commands);
    lendToPages(engine, PaletteForPages::kName, &palette);
    if (options.components) {
        // The page of the design system, which reads none of Create's objects.
        engine.loadFromModule("ImageGenerator", "Components");
    } else {
        engine.setInitialProperties({{"draft", QVariant::fromValue(&draft)},
                                     {"jobs", QVariant::fromValue(&jobs)},
                                     {"shown", QVariant::fromValue(&shown)},
                                     {"model", QVariant::fromValue(&model)},
                                     {"run", QVariant::fromValue(&run)},
                                     {"loras", QVariant::fromValue(&loras)},
                                     {"upscale", QVariant::fromValue(&upscale)},
                                     {"actions", QVariant::fromValue(&actions)},
                                     {"tools", QVariant::fromValue(&tools)},
                                     {"guide", QVariant::fromValue(&guide)},
                                     {"regions", QVariant::fromValue(&regions)},
                                     {"library", QVariant::fromValue(&library)},
                                     {"libraryView", QVariant::fromValue(&libraryView)},
                                     {"trash", QVariant::fromValue(&trash)},
                                     {"pair", QVariant::fromValue(&pair)},
                                     {"settings", QVariant::fromValue(&settings)},
                                     {"models", QVariant::fromValue(&models)},
                                     {"importer", QVariant::fromValue(&importer)},
                                     {"dataset", QVariant::fromValue(&dataset)},
                                     {"captions", QVariant::fromValue(&captions)},
                                     {"training", QVariant::fromValue(&training)},
                                     {"pick", QVariant::fromValue(&pick)},
                                     {"question", QVariant::fromValue(&question)}});
        engine.loadFromModule("ImageGenerator", "Main");
    }
    auto* page = engine.rootObjects().isEmpty() ? nullptr
                                                : qobject_cast<QQuickWindow*>(engine.rootObjects().constFirst());
    if (!page) {
        // Why is in the lines Qt logged just above.
        Logger::error("Window: the page could not be made");
        return 2;
    }

    bool firstFrame = false;
    QObject::connect(page, &QQuickWindow::frameSwapped, &app, [&] {
        if (firstFrame) return;
        firstFrame = true;
        Logger::info("Window: first frame after " + std::to_string(sinceStart.elapsed()) + " ms, drawn by "
                     + apiName(page->rendererInterface()->graphicsApi()) + ", " + std::to_string(page->width()) + "x"
                     + std::to_string(page->height()) + ", pixel ratio "
                     + QString::number(page->devicePixelRatio()).toStdString());
        // The window's libraries are loaded: a crash filter put in place of ours is said.
        crashtrace::ensureInstalled();
        // The image engine, once the window is seen: its few seconds are not
        // the first Generate's. Not without a model to run with it.
        if (!options.components && !session.models.list().empty()) engineWatch.start();
        if (options.crashAfterMs > 0)
            QTimer::singleShot(options.crashAfterMs, &app, [] {
                Logger::info("Window: crashing on purpose (--debug-crash-after)");
                int* volatile nowhere = nullptr;
                *nowhere = 1;
            });
        // The harness's flags ask the commands, as a drop and the assistant do.
        if (!options.dropped.empty()) commands.run("create.image", QString::fromStdString(options.dropped));
        for (const RunOptions::Typed& typed : options.typed)
            QTimer::singleShot(typed.afterMs, &commands, [&commands, &typed] {
                commands.typeByName(QString::fromStdString(typed.control), QString::fromStdString(typed.text));
            });
        if (!options.pressControl.empty())
            QTimer::singleShot(options.pressAfterMs, &commands, [&] {
                commands.pressByName(QString::fromStdString(options.pressControl));
            });
        if (options.shot.empty()) return;
        // A few frames later: the first one can be read back empty.
        QTimer::singleShot(400, page, [&] {
            const QImage  picture = page->grabWindow();
            const QString file    = QString::fromStdString(options.shot.string());
            if (picture.save(file))
                Logger::info("Window: picture " + std::to_string(picture.width()) + "x"
                             + std::to_string(picture.height()) + " saved to " + options.shot.string());
            else
                Logger::error("Window: the picture could not be saved to " + options.shot.string());
        });
    });
    if (options.exitAfterMs > 0) {
        QTimer::singleShot(options.exitAfterMs, &app, [&] {
            if (!firstFrame) Logger::error("Window: no frame was drawn before --debug-exit-after");
            QCoreApplication::exit(firstFrame ? 0 : 3);
        });
    }
    const int code = QGuiApplication::exec();
    Logger::info("Window: closed, exit code " + std::to_string(code));
    return code;
}

}  // namespace

int run(char* program, const RunOptions& options, sd::Pipeline& pipeline) {
    // Qt's event loop does not carry an exception across itself: one that
    // leaves a slot ends here, logged, and the model is still given back.
    try {
        return runWindow(program, options, pipeline);
    } catch (const std::exception& e) {
        Logger::error("Window: stopped by an error: " + std::string(e.what()));
    } catch (...) {
        Logger::error("Window: stopped by an unknown error");
    }
    return 1;
}

}  // namespace window
