#include "WindowMain.hpp"

#include "Activity.hpp"
#include "AssistantHand.hpp"
#include "FrameObject.hpp"
#include "GpuMeter.hpp"
#include "JobQueue.hpp"
#include "Notices.hpp"
#include "PromptDraft.hpp"
#include "ShownImage.hpp"
#include "Session.hpp"
#include "Shell.hpp"
#include "../managers/Logger.hpp"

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
#include <QVariant>

#include <exception>
#include <string>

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
    PromptDraft   draft;
    const auto    raise = [&notices](notice::Kind kind, const std::string& title, const std::string& text) {
        notices.post(kind, title, text);
    };
    ShownImage    shown(raise);
    JobQueue      jobs(session, [&draft] { return draft.prompt(); }, raise,
                       [&shown](const std::string& path) { shown.show(path); }, options.seed);
    Activity      activity(notices, jobs);

    QQmlApplicationEngine engine;
    // The objects of the whole frame, which any page names without being
    // handed them. Create's own are properties of its pages.
    lendToPages(engine, HandForPages::kName, &hand);
    lendToPages(engine, NoticesForPages::kName, &notices);
    lendToPages(engine, GpuMeterForPages::kName, &gpuMeter);
    lendToPages(engine, ActivityForPages::kName, &activity);
    lendToPages(engine, ShellForPages::kName, &shell);
    if (options.components) {
        // The page of the design system, which reads none of Create's objects.
        engine.loadFromModule("ImageGenerator", "Components");
    } else {
        engine.setInitialProperties({{"draft", QVariant::fromValue(&draft)},
                                     {"jobs", QVariant::fromValue(&jobs)},
                                     {"shown", QVariant::fromValue(&shown)}});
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
        if (!options.dropped.empty())
            shown.drop(QUrl::fromLocalFile(QString::fromStdString(options.dropped)));
        for (const RunOptions::Typed& typed : options.typed)
            QTimer::singleShot(typed.afterMs, &hand, [&hand, &typed] {
                hand.type(QString::fromStdString(typed.control), QString::fromStdString(typed.text));
            });
        if (!options.pressControl.empty())
            QTimer::singleShot(options.pressAfterMs, &hand, [&] {
                hand.press(QString::fromStdString(options.pressControl));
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
