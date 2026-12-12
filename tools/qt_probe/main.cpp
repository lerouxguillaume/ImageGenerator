// qt_probe: one Qt Quick window, and a log of what it took to show it.
//
//   qt_probe                         the window, until it is closed
//   qt_probe --shot FILE.png         saves the window's picture after its first frames
//   qt_probe --exit-after MS         closes by itself (a run nobody watches)
//
// qt_probe.log, beside the program, says the Qt version, the system, what
// draws the window (Direct3D 11, OpenGL, ...) and the time to the first frame:
// a run on Windows is read from there.
#include <QCoreApplication>
#include <QDateTime>
#include <QElapsedTimer>
#include <QFile>
#include <QGuiApplication>
#include <QImage>
#include <QLibraryInfo>
#include <QQmlApplicationEngine>
#include <QQuickWindow>
#include <QSGRendererInterface>
#include <QSysInfo>
#include <QTextStream>
#include <QTimer>

namespace {

QFile g_log;

void logLine(const QString& text) {
    if (!g_log.isOpen()) return;
    QTextStream(&g_log) << text << '\n';
    g_log.flush();
}

QString apiName(QSGRendererInterface::GraphicsApi api) {
    switch (api) {
        case QSGRendererInterface::Software:   return "software";
        case QSGRendererInterface::OpenGL:     return "OpenGL";
        case QSGRendererInterface::Direct3D11: return "Direct3D 11";
        case QSGRendererInterface::Direct3D12: return "Direct3D 12";
        case QSGRendererInterface::Vulkan:     return "Vulkan";
        case QSGRendererInterface::Metal:      return "Metal";
        default:                               return "other (" + QString::number(int(api)) + ")";
    }
}

QString valueAfter(const QStringList& args, const QString& flag) {
    const qsizetype at = args.indexOf(flag);
    return at >= 0 && at + 1 < args.size() ? args[at + 1] : QString();
}

}  // namespace

int main(int argc, char** argv) {
    QElapsedTimer sinceStart;
    sinceStart.start();
    QGuiApplication app(argc, argv);
    const QStringList args = app.arguments();
    const QString shot = valueAfter(args, "--shot");
    const int exitAfterMs = valueAfter(args, "--exit-after").toInt();

    g_log.setFileName(QCoreApplication::applicationDirPath() + "/qt_probe.log");
    // Without the log (a folder that cannot be written) the window still opens.
    if (!g_log.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text))
        qWarning("qt_probe.log cannot be written beside the program");
    logLine("qt_probe, " + QDateTime::currentDateTime().toString(Qt::ISODate));
    logLine(QString("Qt %1 (built against %2), %3, %4")
                .arg(qVersion(), QT_VERSION_STR, QSysInfo::prettyProductName(), QSysInfo::buildAbi()));
    logLine("platform plugin: " + QGuiApplication::platformName());
    logLine("plugins read from: " + QLibraryInfo::path(QLibraryInfo::PluginsPath));
    logLine("QML modules read from: " + QLibraryInfo::path(QLibraryInfo::QmlImportsPath));

    QQmlApplicationEngine engine;
    QObject::connect(&engine, &QQmlApplicationEngine::objectCreationFailed, &app, [] {
        logLine("FAILED: the QML page could not be made");
        QCoreApplication::exit(2);
    }, Qt::QueuedConnection);
    engine.loadFromModule("Probe", "Main");
    if (engine.rootObjects().isEmpty()) {
        logLine("FAILED: no window");
        return 2;
    }
    auto* window = qobject_cast<QQuickWindow*>(engine.rootObjects().constFirst());
    if (!window) {
        logLine("FAILED: the page is not a window");
        return 2;
    }

    bool firstFrame = false;
    QObject::connect(window, &QQuickWindow::frameSwapped, &app, [&] {
        if (firstFrame) return;
        firstFrame = true;
        logLine(QString("first frame after %1 ms, drawn by %2, window %3x%4, pixel ratio %5")
                    .arg(sinceStart.elapsed())
                    .arg(apiName(window->rendererInterface()->graphicsApi()))
                    .arg(window->width()).arg(window->height())
                    .arg(window->devicePixelRatio()));
        if (!shot.isEmpty()) {
            // A few frames later: the first one can be read back empty.
            QTimer::singleShot(400, window, [&] {
                const QImage picture = window->grabWindow();
                logLine(QString("picture %1x%2 %3: %4")
                            .arg(picture.width()).arg(picture.height())
                            .arg(picture.save(shot) ? "saved" : "NOT saved", shot));
            });
        }
    });
    if (exitAfterMs > 0) {
        QTimer::singleShot(exitAfterMs, &app, [&] {
            logLine(firstFrame ? "closed by --exit-after" : "FAILED: no frame before --exit-after");
            QCoreApplication::exit(firstFrame ? 0 : 3);
        });
    }
    const int code = QGuiApplication::exec();
    logLine("exit code " + QString::number(code));
    return code;
}
