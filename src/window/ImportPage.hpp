#pragma once
// The Import view of the Models page: a .safetensors file chosen, what it is,
// its import with its steps, and the end. A thin adapter over ModelImporter
// (the `import` command's too, with the same rules: one import at a time for
// an app folder, a re-import replacing a model only once nothing has it
// open); what the view says is import_view's. A run goes on while another
// screen is shown: Activity has it, with Cancel, and a notice tells its end.
#include "../import/ImportView.hpp"
#include "../import/ModelImporter.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QTimer>
#include <QUrl>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <chrono>
#include <functional>
#include <string>

namespace sd { class Pipeline; }

namespace window {

class Session;

class ImportPage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The view is shown in place of the tabs of Models.
    Q_PROPERTY(bool open READ open NOTIFY changed)
    // The file chosen ("" for none), what it is, why it is not imported here
    // ("" when it can be), and whether it is a LoRA (the LoRA folder offered).
    Q_PROPERTY(QString file READ file NOTIFY changed)
    Q_PROPERTY(QString what READ what NOTIFY changed)
    Q_PROPERTY(QString whyNot READ whyNot NOTIFY changed)
    Q_PROPERTY(bool lora READ lora NOTIFY changed)
    // The chooser is to open, and where.
    Q_PROPERTY(bool choosing READ choosing NOTIFY choosingChanged)
    Q_PROPERTY(QUrl chooserStart READ chooserStart NOTIFY choosingChanged)
    // A run: started (until the view is given another file), going on.
    Q_PROPERTY(bool started READ started NOTIFY changed)
    Q_PROPERTY(bool running READ running NOTIFY changed)
    // The steps, each a map: name, mark ("waiting", "now", "done", "failed",
    // "cancelled"), detail, checks (maps: name, status, detail, bad).
    Q_PROPERTY(QVariantList steps READ steps NOTIFY changed)
    // The importer's last line while it runs; its time.
    Q_PROPERTY(QString line READ line NOTIFY changed)
    Q_PROPERTY(QString elapsed READ elapsed NOTIFY changed)
    // The end: its title, the reason of a failure and where the whole log is,
    // whether it went well and whether it was a ControlNet.
    Q_PROPERTY(QString endTitle READ endTitle NOTIFY changed)
    Q_PROPERTY(QString endText READ endText NOTIFY changed)
    Q_PROPERTY(QString logPath READ logPath NOTIFY changed)
    Q_PROPERTY(bool done READ done NOTIFY changed)
    Q_PROPERTY(bool controlNet READ controlNet NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;
    // A job of the frame (Activity::setTask): its title, its line, the command
    // that cancels it; an empty title when it is over.
    using Task = std::function<void(const QString& title, const QString& note, const QString& cancel)>;
    // The model list or the guides changed on disk: who shows them reads them
    // again now (the watch would in a second).
    using Imported = std::function<void()>;
    // The model of that id selected in Create, and Create shown; false when it
    // is not in the list.
    using Use = std::function<bool(const std::string& id)>;

    ImportPage(Session& session, sd::Pipeline& pipeline, Raise raise, Task task, Imported imported, Use use,
               QObject* parent = nullptr);

    // The commands (models.import, import.*).
    void setOpen(bool open);
    bool choose();
    bool start();
    bool cancel();
    bool use();
    bool openLog();
    QString whyNotStart() const;
    QString whyNotCancel() const;

    // The chooser closed: the file chosen, or an empty URL.
    Q_INVOKABLE void chosen(const QUrl& file);

    bool         open() const { return open_; }
    QString      file() const { return QString::fromStdString(file_); }
    QString      what() const;
    QString      whyNot() const;
    bool         lora() const { return import_view::isLora(info_); }
    bool         choosing() const { return choosing_; }
    QUrl         chooserStart() const;
    bool         started() const { return facts_.state != ModelImporter::State::Idle; }
    bool         running() const;
    QVariantList steps() const;
    QString      line() const { return line_; }
    QString      elapsed() const;
    QString      endTitle() const { return QString::fromStdString(import_view::endTitle(facts_)); }
    QString      endText() const { return endText_; }
    QString      logPath() const { return logPath_; }
    bool         done() const { return facts_.state == ModelImporter::State::Done; }
    bool         controlNet() const { return facts_.controlNet; }

signals:
    void changed();
    void choosingChanged();

private:
    // What the importer says now; its end told.
    void sync();
    void ended();

    Session&      session_;
    Raise         raise_;
    Task          task_;
    Imported      imported_;
    Use           use_;
    bool          open_     = false;
    bool          choosing_ = false;
    std::string   file_;
    SafetensorsInfo info_;
    import_view::Facts facts_;
    QString       line_;
    QString       endText_;
    QString       logPath_;
    double        seconds_ = 0;
    std::string   id_;           // the model's, once done
    QTimer        timer_;        // while a run goes on
    // Last: its thread is cancelled and joined before the rest goes.
    ModelImporter importer_;
};

}  // namespace window
