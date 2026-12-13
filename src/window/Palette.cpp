#include "Palette.hpp"

#include "../command/CommandTable.hpp"

#include <QVariantMap>

#include <utility>

namespace window {
namespace {

QString text(std::string_view words) { return QString::fromUtf8(words.data(), static_cast<qsizetype>(words.size())); }

}  // namespace

Palette::Palette(std::function<QString(const QString&)> whyNot, std::function<void(const QString&)> ask,
                 QObject* parent)
    : QObject(parent), whyNot_(std::move(whyNot)), ask_(std::move(ask)) {
    refresh();
}

void Palette::setOpen(bool open) {
    if (open == open_) return;
    if (open) {
        // Opened empty, on what is offered now.
        type(QString());
        refresh();
    }
    open_ = open;
    emit openChanged();
}

void Palette::type(const QString& typed) {
    if (typed == typed_) return;
    typed_ = typed;
    emit typedChanged();
    refresh();
}

void Palette::refresh() {
    QVariantList rows;
    for (const command::Spec* spec : command::match(typed_.toStdString())) {
        const QString id = text(spec->id);
        rows.push_back(QVariantMap{{"id", id},
                                   {"title", text(spec->title)},
                                   {"icon", text(spec->icon)},
                                   {"keys", QString::fromStdString(command::shortcutLabel(spec->shortcut))},
                                   {"why", whyNot_(id)}});
    }
    if (rows == rows_) return;
    rows_ = std::move(rows);
    emit rowsChanged();
}

void Palette::pick(const QString& id) {
    if (!whyNot_(id).isEmpty()) return;
    // Closed first: the command may show another screen, seen at once.
    setOpen(false);
    ask_(id);
}

}  // namespace window
