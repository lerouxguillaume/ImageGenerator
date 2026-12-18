#include "CaptionPage.hpp"

#include "DatasetImages.hpp"
#include "Session.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordSummary.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptTokenCount.hpp"
#include "../train/TrainScreen.hpp"

#include <utility>

namespace window {

CaptionPage::CaptionPage(Session& session, DatasetImages& dataset, Raise raise, QObject* parent)
    : QObject(parent), session_(session), dataset_(dataset), raise_(std::move(raise)) {
    // Another dataset: this one's caption written first, then nothing shown.
    connect(&dataset_, &DatasetImages::leaving, this, [this] {
        write();
        captioning_.close();
        prompt_.clear();
        emit changed();
    });
    connect(&dataset_, &DatasetImages::changed, this, &CaptionPage::follow);
}

bool CaptionPage::write() {
    if (!captioning_.changed()) return true;
    const train::DatasetImage* image = dataset_.dataset().find(captioning_.name());
    if (!image || !train::writeCaption(image->file, captioning_.toWrite())) {
        const std::string where = image ? image->file.string() : captioning_.name();
        Logger::error("Train: caption not written for " + where);
        raise_(notice::Kind::Error, "Caption not written",
               "The caption could not be written beside " + captioning_.name() + ".");
        return false;
    }
    captioning_.written();
    Logger::info("Train: caption written for " + captioning_.name());
    // The grid and the counts follow; the image stays the one shown.
    dataset_.read();
    return true;
}

bool CaptionPage::leave() {
    if (!isOpen()) return true;
    if (!write()) return false;
    captioning_.close();
    prompt_.clear();
    emit changed();
    return true;
}

bool CaptionPage::go(std::size_t index) {
    if (index == train::kNoCell) return false;
    const std::string target = index < dataset_.dataset().images.size() ? dataset_.dataset().images[index].name
                                                                         : std::string();
    if (target.empty() || !write()) return false;
    // The write read the folder again: the image is looked for by its name.
    const train::Dataset& d = dataset_.dataset();
    for (std::size_t i = 0; i < d.images.size(); ++i) {
        if (d.images[i].name != target) continue;
        captioning_.open(d, i);
        opened();
        return true;
    }
    return false;
}

void CaptionPage::opened() {
    prompt_.clear();
    const train::DatasetImage* image = dataset_.dataset().find(captioning_.name());
    // The prompt the file records, as Open in Create reads it (an image copied from
    // the output folder keeps it).
    if (image)
        if (const auto record = gallery::readRecord(image->file))
            prompt_ = train::captionFromText(gallery::planReuse(*record, {}, -1, {}).positive);
    count();
    emit changed();
    emit written(QString::fromStdString(captioning_.typed()));
}

bool CaptionPage::show(const QString& name) {
    const train::Dataset& d = dataset_.dataset();
    for (std::size_t i = 0; i < d.images.size(); ++i)
        if (d.images[i].name == name.toStdString()) {
            if (!go(i)) return false;
            dataset_.setStep(DatasetImages::Captions);
            return true;
        }
    return false;
}

bool CaptionPage::showFirst() {
    if (!go(train::firstToCaption(dataset_.dataset()))) return false;
    dataset_.setStep(DatasetImages::Captions);
    return true;
}

bool CaptionPage::previous() { return go(captioning_.previous(dataset_.dataset())); }
bool CaptionPage::next() { return go(captioning_.next(dataset_.dataset())); }
bool CaptionPage::nextWithout() { return go(captioning_.nextWithout(dataset_.dataset())); }

QString CaptionPage::whyNotMove() const {
    if (dataset_.step() != DatasetImages::Captions || !isOpen()) return QStringLiteral("No image is being captioned.");
    return {};
}

bool CaptionPage::fromPrompt() {
    if (!isOpen() || prompt_.empty()) return false;
    captioning_.type(prompt_);
    count();
    emit promptGiven(QString::fromStdString(prompt_));
    return true;
}

void CaptionPage::type(const QString& text) {
    const std::string typed = text.toStdString();
    if (!isOpen() || typed == captioning_.typed()) return;
    captioning_.type(typed);
    count();
}

bool CaptionPage::escape() {
    if (!captioning_.restore()) return false;
    count();
    emit written(QString::fromStdString(captioning_.typed()));
    return true;
}

void CaptionPage::count() {
    // The caption alone: the trainer puts the trigger word before it.
    if (const ClipTokenizer* tokenizer = session_.tokenizer()) {
        const int tokens = prompt_tokens::count(*tokenizer, captioning_.toWrite());
        tokensText_      = QString::fromStdString(train::tokensLine(tokens));
        tokensOver_      = train::tokensOver(tokens);
    } else {
        tokensText_.clear();
        tokensOver_ = false;
    }
    emit typedChanged();
}

void CaptionPage::follow() {
    if (!isOpen()) return;
    const std::string before = captioning_.typed();
    const std::string shown  = captioning_.name();
    if (!captioning_.follow(dataset_.dataset())) {
        prompt_.clear();
        emit changed();
        if (dataset_.step() == DatasetImages::Captions) dataset_.setStep(DatasetImages::Images);
        Logger::info("Train: " + shown + " is no longer in the dataset, the captions closed");
        raise_(notice::Kind::Error, "Image gone", shown + " is no longer in the dataset's folder.");
        return;
    }
    emit changed();
    if (captioning_.typed() != before) {
        count();
        emit written(QString::fromStdString(captioning_.typed()));
    }
}

QString CaptionPage::position() const {
    return isOpen() ? QString::fromStdString(train::positionLine(captioning_.index(), dataset_.dataset().images.size()))
                    : QString();
}

QUrl CaptionPage::image() const {
    const train::DatasetImage* image = isOpen() ? dataset_.dataset().find(captioning_.name()) : nullptr;
    return image ? QUrl::fromLocalFile(QString::fromStdString(image->file.string())) : QUrl();
}

bool CaptionPage::hasPrevious() const { return captioning_.previous(dataset_.dataset()) != train::kNoCell; }
bool CaptionPage::hasNext() const { return captioning_.next(dataset_.dataset()) != train::kNoCell; }
bool CaptionPage::hasNextWithout() const { return captioning_.nextWithout(dataset_.dataset()) != train::kNoCell; }

}  // namespace window
