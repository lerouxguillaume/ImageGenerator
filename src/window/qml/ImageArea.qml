import QtQuick
import ImageGenerator

// The middle of Create: the image (the last one made, or one dropped here),
// and over it the card of the running job.
Item {
    id: area

    required property JobQueue jobs
    required property ShownImage shown

    Rectangle {
        id: frame
        anchors.fill: parent
        anchors.margins: Theme.space16
        radius: Theme.radiusCard
        color: "transparent"
        border.color: target.containsDrag ? Theme.accentLit : Theme.line
        border.width: target.containsDrag ? Theme.litBorder : Theme.hairline

        Image {
            anchors.fill: parent
            anchors.margins: Theme.space8
            source: area.shown.image
            fillMode: Image.PreserveAspectFit
            // The file of a run is read once and is not kept for the next one.
            cache: false
            asynchronous: true
            // The one before stays until the new one is read (QA pass 38: an
            // empty frame between the two).
            retainWhileLoading: true
        }
        // Files only; of several, the first.
        DropArea {
            id: target
            anchors.fill: parent
            onEntered: (drag) => { drag.accepted = drag.hasUrls }
            onDropped: (drop) => {
                if (!drop.hasUrls) return
                drop.accept()
                area.shown.drop(drop.urls[0])
            }
        }
    }

    ProgressCard {
        visible: area.jobs.busy
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 2 * Theme.space16
        stage: area.jobs.stage
        progress: area.jobs.progress
        stopping: area.jobs.stopping
        cancelName: "create.cancel"
        onCancelled: area.jobs.cancel()
    }
}
