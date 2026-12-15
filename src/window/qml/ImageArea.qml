import QtQuick
import ImageGenerator

// The middle of Create: the image (the last one made, or one dropped here),
// the image a run is making in its place, and over it the card of the running
// job, or the question before one.
Item {
    id: area

    required property JobQueue jobs
    required property ShownImage shown
    required property CardQuestion question

    // The last frame stays until the finished image is read.
    property bool finishing: false

    Connections {
        target: area.jobs

        function onEnded() { area.finishing = picture.status === Image.Loading }
    }

    Rectangle {
        id: frame
        anchors.fill: parent
        anchors.margins: Theme.space16
        radius: Theme.radiusCard
        color: "transparent"
        border.color: target.containsDrag ? Theme.accentLit : Theme.line
        border.width: target.containsDrag ? Theme.litBorder : Theme.hairline

        Image {
            id: picture
            visible: !forming.visible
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
            onStatusChanged: if (status !== Image.Loading) area.finishing = false
        }
        FormingImage {
            id: forming
            visible: area.jobs.forming || area.finishing
            anchors.fill: picture
            frame: area.jobs.frame
        }
        // Files only; of several, the first.
        DropArea {
            id: target
            anchors.fill: parent
            onEntered: (drag) => { drag.accepted = drag.hasUrls }
            onDropped: (drop) => {
                if (!drop.hasUrls) return
                drop.accept()
                Commands.run("create.image", area.shown.fileOf(drop.urls[0]))
            }
        }
    }

    ProgressCard {
        visible: area.jobs.busy
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 2 * Theme.space16
        stage: area.jobs.stage
        timeLeft: area.jobs.timeLeft
        progress: area.jobs.progress
        stopping: area.jobs.stopping
        cancelCommand: "create.cancel"
    }
    QuestionCard {
        visible: area.question.open
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 2 * Theme.space16
        title: area.question.title
        text: area.question.text
        yesText: "Run anyway"
        yesCommand: "create.runanyway"
        noText: "Cancel"
        noCommand: "create.dontrun"
    }
}
