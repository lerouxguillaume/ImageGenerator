import QtQuick
import ImageGenerator

// The middle of Create: the image (the last one made, or one dropped here),
// the image a run is making in its place, and over it the card of the running
// job, or the question before one; else the toolbar of the image. Under it the
// strip of the images made since the app was opened.
Item {
    id: area

    required property JobQueue jobs
    required property ShownImage shown
    required property CardQuestion question
    required property RunSettings run
    required property UpscaleChoice upscale
    required property ImageActions actions

    // The run is what is looked at, and not an image of the strip.
    readonly property bool atRun: shown.watching

    // The last frame stays until the finished image is read.
    property bool finishing: false

    Connections {
        target: area.jobs

        function onEnded() { area.finishing = area.jobs.formed && picture.status === Image.Loading }
    }

    Rectangle {
        id: frame
        anchors.fill: parent
        anchors.margins: Theme.space16
        anchors.bottomMargin: Theme.stripHeight + Theme.space16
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
            visible: (area.jobs.forming && area.atRun) || area.finishing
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

    Chip {
        visible: area.run.keeps
        anchors.left: frame.left
        anchors.leftMargin: Theme.space16
        anchors.top: frame.top
        anchors.topMargin: Theme.space16
        text: "Composition kept"
        checked: true
        cross: true
        command: "create.keep"
        // The Keep of the toolbar has the name.
        controlName: ""
    }
    ImageToolbar {
        visible: area.shown.image.toString().length > 0 && !area.question.open && !area.finishing
                 && !(area.jobs.busy && area.atRun)
        anchors.horizontalCenter: frame.horizontalCenter
        anchors.bottom: frame.bottom
        anchors.bottomMargin: Theme.space16
        keeps: area.run.keeps
        upscale: area.upscale
        actions: area.actions
    }
    ImageStrip {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        shown: area.shown
        jobs: area.jobs
    }
    ProgressCard {
        visible: area.jobs.busy && area.atRun
        anchors.horizontalCenter: frame.horizontalCenter
        anchors.bottom: frame.bottom
        anchors.bottomMargin: Theme.space16
        stage: area.jobs.stage
        timeLeft: area.jobs.timeLeft
        progress: area.jobs.progress
        stopping: area.jobs.stopping
        cancelCommand: "create.cancel"
    }
    QuestionCard {
        visible: area.question.open
        anchors.horizontalCenter: frame.horizontalCenter
        anchors.bottom: frame.bottom
        anchors.bottomMargin: Theme.space16
        title: area.question.title
        text: area.question.text
        yesText: "Run anyway"
        yesCommand: "create.runanyway"
        noText: "Cancel"
        noCommand: "create.dontrun"
    }
}
