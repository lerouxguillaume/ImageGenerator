import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The middle of Create: the image (the last one made, or one dropped here),
// the image a run is making in its place, and over it the card of the running
// job, or the question before one; else the toolbar of the image. Beside it
// the tools, above it the row of the one in hand; under it the strip of the
// images made since the app was opened.
Item {
    id: area

    required property JobQueue jobs
    required property ShownImage shown
    required property CardQuestion question
    required property RunSettings run
    required property UpscaleChoice upscale
    required property ImageActions actions
    required property ImageTools tools
    required property Guide guide
    required property RegionBoxes regions

    // The run is what is looked at, and not an image of the strip.
    readonly property bool atRun: shown.watching

    // The image's middle is right of the frame's, by half of what the tools
    // take; a card wider than the image stays in the middle of the frame.
    readonly property real imageOffset: place.width > Theme.questionCardWidth
                                        ? (place.anchors.leftMargin - place.anchors.rightMargin) / 2 : 0

    // The mouse paints on the image: the toolbar is not over it then.
    readonly property bool painting: tools.paints && !question.open && !finishing && !(jobs.busy && atRun)

    // The image shown is drawn smaller, with the room it is given around it;
    // so too at the start of a run, until its first frame.
    readonly property bool extending: tools.sourceShown

    // Guide is in hand: its picture, as the model will read it, is in the
    // image's place.
    readonly property bool guiding: tools.guide && guide.hasPicture && !forming.visible

    // Regions is in hand: its boxes are drawn on what a run will make. An image
    // of another shape is not it: it makes place for an empty frame.
    readonly property bool boxing: tools.regions && !forming.visible
    readonly property bool boxesOnImage: extending
                                         || Math.abs(shown.shape / run.shape - 1) < 0.05

    // The last frame stays until the finished image is read.
    property bool finishing: false

    Connections {
        target: area.jobs

        function onEnded() { area.finishing = area.jobs.formed && picture.status === Image.Loading }
    }

    ToolRow {
        id: row
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        tools: area.tools
        shown: area.shown
        run: area.run
        guide: area.guide
        regions: area.regions
        atFile: !(area.jobs.busy && area.atRun)
    }
    // Its height waits for the end of a stroke: the image would move under it.
    Binding {
        target: row
        property: "height"
        value: row.implicitHeight
        when: !layer.stroking
        restoreMode: Binding.RestoreNone
    }
    Rectangle {
        id: frame
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: row.bottom
        anchors.bottom: parent.bottom
        anchors.margins: Theme.space16
        anchors.bottomMargin: Theme.stripHeight + Theme.space16
        radius: Theme.radiusCard
        color: "transparent"
        border.color: target.containsDrag ? Theme.accentLit : Theme.line
        border.width: target.containsDrag ? Theme.litBorder : Theme.hairline

        // Where an image goes, whatever is added to it.
        Item {
            id: place
            anchors.fill: parent
            anchors.margins: Theme.space8
            // Given by itself: imageOffset reads it.
            anchors.rightMargin: Theme.space8
            // The tools stand beside the image, never on it.
            anchors.leftMargin: 2 * Theme.space8 + column.width

            // The extended image as a run makes it, in the units of the source.
            readonly property rect whole: area.extending ? area.tools.extended : Qt.rect(0, 0, 1, 1)
            readonly property bool wider: whole.width > 1 || whole.height > 1
            // The source's width in it.
            readonly property real side: Math.min(width / whole.width,
                                                  height * area.tools.sourceShape / whole.height)
        }
        // What a run will add: under the image, which hides the rest of it.
        Rectangle {
            visible: place.wider && canvas.visible
            x: picture.x + place.whole.x * picture.width
            y: picture.y + place.whole.y * picture.height
            width: place.whole.width * picture.width
            height: place.whole.height * picture.height
            color: Theme.navOn
            border.width: Theme.hairline
            border.color: Theme.accentLine
        }
        Image {
            id: picture
            visible: !forming.visible && !area.guiding && !(area.boxing && !area.boxesOnImage)
            width: place.wider ? place.side : place.width
            height: place.wider ? place.side / area.tools.sourceShape : place.height
            x: place.x + (place.wider ? (place.width - place.whole.width * width) / 2 - place.whole.x * width : 0)
            y: place.y + (place.wider ? (place.height - place.whole.height * height) / 2 - place.whole.y * height : 0)
            source: area.shown.image
            fillMode: Image.PreserveAspectFit
            // Upright, as a run reads it.
            autoTransform: true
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
            anchors.fill: place
            frame: area.jobs.frame
        }
        FormingImage {
            visible: area.guiding
            anchors.fill: place
            frame: area.guide.preview
        }
        Rectangle {
            visible: area.guiding && said.text.length > 0
            anchors.centerIn: place
            width: said.implicitWidth + 2 * Theme.space16
            height: said.implicitHeight + 2 * Theme.space12
            radius: Theme.radiusCard
            color: Theme.glass

            Text {
                id: said
                anchors.centerIn: parent
                text: area.guide.previewText
                color: Theme.text
                font.pixelSize: Theme.textBody
            }
        }
        // Exactly on the image as it is drawn: what a tool draws goes here.
        Item {
            id: canvas
            visible: picture.visible && picture.status === Image.Ready
            anchors.centerIn: picture
            width: picture.paintedWidth
            height: picture.paintedHeight

            PaintLayer {
                id: layer
                anchors.fill: parent
                visible: area.tools.sourceShown || area.painting
                tools: area.tools
                painting: area.painting
                color: Theme.painted
                T.Overlay.onPressed: passPress()

                // The brush, as large as what it paints: light and dark, to be
                // seen on any image.
                Rectangle {
                    visible: layer.brushThere
                    x: layer.brush.x - width / 2
                    y: layer.brush.y - height / 2
                    width: 2 * layer.brushRadius
                    height: width
                    radius: width / 2
                    color: "transparent"
                    border.width: Theme.litBorder
                    border.color: Theme.window

                    Rectangle {
                        anchors.fill: parent
                        radius: width / 2
                        color: "transparent"
                        border.width: Theme.hairline
                        border.color: Theme.textBright
                    }
                }
            }
        }
        // What a run will make, as large as it fits.
        Rectangle {
            id: board
            visible: area.boxing && !area.question.open
            anchors.centerIn: place
            width: Math.min(place.width, place.height * area.run.shape)
            height: width / area.run.shape
            color: picture.visible && picture.status === Image.Ready ? "transparent" : Theme.field
            border.width: picture.visible && picture.status === Image.Ready ? 0 : Theme.hairline
            border.color: Theme.line

            RegionLayer {
                anchors.fill: parent
                regions: area.regions
            }
        }
        // Files only; of several, the first.
        DropArea {
            id: target
            anchors.fill: parent
            onEntered: (drag) => { drag.accepted = drag.hasUrls }
            onDropped: (drop) => {
                if (!drop.hasUrls) return
                drop.accept()
                Commands.run(area.tools.guide ? "create.guidepicture" : "create.image",
                             area.shown.fileOf(drop.urls[0]))
            }
        }
    }

    ToolColumn {
        id: column
        anchors.left: frame.left
        anchors.leftMargin: Theme.space8
        anchors.verticalCenter: frame.verticalCenter
        tool: area.tools.tool
    }
    ImageToolbar {
        visible: area.shown.image.toString().length > 0 && !area.question.open && !area.finishing
                 && !(area.jobs.busy && area.atRun) && !area.painting
                 && !(area.tools.extend && area.extending) && !area.guiding && !area.tools.regions
        // In the image's place at every width: never over the tools beside it
        // (QA pass 42: a click meant for one of them deleted the image).
        anchors.horizontalCenter: frame.horizontalCenter
        anchors.horizontalCenterOffset: (place.anchors.leftMargin - place.anchors.rightMargin) / 2
        anchors.bottom: frame.bottom
        anchors.bottomMargin: Theme.space16
        keeps: area.run.keeps
        redraws: area.tools.sourceShown
        room: place.width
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
        anchors.horizontalCenterOffset: area.imageOffset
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
        anchors.horizontalCenterOffset: area.imageOffset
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
