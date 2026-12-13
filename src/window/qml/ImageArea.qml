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

    Rectangle {
        id: card
        visible: area.jobs.busy
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space24
        width: Theme.progressCardWidth
        height: column.implicitHeight + 2 * Theme.space16
        radius: Theme.radiusCard
        color: Theme.card
        border.color: Theme.lineCard

        Column {
            id: column
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: Theme.space16
            spacing: Theme.space8

            Text {
                text: area.jobs.stage
                color: Theme.text
                font.pixelSize: Theme.textBody
            }
            Rectangle {
                width: parent.width
                height: Theme.progressBarHeight
                radius: height / 2
                color: Theme.hover

                Rectangle {
                    height: parent.height
                    radius: parent.radius
                    color: Theme.accent
                    width: parent.width * Math.max(0, area.jobs.progress)

                    Behavior on width { NumberAnimation { duration: Theme.hoverMs } }
                }
            }
            PushButton {
                text: "Cancel"
                controlName: "create.cancel"
                enabled: !area.jobs.stopping
                onClicked: area.jobs.cancel()
            }
        }
    }
}
