import QtQuick
import ImageGenerator

// The middle of Create: the image, and over it the card of the running job.
Item {
    id: area

    required property JobQueue jobs

    Rectangle {
        id: frame
        anchors.fill: parent
        anchors.margins: Theme.gap
        radius: Theme.radius
        color: "transparent"
        border.color: Theme.line

        Image {
            anchors.fill: parent
            anchors.margins: Theme.gapSmall
            source: area.jobs.image
            fillMode: Image.PreserveAspectFit
            // The file of a run is read once and is not kept for the next one.
            cache: false
            asynchronous: true
        }
    }

    Rectangle {
        id: card
        visible: area.jobs.busy
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 2 * Theme.gap
        width: Theme.cardWidth
        height: column.implicitHeight + 2 * Theme.gap
        radius: Theme.radius
        color: Theme.panel
        border.color: Theme.line

        Column {
            id: column
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: Theme.gap
            spacing: Theme.gapSmall

            Text {
                text: area.jobs.stage
                color: Theme.text
                font.pixelSize: Theme.textSize
            }
            Rectangle {
                width: parent.width
                height: Theme.barHeight
                radius: height / 2
                color: Theme.window

                Rectangle {
                    height: parent.height
                    radius: parent.radius
                    color: Theme.accent
                    width: parent.width * Math.max(0, area.jobs.progress)

                    Behavior on width { NumberAnimation { duration: Theme.pressMs } }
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
