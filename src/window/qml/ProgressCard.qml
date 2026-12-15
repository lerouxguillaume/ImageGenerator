import QtQuick

// The card of a running job, over the image: what the job is doing, Cancel,
// and a bar. A stage with no steps to count (progress under 0) has a full
// bar that breathes.
Rectangle {
    id: card

    property string stage
    // How long it has left ("8 s"); empty: not known.
    property string timeLeft
    property real progress: 0
    // Cancel was asked: the job is winding down, and Cancel is not offered.
    property bool stopping: false
    // The name of its Cancel for the assistant; empty: it has none.
    // Cancel's command ("create.cancel"); a sample has none, and can give
    // its Cancel a name for the hand.
    property string cancelCommand
    property string cancelName: cancelCommand

    readonly property bool counted: progress >= 0
    // How much of the bar is filled, 0 to 1.
    readonly property real share: counted ? Math.min(progress, 1) : 1

    width: Theme.progressCardWidth
    height: column.implicitHeight + 2 * Theme.space12
    radius: Theme.radiusCard
    color: Theme.glass
    border.width: Theme.hairline
    border.color: Theme.line

    Column {
        id: column
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.space12
        spacing: Theme.space10

        Item {
            width: parent.width
            height: cancel.height

            Text {
                anchors.left: parent.left
                anchors.right: left.left
                anchors.rightMargin: Theme.space8
                anchors.verticalCenter: parent.verticalCenter
                text: card.stage
                color: Theme.text
                font.pixelSize: Theme.textLabel
                font.weight: Theme.weightStrong
                elide: Text.ElideRight
            }
            Text {
                id: left
                anchors.right: cancel.left
                anchors.rightMargin: Theme.space10
                anchors.verticalCenter: parent.verticalCenter
                text: card.stopping ? "" : card.timeLeft
                color: Theme.textMuted
                font.pixelSize: Theme.textLabel
            }
            PushButton {
                id: cancel
                anchors.right: parent.right
                text: "Cancel"
                size: PushButton.Size.Small
                command: card.cancelCommand
                controlName: card.cancelName
                enabled: !card.stopping && whyNot.length === 0
            }
        }
        Rectangle {
            width: parent.width
            height: Theme.progressBarHeight
            radius: height / 2
            color: Theme.line

            Rectangle {
                id: fill
                height: parent.height
                radius: parent.radius
                color: Theme.accentLit
                width: parent.width * card.share

                // It slides forward only: from the full bar of a stage with
                // no steps it goes straight to the first step's.
                Behavior on width {
                    enabled: card.counted && targetValue > fill.width
                    NumberAnimation { duration: Theme.hoverMs }
                }
                SequentialAnimation on opacity {
                    running: !card.counted && card.visible
                    loops: Animation.Infinite
                    // Whole again when the next stage counts its steps.
                    onRunningChanged: if (!running) fill.opacity = 1

                    NumberAnimation {
                        to: Theme.pulseLow
                        duration: Theme.pulseMs / 2
                    }
                    NumberAnimation {
                        to: 1
                        duration: Theme.pulseMs / 2
                    }
                }
            }
        }
    }
}
