import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// A tick with its text. It holds no choice: `ticked` is given, and a press is
// its owner's to answer (clicked), or runs its command, which changes it. Not
// offered, it is faint: the size above it says why.
T.CheckBox {
    id: box

    property bool ticked: false
    // The command it runs, of the window's table; empty: its page answers.
    property string command
    readonly property string whyNot: command.length > 0 ? (Commands.why[command] ?? "") : ""
    readonly property int sidePadding: Theme.space10

    implicitWidth: sidePadding + mark.width + Theme.space8 + words.implicitWidth + sidePadding
    implicitHeight: Theme.control
    enabled: whyNot.length === 0
    opacity: enabled ? 1 : Theme.offOpacity
    padding: 0
    hoverEnabled: true
    checked: ticked
    // The choice is the owner's: what is drawn follows it.
    nextCheckState: () => ticked ? Qt.Checked : Qt.Unchecked
    onClicked: if (command.length > 0) Commands.run(command)
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

    background: Rectangle {
        radius: Theme.radiusSmall
        color: box.enabled && (box.hovered || box.activeFocus) ? Theme.hover : "transparent"
    }
    contentItem: Item {
        Rectangle {
            id: mark
            anchors.left: parent.left
            anchors.leftMargin: box.sidePadding
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.tickSize
            height: Theme.tickSize
            radius: Theme.radiusTiny
            color: box.ticked ? Theme.accent : "transparent"
            border.width: Theme.hairline
            border.color: box.ticked ? Theme.accent : Theme.textDim

            Icon {
                anchors.centerIn: parent
                visible: box.ticked
                path: Icons.check
                color: Theme.textBright
                size: Theme.iconTiny
                stroke: Theme.iconStrokeBold
            }
        }
        Text {
            id: words
            anchors.left: mark.right
            anchors.leftMargin: Theme.space8
            anchors.verticalCenter: parent.verticalCenter
            text: box.text
            color: Theme.text
            font.pixelSize: Theme.textBody
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
}
