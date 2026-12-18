import QtQuick
import QtQuick.Effects

// The assistant's panel, at the left of whichever screen is shown: its head,
// with the button that hides it. The chat comes with the assistant
// (roadmap.md, "A built-in agent"). `over` is for a window too narrow to have it
// beside the page: it then lies over the page, with a shadow.
Rectangle {
    id: panel

    property bool over: false
    // The command of the button that hides it ("assistant.hide"); a sample
    // has none.
    property string hideCommand

    width: Theme.assistantWidth
    color: Theme.side

    RectangularShadow {
        visible: panel.over
        anchors.fill: parent
        z: -1
        offset.x: Theme.shadowDrop
        blur: Theme.shadowBlur
        color: Theme.shadow
    }
    // A click on an empty place of the panel is not one on the page under it.
    MouseArea {
        anchors.fill: parent
        onPressed: forceActiveFocus()
    }
    // The line between the panel and the page.
    Rectangle {
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: Theme.hairline
        color: Theme.lineSoft
    }
    Item {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: Theme.contextBarHeight

        Text {
            anchors.left: parent.left
            anchors.leftMargin: Theme.space16 + Theme.space2
            anchors.verticalCenter: parent.verticalCenter
            text: "Assistant"
            color: Theme.text
            font.pixelSize: Theme.textTitle
            font.weight: Theme.weightStrong
        }
        IconButton {
            anchors.right: parent.right
            anchors.rightMargin: Theme.space10
            anchors.verticalCenter: parent.verticalCenter
            path: Icons.left
            tip: "Hide"
            tipSide: Tooltip.Side.Below
            command: panel.hideCommand
        }
        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: Theme.hairline
            color: Theme.lineSoft
        }
    }
}
