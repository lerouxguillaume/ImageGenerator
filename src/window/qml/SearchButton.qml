import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// The search of the top bar, at rest: a wide button that looks like a place
// to type, with its shortcut at the right. A click runs its command, which
// opens the search over the page.
T.Button {
    id: button

    // The command it runs when clicked ("frame.search"); empty: a sample.
    property string command
    // Its name for the assistant's hand: its command's id.
    property string controlName: command
    readonly property string whyNot: command.length > 0 ? (Commands.why[command] ?? "") : ""
    // Its shortcut, written at the right: its command's, from the table.
    property string keys: command.length > 0 ? Commands.keysOf(command) : ""
    readonly property bool lit: enabled && hovered

    implicitWidth: Theme.searchWidth
    implicitHeight: Theme.control
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    opacity: enabled ? 1 : Theme.offOpacity
    text: "Search or run a command"
    enabled: whyNot.length === 0
    onClicked: if (command.length > 0) Commands.run(command)
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

    background: Rectangle {
        radius: Theme.radiusControl
        color: button.down || assist.active ? Theme.selected : button.lit ? Theme.raised : Theme.card
        border.width: Theme.hairline
        border.color: button.lit ? Theme.lineStrong : Theme.line

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
    }
    contentItem: Item {
        Icon {
            id: glass
            anchors.left: parent.left
            anchors.leftMargin: Theme.space12
            anchors.verticalCenter: parent.verticalCenter
            path: Icons.search
            size: Theme.iconSmall
            color: Theme.textDim
        }
        Text {
            anchors.left: glass.right
            anchors.leftMargin: Theme.space8
            anchors.right: mark.left
            anchors.rightMargin: Theme.space8
            anchors.verticalCenter: parent.verticalCenter
            text: button.text
            color: Theme.textDim
            font.pixelSize: Theme.textBody
            elide: Text.ElideRight
        }
        KeyMark {
            id: mark
            anchors.right: parent.right
            anchors.rightMargin: Theme.space12
            anchors.verticalCenter: parent.verticalCenter
            visible: button.keys.length > 0
            text: button.keys
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing { visible: button.visualFocus && !assist.active }
    AssistantPress {
        id: assist
        name: button.controlName
        own: false
    }
}
