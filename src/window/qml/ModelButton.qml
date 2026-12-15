import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// The model in use, with its family under its name: a click opens the list,
// and `picked` says which row was asked for. It holds no choice.
T.Button {
    id: button

    property list<string> names
    property list<string> families
    property int current: -1
    // What it says without a model.
    property string none
    // Its name for the assistant, who chooses by a command: the press shows
    // the button, and the list is not opened.
    property string controlName
    signal picked(int row)

    readonly property bool lit: enabled && hovered
    readonly property string family: current >= 0 && current < families.length ? families[current] : ""

    text: current >= 0 && current < names.length ? names[current] : none
    implicitWidth: Theme.menuWidth
    implicitHeight: Theme.controlHero
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    opacity: enabled ? 1 : Theme.offOpacity
    onClicked: list.toggle()
    // Enter presses as Space does, on every system (Qt asks the system which
    // keys press a button, and Windows says Space alone).
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

    background: Rectangle {
        radius: Theme.radiusField
        color: button.down || assist.active ? Theme.selected : button.lit ? Theme.hover : Theme.raised
        border.width: Theme.hairline
        border.color: button.lit ? Theme.lineStrong : Theme.line

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
    }
    contentItem: Item {
        Column {
            anchors.left: parent.left
            anchors.leftMargin: Theme.space12
            anchors.right: arrow.left
            anchors.rightMargin: Theme.space8
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.hairline

            Text {
                width: parent.width
                text: button.text
                color: Theme.text
                font.pixelSize: Theme.textBody
                elide: Text.ElideRight
            }
            Text {
                width: parent.width
                visible: text.length > 0
                text: button.family
                color: Theme.textDim
                font.pixelSize: Theme.textCaption
                elide: Text.ElideRight
            }
        }
        Icon {
            id: arrow
            anchors.right: parent.right
            anchors.rightMargin: Theme.space12
            anchors.verticalCenter: parent.verticalCenter
            path: Icons.down
            color: Theme.textSoft
            size: Theme.iconSmall
        }
    }

    Menu {
        id: list
        width: button.width
        choices: button.names
        notes: button.families
        current: button.current
        onPicked: (index) => button.picked(index)
    }
    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing {
        visible: button.visualFocus && !assist.active
        corner: Theme.radiusField
    }
    AssistantPress {
        id: assist
        name: button.controlName
        corner: Theme.radiusField
        own: false
    }
}
