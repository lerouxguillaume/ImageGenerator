import QtQuick
import QtQuick.Templates as T

// A small pill with a text: a choice that is on or off (`checked`), or, with
// its arrow, the name of what a menu would change.
T.Button {
    id: chip

    // A small arrow after the text: the chip opens a menu.
    property bool arrow: false
    // Its name for the assistant; empty: it has none.
    property string controlName
    // Under the mouse, for one that is offered: Qt says `hovered` of the
    // others too.
    readonly property bool lit: enabled && hovered

    implicitWidth: row.implicitWidth + 2 * Theme.space10
    implicitHeight: Theme.controlChip
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    opacity: enabled ? 1 : Theme.offOpacity
    // Enter presses as Space does, on every system (Qt asks the system which
    // keys press a button, and Windows says Space alone).
    Keys.onReturnPressed: click()
    Keys.onEnterPressed: click()

    background: Rectangle {
        radius: height / 2
        color: chip.checked ? Theme.navOn : chip.down || assist.active ? Theme.selected : Theme.card
        border.width: Theme.hairline
        border.color: chip.checked ? Theme.accentLine : chip.lit ? Theme.lineStrong : Theme.line

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
    }
    contentItem: Item {
        Row {
            id: row
            anchors.centerIn: parent
            spacing: Theme.space6

            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: chip.text
                color: chip.checked ? Theme.textBright : Theme.textSoft
                font.pixelSize: Theme.textLabel
            }
            Icon {
                anchors.verticalCenter: parent.verticalCenter
                visible: chip.arrow
                path: Icons.down
                color: Theme.textSoft
                size: Theme.iconTiny
            }
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing {
        visible: chip.visualFocus && !assist.active
        corner: chip.height / 2
    }
    AssistantPress {
        id: assist
        name: chip.controlName
        corner: chip.height / 2
        onFired: chip.clicked()
    }
}
