import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The round tick over the corner of a tile: full on one that is selected, a
// ring otherwise. Its tile says when it is shown.
T.Button {
    id: tick

    property bool ticked: false

    implicitWidth: Theme.controlSmall
    implicitHeight: Theme.controlSmall
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.NoFocus
    Accessible.name: ticked ? "Unselect" : "Select"

    background: Item {
        Rectangle {
            anchors.centerIn: parent
            width: Theme.tickMark
            height: width
            radius: width / 2
            color: tick.ticked ? Theme.accent : Theme.glass
            border.width: Theme.hairline
            border.color: tick.ticked ? Theme.accentLit : tick.hovered ? Theme.textBright : Theme.textDim
        }
    }
    contentItem: Item {
        Icon {
            anchors.centerIn: parent
            visible: tick.ticked
            path: Icons.check
            size: Theme.iconTiny
            color: Theme.textBright
        }
    }
    HoverHandler { cursorShape: Qt.PointingHandCursor }
}
