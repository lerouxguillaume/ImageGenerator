import QtQuick
import ImageGenerator
import QtQuick.Templates as T

// The heart over the corner of a tile: whole on a favourite, an outline
// otherwise. Its tile says when it is shown.
T.Button {
    id: heart

    property bool favourite: false

    implicitWidth: Theme.controlSmall
    implicitHeight: Theme.controlSmall
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.NoFocus
    Accessible.name: favourite ? "Remove from favourites" : "Favourite"

    background: Rectangle {
        radius: height / 2
        color: Theme.glass
        border.width: Theme.hairline
        border.color: heart.hovered ? Theme.textDim : Theme.line
    }
    contentItem: Item {
        Icon {
            anchors.centerIn: parent
            path: Icons.heart
            size: Theme.iconSmall
            filled: heart.favourite
            color: heart.favourite ? Theme.favourite : Theme.text
        }
    }
    HoverHandler { cursorShape: Qt.PointingHandCursor }
}
