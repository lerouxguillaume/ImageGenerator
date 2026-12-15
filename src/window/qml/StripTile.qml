import QtQuick
import QtQuick.Templates as T

// A square of the strip, a button: what is put in it is drawn inside its
// border, which is lit when it is the one looked at.
T.Button {
    id: tile

    default property alias content: inside.data
    property bool current: false
    // Its name for the assistant; empty: it has none.
    property string controlName

    width: Theme.stripTile
    height: Theme.stripTile
    padding: 0
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
    Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

    background: Rectangle {
        radius: Theme.radiusSmall
        color: Theme.card
    }
    contentItem: Item {
        Item {
            id: inside
            anchors.fill: parent
            clip: true
        }
        Rectangle {
            anchors.fill: parent
            radius: Theme.radiusSmall
            color: "transparent"
            border.width: tile.current ? Theme.litBorder : Theme.hairline
            border.color: tile.current ? Theme.accentLit : tile.hovered ? Theme.textDim : Theme.line
        }
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor }
    FocusRing { visible: tile.visualFocus && !assist.active; corner: Theme.radiusSmall }
    AssistantPress {
        id: assist
        name: tile.controlName
        corner: Theme.radiusSmall
        own: false
    }
}
