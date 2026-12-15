import QtQuick
import QtQuick.Effects
import QtQuick.Templates as T

// A card that opens over the page, under the control it is put in, with the
// few controls of one thing; a click elsewhere or Escape closes it. What is
// put in it is laid out in a column.
T.Popup {
    id: card

    default property alias content: column.data

    // A press on the control it is put in is that control's, which closes it
    // (toggle()): closed by the press, it would be opened again by the click.
    closePolicy: T.Popup.CloseOnEscape | T.Popup.CloseOnPressOutsideParent

    function toggle() {
        if (visible) close()
        else open()
    }

    y: parent ? parent.height + Theme.space4 : 0
    // Moved up when it would be cut by the window's foot.
    margins: Theme.space8
    padding: Theme.space12
    implicitWidth: Theme.menuWidth
    implicitHeight: column.implicitHeight + 2 * padding
    focus: true

    background: Rectangle {
        radius: Theme.radiusCard
        color: Theme.card
        border.width: Theme.hairline
        border.color: Theme.lineCard

        RectangularShadow {
            anchors.fill: parent
            z: -1
            offset.y: Theme.shadowDrop
            radius: parent.radius
            blur: Theme.shadowBlur
            color: Theme.shadow
        }
    }
    contentItem: Item {
        Column {
            id: column
            width: parent.width
            spacing: Theme.space12
        }
    }
}
