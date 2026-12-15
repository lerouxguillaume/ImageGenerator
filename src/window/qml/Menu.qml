pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Effects
import QtQuick.Templates as T

// A short list that opens over the page, under the control it is put in or
// above it (toggle()): one row is chosen with the mouse, or with the arrows and Enter;
// a click elsewhere or Escape closes it. It holds no choice: `current` is
// given, and `picked` says which row was asked for.
T.Menu {
    id: menu

    // The rows, each a text and, for some, a second line under it.
    property list<string> choices
    property list<string> notes
    property int current: -1
    // Opens above the control: for one near the bottom of the window, where a
    // menu under it would be cut to what is left of the window.
    property bool above: false
    // Its name for the assistant: its rows are NAME.0, NAME.1...; empty:
    // they have none.
    property string controlName
    signal picked(int index)

    // A press on the control it is put in is that control's, which closes it
    // (toggle()): closed by the press, it would be opened again by the click.
    closePolicy: T.Popup.CloseOnEscape | T.Popup.CloseOnPressOutsideParent

    function toggle() {
        if (visible) close()
        else open()
    }

    y: !parent ? 0 : above ? -height - Theme.space4 : parent.height + Theme.space4
    implicitWidth: Theme.menuWidth
    implicitHeight: rows.contentHeight + 2 * Theme.space6
    // A long list scrolls.
    height: Math.min(implicitHeight, Theme.menuMaxHeight)
    padding: Theme.space6
    // The keyboard goes to the open menu: the arrows, Enter, Escape.
    focus: true
    // The arrows start from the row that is chosen.
    onAboutToShow: currentIndex = current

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
    contentItem: ListView {
        id: rows
        model: menu.contentModel
        currentIndex: menu.currentIndex
        interactive: contentHeight > height
        boundsBehavior: Flickable.StopAtBounds
        clip: true
    }

    Repeater {
        model: menu.choices

        T.MenuItem {
            id: row

            required property int index
            required property string modelData
            readonly property bool chosen: index === menu.current
            readonly property string note: index < menu.notes.length ? menu.notes[index] : ""

            width: menu.availableWidth
            implicitHeight: words.implicitHeight + 2 * Theme.space8
            padding: 0
            hoverEnabled: true
            text: modelData
            onTriggered: menu.picked(index)

            background: Rectangle {
                radius: Theme.radiusSmall
                color: row.highlighted || row.hovered || assist.active ? Theme.hover : "transparent"
            }
            contentItem: Item {
                Column {
                    id: words
                    anchors.left: parent.left
                    anchors.leftMargin: Theme.space10
                    anchors.right: parent.right
                    anchors.rightMargin: Theme.space10
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: Theme.hairline

                    Text {
                        width: parent.width
                        text: row.text
                        color: row.chosen ? Theme.accentText : Theme.text
                        font.pixelSize: Theme.textBody
                        elide: Text.ElideRight
                    }
                    Text {
                        width: parent.width
                        visible: row.note.length > 0
                        text: row.note
                        color: Theme.textDim
                        font.pixelSize: Theme.textCaption
                        elide: Text.ElideRight
                    }
                }
            }

            HoverHandler { cursorShape: Qt.PointingHandCursor }
            AssistantPress {
                id: assist
                name: menu.controlName.length > 0 ? menu.controlName + "." + row.index : ""
                corner: Theme.radiusSmall
                onFired: row.triggered()
            }
        }
    }
}
