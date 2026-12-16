pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Effects

// The search, open: a card with a field and under it the commands found for
// what is typed, each with its icon, its title and its shortcut. One row is
// the current one: the arrows move it, the mouse too, Enter picks it. A
// command that is not offered is faint, says why at its right, and is not
// picked. It shows what it is given and decides nothing: which commands, in
// what order and why not are its page's to give (Palette).
Rectangle {
    id: panel

    // Each a map: id, title, icon (a name of Icons), keys, why.
    property var rows: []
    property alias typed: field.text
    signal picked(string id)

    // The row the arrows are on.
    property int current: 0
    // Where the mouse was last seen over the rows: a mouse that lies there
    // and does not move takes the current row from no one, not from the first
    // row at the open and not from the arrows after (Windows says the mouse's
    // place again each time the rows are drawn: QA pass 39).
    property var rest: null
    // Each open starts on the first row: the rows of an open are often those
    // of the one before, which say no change (QA pass 40 saw the last row run).
    onVisibleChanged: {
        rest = null
        current = 0
        list.positionViewAtBeginning()
    }

    function takeKeyboard() { field.forceActiveFocus() }
    function pickCurrent() {
        if (current >= 0 && current < rows.length) picked(rows[current].id)
    }
    onRowsChanged: {
        current = 0
        list.positionViewAtBeginning()
    }
    // The current row in sight: the arrows go past what is shown.
    onCurrentChanged: list.positionViewAtIndex(current, ListView.Contain)

    width: Theme.paletteWidth
    height: column.implicitHeight + 2 * Theme.space6
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: Theme.lineCard

    RectangularShadow {
        anchors.fill: parent
        z: -1
        offset.y: Theme.shadowDrop
        radius: panel.radius
        blur: Theme.shadowBlur
        color: Theme.shadow
    }
    // A click on the card is not one on the page under it.
    MouseArea { anchors.fill: parent }
    Column {
        id: column
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.space6
        spacing: Theme.space6

        Item {
            width: parent.width
            height: Theme.controlHero

            Icon {
                id: glass
                anchors.left: parent.left
                anchors.leftMargin: Theme.space10
                anchors.verticalCenter: parent.verticalCenter
                path: Icons.search
                color: Theme.textDim
            }
            Text {
                anchors.fill: field
                visible: field.text.length === 0 && field.preeditText.length === 0
                text: "Type a command"
                verticalAlignment: Text.AlignVCenter
                color: Theme.textDim
                font.pixelSize: Theme.textLead
            }
            TextInput {
                id: field
                anchors.left: glass.right
                anchors.leftMargin: Theme.space10
                anchors.right: parent.right
                anchors.rightMargin: Theme.space10
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                verticalAlignment: TextInput.AlignVCenter
                clip: true
                color: Theme.text
                selectionColor: Theme.selected
                selectedTextColor: Theme.textBright
                font.pixelSize: Theme.textLead
                selectByMouse: true
                Accessible.name: "Command"
                Keys.onDownPressed: panel.current = Math.min(panel.current + 1, panel.rows.length - 1)
                Keys.onUpPressed: panel.current = Math.max(panel.current - 1, 0)
                Keys.onReturnPressed: panel.pickCurrent()
                Keys.onEnterPressed: panel.pickCurrent()
                // The keyboard stays in the search while it is open.
                Keys.onTabPressed: {}
                Keys.onBacktabPressed: {}
            }
            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: Theme.hairline
                color: Theme.lineSoft
            }
        }
        // About eight rows, the last one cut to say that more follow: the wheel
        // and the arrows go to them.
        ListView {
            id: list
            visible: panel.rows.length > 0
            width: parent.width
            height: Math.min(contentHeight, Theme.paletteListHeight)
            model: panel.rows
            spacing: Theme.space6
            interactive: contentHeight > height
            boundsBehavior: Flickable.StopAtBounds
            clip: true

            delegate: Rectangle {
                id: row

                required property int index
                required property var modelData
                readonly property bool offered: modelData.why.length === 0

                width: column.width
                height: Theme.controlLarge
                radius: Theme.radiusSmall
                color: index === panel.current ? Theme.hover : "transparent"
                opacity: offered ? 1 : Theme.offOpacity

                Icon {
                    id: icon
                    anchors.left: parent.left
                    anchors.leftMargin: Theme.space12
                    anchors.verticalCenter: parent.verticalCenter
                    path: Icons[row.modelData.icon] ?? ""
                    color: Theme.accentLit
                }
                Text {
                    anchors.left: icon.right
                    anchors.leftMargin: Theme.space10
                    anchors.right: note.left
                    anchors.rightMargin: Theme.space10
                    anchors.verticalCenter: parent.verticalCenter
                    text: row.modelData.title
                    color: Theme.text
                    font.pixelSize: Theme.textBody
                    elide: Text.ElideRight
                }
                Text {
                    id: note
                    anchors.right: parent.right
                    anchors.rightMargin: Theme.space12
                    anchors.verticalCenter: parent.verticalCenter
                    text: row.offered ? row.modelData.keys : row.modelData.why
                    color: Theme.textDim
                    font.pixelSize: Theme.textLabel
                }
                HoverHandler {
                    cursorShape: row.offered ? Qt.PointingHandCursor : Qt.ArrowCursor
                    onPointChanged: {
                        if (!hovered) return
                        const at = point.scenePosition
                        const moved = panel.rest !== null
                                      && (at.x !== panel.rest.x || at.y !== panel.rest.y)
                        panel.rest = at
                        if (moved) panel.current = row.index
                    }
                }
                TapHandler { onTapped: panel.picked(row.modelData.id) }
            }
        }
        Text {
            visible: panel.rows.length === 0
            width: parent.width
            height: Theme.controlLarge
            leftPadding: Theme.space12
            verticalAlignment: Text.AlignVCenter
            text: "No command for that"
            color: Theme.textDim
            font.pixelSize: Theme.textBody
        }
    }
}
