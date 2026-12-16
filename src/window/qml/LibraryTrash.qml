pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The trash, in the place of the Library's grid: the images deleted, the last
// one first, each with how long ago it was. None is opened there: a click
// ticks one, and those that are ticked are restored from the bar.
FocusScope {
    id: page

    required property TrashImages trash

    function takeKeyboard() { grid.forceActiveFocus() }

    Keys.onEscapePressed: Commands.run(page.trash.selected > 0 ? "library.unselect" : "library.trash")

    Connections {
        target: page.trash
        function onChanged() {
            // A button of the bar does not keep the keys: Space would press it again.
            if (page.activeFocus) page.takeKeyboard()
            if (page.trash.row >= 0) grid.positionViewAtIndex(page.trash.row, GridView.Contain)
        }
    }

    PushButton {
        id: back
        anchors.left: parent.left
        anchors.leftMargin: Theme.space12
        anchors.top: parent.top
        anchors.topMargin: Theme.space16
        look: PushButton.Look.Ghost
        path: Icons.left
        text: "All images"
        command: "library.trash"
        controlName: ""
    }
    Text {
        id: title
        anchors.left: back.right
        anchors.leftMargin: Theme.space12
        anchors.verticalCenter: back.verticalCenter
        text: "Trash"
        color: Theme.text
        font.pixelSize: Theme.textBody
        font.weight: Theme.weightStrong
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Text {
        anchors.left: title.right
        anchors.leftMargin: Theme.space12
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.verticalCenter: back.verticalCenter
        visible: page.trash.count > 0
        text: page.trash.countText + "  ·  Removed for good " + page.trash.keptText + " after they were deleted"
        color: Theme.textDim
        font.pixelSize: Theme.textBody
        elide: Text.ElideRight
    }
    Text {
        anchors.centerIn: grid
        visible: page.trash.count === 0
        text: "The trash is empty"
        color: Theme.textDim
        font.pixelSize: Theme.textLead
    }
    GridView {
        id: grid

        readonly property int gap: Theme.space10
        readonly property int columns: Math.max(1, Math.floor(width / (Theme.libraryTile + gap)))

        focus: true
        activeFocusOnTab: true
        keyNavigationEnabled: false
        Keys.onLeftPressed: page.trash.move("left", columns)
        Keys.onRightPressed: page.trash.move("right", columns)
        Keys.onUpPressed: page.trash.move("up", columns)
        Keys.onDownPressed: page.trash.move("down", columns)
        Keys.onPressed: (event) => {
            if (event.key === Qt.Key_Home) page.trash.move("home", columns)
            else if (event.key === Qt.Key_End) page.trash.move("end", columns)
            else return
            event.accepted = true
        }
        Keys.onSpacePressed: {
            if (page.trash.row >= 0) Commands.run("library.select", page.trash.fileAt(page.trash.row))
        }

        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        // Each tile has its gap at its right and under it, the last ones too.
        anchors.rightMargin: Theme.space24 - gap
        anchors.top: back.bottom
        anchors.topMargin: Theme.space16
        anchors.bottom: parent.bottom
        cellWidth: Math.floor(width / columns)
        cellHeight: cellWidth
        bottomMargin: bar.visible ? bar.height + 2 * Theme.space16 : Theme.space16
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        reuseItems: true
        model: page.trash

        delegate: Item {
            id: cell

            required property int index
            required property string file
            required property string name
            required property string thumb
            required property string when
            required property bool selected

            width: grid.cellWidth
            height: grid.cellHeight

            LibraryTile {
                function tick(command) {
                    grid.forceActiveFocus()
                    Commands.run(command, cell.file)
                }

                width: parent.width - grid.gap
                height: parent.height - grid.gap
                name: cell.name
                thumb: cell.thumb
                note: cell.when
                hearted: false
                current: cell.index === page.trash.row
                selected: cell.selected
                selecting: page.trash.selected > 0
                onClicked: tick("library.select")
                onTickClicked: tick("library.select")
                onRangeAsked: tick("library.selectto")
            }
        }
        T.ScrollBar.vertical: mark
    }
    ScrollMark {
        id: mark
        // Its own rule too: there is more than what is seen.
        visible: size < 1
        anchors.right: parent.right
        anchors.top: grid.top
        anchors.bottom: parent.bottom
    }
    SelectionBar {
        id: bar
        visible: page.trash.selected > 0
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space16
        text: page.trash.selectedText
        trash: true
    }
}
