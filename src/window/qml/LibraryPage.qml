pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The Library: the images of the output folder, the newest first, as many in
// a row as the window has room for; or the one that is open (LibraryLarge).
// The arrows, Home and End move the mark in the grid, Enter opens its image.
Item {
    id: page

    required property LibraryImages images
    required property LibraryView view

    function takeKeyboard() {
        if (view.large) open.takeKeyboard()
        else grid.forceActiveFocus()
    }
    onVisibleChanged: if (visible) takeKeyboard()

    // A click beside everything takes the keys from a text or a button: they
    // are the page's again.
    TapHandler { onTapped: page.takeKeyboard() }

    Connections {
        target: page.view

        // The page that is seen has the keys, also after an image opened by a
        // control of the other one.
        function onLargeSwitched() { if (page.visible) page.takeKeyboard() }
        function onChosen() { grid.positionViewAtIndex(page.view.row, GridView.Contain) }
    }

    Text {
        id: heading
        visible: !page.view.large
        x: Theme.space24
        y: Theme.space24
        text: "Library"
        color: Theme.text
        font.pixelSize: Theme.textHeading
        font.weight: Theme.weightStrong
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Text {
        anchors.left: heading.right
        anchors.leftMargin: Theme.space12
        anchors.baseline: heading.baseline
        visible: !page.view.large && page.images.ready && page.images.count > 0
        text: page.images.countText
        color: Theme.textDim
        font.pixelSize: Theme.textBody
    }
    Text {
        anchors.centerIn: parent
        visible: !page.view.large && page.images.ready && page.images.count === 0
        text: "The images you make are kept here"
        color: Theme.textDim
        font.pixelSize: Theme.textLead
    }
    GridView {
        id: grid

        visible: !page.view.large
        activeFocusOnTab: true
        // The mark is the view's, known by its image and not by its row.
        keyNavigationEnabled: false
        Keys.onLeftPressed: page.view.move("left", columns)
        Keys.onRightPressed: page.view.move("right", columns)
        Keys.onUpPressed: page.view.move("up", columns)
        Keys.onDownPressed: page.view.move("down", columns)
        Keys.onPressed: (event) => {
            if (event.key === Qt.Key_Home) page.view.move("home", columns)
            else if (event.key === Qt.Key_End) page.view.move("end", columns)
            else return
            event.accepted = true
        }
        Keys.onReturnPressed: openMarked()
        Keys.onEnterPressed: openMarked()

        function openMarked() {
            if (page.view.row >= 0) Commands.run("library.open", page.view.nameAt(page.view.row))
        }

        readonly property int gap: Theme.space10
        readonly property int columns: Math.max(1, Math.floor(width / (Theme.libraryTile + gap)))

        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        // Each tile has its gap at its right and under it, the last ones too.
        anchors.rightMargin: Theme.space24 - gap
        anchors.top: heading.bottom
        anchors.topMargin: Theme.space16
        anchors.bottom: parent.bottom
        cellWidth: Math.floor(width / columns)
        cellHeight: cellWidth
        bottomMargin: Theme.space16
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        reuseItems: true
        model: page.images

        delegate: Item {
            id: cell

            required property int index
            required property string name
            required property bool favourite
            required property string thumb

            width: grid.cellWidth
            height: grid.cellHeight

            LibraryTile {
                width: parent.width - grid.gap
                height: parent.height - grid.gap
                name: cell.name
                thumb: cell.thumb
                current: cell.index === page.view.row
                favourite: cell.favourite
                onHeartClicked: Commands.run("library.heart", cell.name)
                onClicked: Commands.run("library.open", cell.name)
            }
        }
        T.ScrollBar.vertical: mark
    }
    ScrollMark {
        id: mark
        // Its own rule too: there is more than what is seen.
        visible: grid.visible && size < 1
        anchors.right: parent.right
        anchors.top: grid.top
        anchors.bottom: parent.bottom
    }
    LibraryLarge {
        id: open
        anchors.fill: parent
        visible: page.view.large
        view: page.view
    }
}
