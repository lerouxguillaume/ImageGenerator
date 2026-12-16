pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The Library: the images of the output folder, the newest first, as many in
// a row as the window has room for.
Item {
    id: page

    required property LibraryImages images

    Text {
        id: heading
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
        visible: page.images.ready && page.images.count > 0
        text: page.images.countText
        color: Theme.textDim
        font.pixelSize: Theme.textBody
    }
    Text {
        anchors.centerIn: parent
        visible: page.images.ready && page.images.count === 0
        text: "The images you make are kept here"
        color: Theme.textDim
        font.pixelSize: Theme.textLead
    }
    GridView {
        id: grid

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

            required property string name
            required property string thumb

            width: grid.cellWidth
            height: grid.cellHeight

            LibraryTile {
                width: parent.width - grid.gap
                height: parent.height - grid.gap
                name: cell.name
                thumb: cell.thumb
            }
        }
        T.ScrollBar.vertical: mark
    }
    ScrollMark {
        id: mark
        anchors.right: parent.right
        anchors.top: grid.top
        anchors.bottom: parent.bottom
    }
}
