import QtQuick
import ImageGenerator

// An image of a dataset on the Train screen: its thumbnail cut to a square,
// and under it a dot and the start of its caption. `mark` (train::ImageMark):
// 0 it goes into the training, ticked; 1 the user took it out, its tick
// empty; 2 it has no caption, so it cannot go: dimmed, "Needs a caption" in
// the warning's colour, and no tick. A click on the tick asks for it; one
// elsewhere on the image asks for the image.
Item {
    id: tile

    property url thumb
    property string name
    property string caption
    property int mark: 0
    signal clicked()
    signal tickClicked()

    readonly property bool captioned: mark !== 2

    implicitWidth: Theme.libraryTile
    implicitHeight: width + line.height + Theme.space6
    Accessible.role: Accessible.Button
    Accessible.name: name

    Item {
        id: square
        width: parent.width
        height: width
        opacity: tile.captioned ? 1 : Theme.offOpacity

        Rectangle {
            anchors.fill: parent
            radius: Theme.radiusSmall
            color: Theme.card
        }
        Image {
            anchors.fill: parent
            source: tile.thumb
            fillMode: Image.PreserveAspectCrop
            asynchronous: true
            mipmap: true
            retainWhileLoading: false
        }
        // The page's ground around the image, which has square corners.
        Rectangle {
            anchors.fill: parent
            anchors.margins: -Theme.space4
            radius: Theme.radiusSmall + Theme.space4
            color: "transparent"
            border.width: Theme.space4
            border.color: Theme.window
        }
        Rectangle {
            anchors.fill: parent
            radius: Theme.radiusSmall
            color: "transparent"
            border.width: Theme.hairline
            border.color: mouse.hovered ? Theme.textDim : Theme.line
        }
        HoverHandler { id: mouse; cursorShape: Qt.PointingHandCursor }
        TapHandler { onTapped: tile.clicked() }
    }
    TickMark {
        anchors.right: square.right
        anchors.top: square.top
        anchors.margins: Theme.space6
        visible: tile.captioned
        ticked: tile.mark === 0
        Accessible.name: ticked ? "Take out of the training" : "Put back in the training"
        onClicked: tile.tickClicked()
    }
    Row {
        id: line
        anchors.top: square.bottom
        anchors.topMargin: Theme.space6
        width: parent.width
        spacing: Theme.space6

        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.datasetDot
            height: width
            radius: width / 2
            color: tile.mark === 0 ? Theme.ok : tile.mark === 1 ? Theme.textDim : Theme.warn
        }
        Text {
            width: parent.width - Theme.datasetDot - parent.spacing
            text: tile.caption
            color: tile.captioned ? Theme.textDim : Theme.warn
            font.pixelSize: Theme.textLabel
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
    }
    Tooltip {
        text: tile.name
        visible: mouse.hovered && text.length > 0
    }
}
