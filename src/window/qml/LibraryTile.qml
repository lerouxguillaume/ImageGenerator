import QtQuick

// An image of the Library, cut to a square: its thumbnail, once it is made.
// Under the mouse its border is lighter and its tip is the file's name; a
// click asks for it. `current`: the one the keys are on. A favourite has its
// heart in the corner, and any image under the mouse one to click.
Item {
    id: tile

    property url thumb
    property string name
    property bool current: false
    property bool favourite: false
    signal clicked()
    signal heartClicked()

    Accessible.role: Accessible.Button
    Accessible.name: name
    Accessible.onPressAction: clicked()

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
        // A tile used again for another image does not show the one before.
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
        border.width: tile.current ? Theme.litBorder : Theme.hairline
        border.color: tile.current ? Theme.accentLit : mouse.hovered ? Theme.textDim : Theme.line
    }
    HoverHandler { id: mouse; cursorShape: Qt.PointingHandCursor }
    TapHandler { onTapped: tile.clicked() }
    HeartButton {
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.space6
        visible: tile.favourite || mouse.hovered
        favourite: tile.favourite
        onClicked: tile.heartClicked()
    }
    Tooltip {
        text: tile.name
        visible: mouse.hovered && text.length > 0
    }
}
