import QtQuick

// An image of the Library, cut to a square: its thumbnail, once it is made.
// Under the mouse its border is lighter and its tip is the file's name; a
// click asks for it. `current`: the one the keys are on. A favourite has its
// heart in the corner, and any image under the mouse one to click; so has one
// that is selected its tick, in the other corner, and all of them one while
// some are (`selecting`). Ctrl and a click ask for the tick, Shift and a click
// for a range up to it.
Item {
    id: tile

    property url thumb
    property string name
    property bool current: false
    property bool favourite: false
    property bool selected: false
    property bool selecting: false
    // It can have a heart; a few words over its lower corner, "" for none.
    property bool hearted: true
    property string note
    signal clicked()
    signal heartClicked()
    signal tickClicked()
    signal rangeAsked()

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
        border.width: tile.current || tile.selected ? Theme.litBorder : Theme.hairline
        border.color: tile.current ? Theme.accentLit : tile.selected ? Theme.accent : mouse.hovered ? Theme.textDim : Theme.line
    }
    HoverHandler { id: mouse; cursorShape: Qt.PointingHandCursor }
    TapHandler { acceptedModifiers: Qt.NoModifier; onTapped: tile.clicked() }
    TapHandler { acceptedModifiers: Qt.ControlModifier; onTapped: tile.tickClicked() }
    TapHandler { acceptedModifiers: Qt.ShiftModifier; onTapped: tile.rangeAsked() }
    TickMark {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.margins: Theme.space6
        visible: tile.selected || tile.selecting || mouse.hovered
        ticked: tile.selected
        onClicked: tile.tickClicked()
    }
    HeartButton {
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.space6
        visible: tile.hearted && (tile.favourite || mouse.hovered)
        favourite: tile.favourite
        onClicked: tile.heartClicked()
    }
    Rectangle {
        visible: tile.note.length > 0
        anchors.left: parent.left
        anchors.bottom: parent.bottom
        anchors.margins: Theme.space6
        width: Math.min(words.implicitWidth, tile.width - 2 * Theme.space6)
        height: words.implicitHeight
        radius: Theme.radiusSmall
        color: Theme.glass

        Text {
            id: words
            width: parent.width
            leftPadding: Theme.space6
            rightPadding: Theme.space6
            topPadding: Theme.space2
            bottomPadding: Theme.space2
            text: tile.note
            color: Theme.textSoft
            font.pixelSize: Theme.textCaption
            elide: Text.ElideRight
        }
    }
    Tooltip {
        text: tile.name
        visible: mouse.hovered && text.length > 0
    }
}
