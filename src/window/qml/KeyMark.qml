import QtQuick

// A shortcut written beside what it runs ("Ctrl K"): in a small frame, or
// bare and fainter on a filled button.
Item {
    id: mark

    property string text
    property bool framed: true
    property color color: Theme.textDim

    implicitWidth: words.implicitWidth + (framed ? 2 * Theme.space6 : 0)
    implicitHeight: words.implicitHeight + (framed ? 2 * Theme.hairline + Theme.space2 : 0)

    Rectangle {
        visible: mark.framed
        anchors.fill: parent
        radius: Theme.radiusTiny
        color: "transparent"
        border.width: Theme.hairline
        border.color: Theme.line
    }
    Text {
        id: words
        anchors.centerIn: parent
        text: mark.text
        color: mark.color
        opacity: mark.framed ? 1 : Theme.keysOpacity
        font.pixelSize: Theme.textCaption
        font.weight: Theme.weightMedium
    }
}
