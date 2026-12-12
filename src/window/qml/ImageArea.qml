import QtQuick

// The middle of Create: where the image is shown. Empty until a generation
// exists in the window.
Item {
    Rectangle {
        anchors.fill: parent
        anchors.margins: Theme.gap
        radius: Theme.radius
        color: "transparent"
        border.color: Theme.line
    }
}
