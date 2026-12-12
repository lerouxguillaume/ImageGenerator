import QtQuick

// The right panel of Create: the prompt and what goes with it. Its title only,
// until the prompt has its object.
Rectangle {
    width: Theme.panelWidth
    color: Theme.panel

    Text {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.margins: Theme.gap
        text: "Prompt"
        color: Theme.text
        font.pixelSize: Theme.titleSize
    }
}
