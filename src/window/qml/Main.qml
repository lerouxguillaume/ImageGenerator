import QtQuick

// The window's frame: the icon bar, the image, the prompt panel. Layout only:
// a value a page shows is computed in C++ (roadmap_ui.md, "How the Qt code is
// built").
Window {
    width: 1440
    height: 900
    minimumWidth: 700
    minimumHeight: 550
    visible: true
    title: "Image Generator"
    color: Theme.window

    IconBar {
        id: iconBar
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
    }
    PromptPanel {
        id: promptPanel
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
    }
    ImageArea {
        anchors.left: iconBar.right
        anchors.right: promptPanel.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
    }
}
