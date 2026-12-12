import QtQuick

// Who uses a control, when it is not the mouse or the keyboard: a small tag
// on its top edge, at the right. The control places it and says when.
Rectangle {
    anchors.right: parent.right
    anchors.rightMargin: Theme.gapSmall
    anchors.verticalCenter: parent.top
    width: tag.implicitWidth + 2 * Theme.gapSmall
    height: tag.implicitHeight + Theme.gapSmall / 2
    radius: height / 2
    color: Theme.accent

    Text {
        id: tag
        anchors.centerIn: parent
        text: "Assistant"
        color: Theme.window
        font.pixelSize: Theme.tagSize
    }
}
