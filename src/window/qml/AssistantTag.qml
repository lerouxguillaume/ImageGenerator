import QtQuick

// Who uses a control, when it is not the mouse or the keyboard: a small tag
// on its top edge, at the right. The control places it and says when.
Rectangle {
    anchors.right: parent.right
    anchors.rightMargin: Theme.space8
    anchors.verticalCenter: parent.top
    width: tag.implicitWidth + 2 * Theme.space8
    height: tag.implicitHeight + Theme.space4
    radius: height / 2
    color: Theme.accent

    Text {
        id: tag
        anchors.centerIn: parent
        text: "Assistant"
        color: Theme.textBright
        font.pixelSize: Theme.textMicro
        font.weight: Theme.weightStrong
    }
}
