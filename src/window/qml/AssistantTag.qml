import QtQuick

// Who uses a control, when it is not the mouse or the keyboard: a small tag
// over it. Above a button, in its middle; on the top edge of a field, at the
// right, where it hides nothing of the text. The control says when.
Rectangle {
    // On the control's top edge (a field) and not above it (a button).
    property bool onEdge: false

    x: onEdge ? parent.width - width - Theme.space8 : (parent.width - width) / 2
    y: onEdge ? -height / 2 : -height - Theme.outlineGap - Theme.litBorder - Theme.space4
    z: 1
    width: tag.implicitWidth + 2 * Theme.space8
    height: tag.implicitHeight + Theme.space4
    radius: Theme.radiusTiny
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
