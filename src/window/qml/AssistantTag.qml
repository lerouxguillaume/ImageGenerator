import QtQuick

// Who uses a control, when it is not the mouse or the keyboard: a small tag
// over it. Above a button, in its middle; on the top edge of a field, at the
// right, where it hides nothing of the text. The control says when. Under a
// button that has no room above it (the top bar's: QA pass 38 saw the tag cut
// by the window's top).
Rectangle {
    id: tagBox

    // On the control's top edge (a field) and not above it (a button).
    property bool onEdge: false
    // How far it is from the button, above or under.
    readonly property real away: Theme.outlineGap + Theme.litBorder + Theme.space4
    // Asked again each time it shows: a place in the window tells nobody
    // when it changes.
    readonly property bool under: visible && !onEdge
                                  && parent.mapToItem(null, 0, 0).y < height + away

    x: onEdge ? parent.width - width - Theme.space8 : (parent.width - width) / 2
    y: onEdge ? -height / 2 : under ? parent.height + away : -height - away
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
