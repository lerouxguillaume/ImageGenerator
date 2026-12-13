import QtQuick

// The outline of the control the keyboard is on (shown after a Tab, not after
// a click), a little off it. The control gives its own corner.
Rectangle {
    property real corner: Theme.radiusControl

    anchors.fill: parent
    anchors.margins: -(Theme.outlineGap + Theme.litBorder)
    radius: corner + Theme.outlineGap + Theme.litBorder
    color: "transparent"
    border.color: Theme.accentFocus
    border.width: Theme.litBorder
}
