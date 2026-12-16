import QtQuick
import QtQuick.Templates as T

// Where a long page is, at its right edge: a mark that is dragged to go
// through it. There only when there is more than what is seen.
T.ScrollBar {
    id: bar

    policy: T.ScrollBar.AsNeeded
    visible: size < 1
    minimumSize: height > 0 ? Theme.control / height : 0
    implicitWidth: Theme.scrollMarkWidth + 2 * padding
    padding: Theme.space2

    contentItem: Rectangle {
        implicitWidth: Theme.scrollMarkWidth
        radius: width / 2
        color: bar.pressed ? Theme.textDim : bar.hovered ? Theme.lineStrong : Theme.line

        Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
    }
}
