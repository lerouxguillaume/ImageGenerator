import QtQuick

// The empty places of a window, under everything else: a click there takes
// the keyboard out of the field it was in, as a click on an empty place of a
// web page does. It is put first in the window, or first in what scrolls.
MouseArea {
    anchors.fill: parent
    onPressed: forceActiveFocus()
}
