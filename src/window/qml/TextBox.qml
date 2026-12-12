import QtQuick

// A field of several lines, with its name shown while it is empty. A first
// form, until the design system has its own.
Rectangle {
    id: box

    property alias text: edit.text
    property string name

    radius: Theme.radius
    color: Theme.window
    border.color: edit.activeFocus ? Theme.accent : Theme.line
    clip: true

    Text {
        anchors.fill: edit
        visible: edit.text.length === 0
        text: box.name
        color: Theme.textDim
        font.pixelSize: Theme.textSize
    }
    TextEdit {
        id: edit
        anchors.fill: parent
        anchors.margins: Theme.gapSmall
        color: Theme.text
        selectionColor: Theme.line
        selectedTextColor: Theme.text
        font.pixelSize: Theme.textSize
        wrapMode: TextEdit.Wrap
        selectByMouse: true
        activeFocusOnTab: true
        Accessible.name: box.name
    }
}
