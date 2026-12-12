import QtQuick

// A button with a text. A first form, until the design system has its own.
Rectangle {
    id: button

    property alias text: label.text
    property bool primary: false
    signal clicked()

    implicitWidth: label.implicitWidth + 2 * Theme.gap
    implicitHeight: Theme.controlHeight
    radius: Theme.radius
    color: !enabled ? Theme.panel
         : pointer.pressed ? Theme.line
         : primary ? Theme.accent
         : pointer.containsMouse ? Theme.line : Theme.panel
    border.color: primary && enabled ? Theme.accent : Theme.line
    Accessible.role: Accessible.Button
    Accessible.name: label.text

    Behavior on color { ColorAnimation { duration: Theme.pressMs } }

    Text {
        id: label
        anchors.centerIn: parent
        color: !button.enabled ? Theme.textDim : button.primary ? Theme.window : Theme.text
        font.pixelSize: Theme.textSize
    }
    MouseArea {
        id: pointer
        anchors.fill: parent
        hoverEnabled: true
        onClicked: button.clicked()
    }
}
