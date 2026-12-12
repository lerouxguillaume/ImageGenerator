import QtQuick
import ImageGenerator

// A button with a text. A first form, until the design system has its own.
// With a name, the assistant can press it: it is then shown pressed, lit and
// tagged, and what fires is this button's own click.
Rectangle {
    id: button

    property alias text: label.text
    property bool primary: false
    // Its name for the assistant ("create.generate"); empty: it has none.
    property string controlName
    readonly property bool assisted: controlName.length > 0 && Hand.control === controlName
    signal clicked()

    implicitWidth: label.implicitWidth + 2 * Theme.gap
    implicitHeight: Theme.controlHeight
    radius: Theme.radius
    color: !enabled ? Theme.panel
         : pointer.pressed || assisted ? Theme.line
         : primary ? Theme.accent
         : pointer.containsMouse ? Theme.line : Theme.panel
    border.color: assisted || (primary && enabled) ? Theme.accent : Theme.line
    border.width: assisted ? Theme.litBorder : 1
    Accessible.role: Accessible.Button
    Accessible.name: label.text

    Behavior on color { ColorAnimation { duration: Theme.pressMs } }

    Text {
        id: label
        anchors.centerIn: parent
        color: !button.enabled ? Theme.textDim
             : button.assisted ? Theme.accent
             : button.primary && !pointer.pressed ? Theme.window : Theme.text
        font.pixelSize: Theme.textSize
    }
    MouseArea {
        id: pointer
        anchors.fill: parent
        hoverEnabled: true
        onClicked: button.clicked()
    }
    // Who presses, when it is not the mouse.
    Rectangle {
        visible: button.assisted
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
    Connections {
        target: Hand
        function onFire(name) {
            if (name !== button.controlName || !button.enabled || !button.visible) return
            Hand.took(name)
            button.clicked()
        }
    }
}
