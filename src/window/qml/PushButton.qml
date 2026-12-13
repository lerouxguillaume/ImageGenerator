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

    implicitWidth: label.implicitWidth + 2 * Theme.space12
    implicitHeight: Theme.control
    radius: Theme.radiusControl
    color: !enabled ? Theme.raised
         : pointer.pressed || assisted ? Theme.selected
         : primary ? Theme.accent
         : pointer.containsMouse ? Theme.hover : Theme.raised
    border.color: assisted ? Theme.accentLit : (primary && enabled) ? Theme.accent : Theme.line
    border.width: assisted ? Theme.litBorder : Theme.hairline
    Accessible.role: Accessible.Button
    Accessible.name: label.text

    Behavior on color { ColorAnimation { duration: Theme.hoverMs } }

    Text {
        id: label
        anchors.centerIn: parent
        color: !button.enabled ? Theme.textDim
             : button.assisted ? Theme.accentLit
             : button.primary ? Theme.textBright : Theme.text
        font.pixelSize: Theme.textBody
    }
    MouseArea {
        id: pointer
        anchors.fill: parent
        hoverEnabled: true
        onClicked: button.clicked()
    }
    // Who presses, when it is not the mouse.
    AssistantTag { visible: button.assisted }
    Connections {
        target: Hand
        function onFire(name) {
            if (name !== button.controlName || !button.enabled || !button.visible) return
            Hand.took(name)
            button.clicked()
        }
    }
}
