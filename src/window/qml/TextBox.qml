import QtQuick
import QtQuick.Effects
import ImageGenerator

// A field of several lines, with its name shown while it is empty. Its border
// says where the keyboard is. With a name for the assistant, it can be typed
// into: it then glows and is tagged while its text fills.
Rectangle {
    id: box

    property alias text: edit.text
    property string name
    // Its name for the assistant ("create.prompt"); empty: it has none.
    property string controlName
    readonly property bool assisted: controlName.length > 0 && Hand.control === controlName

    radius: Theme.radiusField
    color: Theme.field
    border.color: assisted ? Theme.accentLit : edit.activeFocus ? Theme.accentFocus : Theme.line
    border.width: assisted ? Theme.litBorder : Theme.hairline
    opacity: enabled ? 1 : Theme.offOpacity

    Behavior on border.color { ColorAnimation { duration: Theme.focusMs } }

    // The assistant's light, behind the field.
    RectangularShadow {
        anchors.fill: parent
        z: -1
        radius: box.radius
        blur: Theme.glowBlur
        spread: Theme.litBorder
        color: Theme.glow
        opacity: box.assisted ? 1 : 0

        Behavior on opacity { NumberAnimation { duration: Theme.focusMs } }
    }
    Text {
        anchors.fill: edit
        visible: edit.text.length === 0
        text: box.name
        color: Theme.textDim
        font.pixelSize: Theme.textBody
    }
    TextEdit {
        id: edit
        anchors.fill: parent
        anchors.margins: Theme.space12
        // The text is cut at the field's edge; the tag, on that edge, is not.
        clip: true
        color: Theme.text
        selectionColor: Theme.selected
        selectedTextColor: Theme.textBright
        font.pixelSize: Theme.textBody
        wrapMode: TextEdit.Wrap
        selectByMouse: true
        activeFocusOnTab: true
        Accessible.name: box.name
    }
    AssistantTag {
        visible: box.assisted
        onEdge: true
    }
    Connections {
        target: Hand
        function onTyped(name, text) {
            if (name !== box.controlName || !box.enabled || !box.visible) return
            Hand.took(name)
            edit.text = text
            edit.cursorPosition = edit.length
        }
    }
}
