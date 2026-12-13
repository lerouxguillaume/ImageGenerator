import QtQuick
import QtQuick.Effects
import ImageGenerator

// The assistant's typing into the field this is put in: while the hand is on
// the field of that name it glows and is tagged, and `typed` gives what the
// field holds now, as the text fills, then `ended`. A field without a name
// is never typed into.
Item {
    id: typing

    // The field's name for the assistant ("create.prompt").
    property string name
    property real corner: Theme.radiusField
    readonly property bool active: name.length > 0 && Hand.control === name && parent.enabled
    signal typed(string text)
    signal ended()

    anchors.fill: parent
    onActiveChanged: if (!active) ended()

    // The light, behind the field.
    RectangularShadow {
        anchors.fill: parent
        z: -1
        radius: typing.corner
        blur: Theme.glowBlur
        spread: Theme.litBorder
        color: Theme.glow
        opacity: typing.active ? 1 : 0

        Behavior on opacity { NumberAnimation { duration: Theme.focusMs } }
    }
    AssistantTag {
        visible: typing.active
        onEdge: true
    }
    Connections {
        target: Hand
        function onTyped(name, text) {
            if (name !== typing.name || !typing.parent.enabled || !typing.parent.visible) return
            Hand.took(name)
            typing.typed(text)
        }
    }
}
