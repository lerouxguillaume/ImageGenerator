import QtQuick
import ImageGenerator

// The assistant's press of the control this is put in: while the hand is on
// the control of that name it is outlined and tagged, it shrinks and comes
// back while a ring leaves it. What the press runs is the control's command,
// by the window's Commands; a control that has none (`own`) is told the
// moment to click by `fired`. A control without a name is never pressed.
Item {
    id: press

    // The control's name for the assistant ("create.generate").
    property string name
    property real corner: Theme.radiusControl
    // The control acts itself at the end of the press: it has no command.
    property bool own: true
    // Never on a control that is not offered: the hand's press of it is
    // answered by nothing, and the log says so.
    readonly property bool active: name.length > 0 && Hand.control === name && parent.enabled
    signal fired()

    anchors.fill: parent

    Rectangle {
        visible: press.active
        anchors.fill: parent
        anchors.margins: -(Theme.outlineGap + Theme.litBorder)
        radius: press.corner + Theme.outlineGap + Theme.litBorder
        color: "transparent"
        border.color: Theme.accentLit
        border.width: Theme.litBorder
    }
    Rectangle {
        id: ring

        property real grown: 0

        visible: opacity > 0
        opacity: 0
        anchors.fill: parent
        anchors.margins: -grown
        radius: press.corner + grown
        color: "transparent"
        border.color: Theme.accentLit
        border.width: grown
    }
    AssistantTag { visible: press.active }

    onActiveChanged: if (active) motion.restart()
    ParallelAnimation {
        id: motion

        SequentialAnimation {
            NumberAnimation {
                target: press.parent; property: "scale"
                to: Theme.pressScale
                duration: Theme.pressInMs
                easing.type: Easing.OutQuad
            }
            NumberAnimation {
                target: press.parent; property: "scale"
                to: 1
                duration: Theme.pressOutMs
                easing.type: Easing.OutQuad
            }
        }
        NumberAnimation {
            target: ring; property: "grown"
            from: 0
            to: Theme.ringGrow
            duration: Theme.ringMs
            easing.type: Easing.OutQuad
        }
        NumberAnimation {
            target: ring; property: "opacity"
            from: Theme.ringOpacity
            to: 0
            duration: Theme.ringMs
            easing.type: Easing.OutQuad
        }
    }
    Connections {
        target: Hand
        function onFire(name) {
            if (name !== press.name || !press.parent.enabled || !press.parent.visible) return
            Hand.took(name)
            if (press.own) press.fired()
        }
    }
}
