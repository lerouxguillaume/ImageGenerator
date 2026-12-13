import QtQuick
import ImageGenerator

// A button with a text: four looks, three sizes. Under the mouse and held
// down it changes colour; not offered, it is faint and answers nothing. With
// a name, the assistant can press it: it is then outlined and tagged, it
// shrinks and comes back while a ring leaves it, and what fires is this
// button's own click.
Rectangle {
    id: button

    enum Look { Plain, Primary, Danger, Ghost }
    enum Size { Small, Normal, Large }

    property alias text: label.text
    property int look: PushButton.Look.Plain
    property int size: PushButton.Size.Normal
    // Its name for the assistant ("create.generate"); empty: it has none.
    property string controlName
    readonly property bool assisted: controlName.length > 0 && Hand.control === controlName
    signal clicked()

    readonly property bool filled: look === PushButton.Look.Primary || look === PushButton.Look.Danger
    readonly property color atRest: look === PushButton.Look.Primary ? Theme.accent
                                  : look === PushButton.Look.Danger ? Theme.danger
                                  : look === PushButton.Look.Ghost ? "transparent" : Theme.raised
    readonly property color underMouse: look === PushButton.Look.Primary ? Theme.accentHover
                                      : look === PushButton.Look.Danger ? Theme.dangerHover
                                      : look === PushButton.Look.Ghost ? Theme.raised : Theme.hover
    readonly property color heldDown: look === PushButton.Look.Primary ? Theme.accentPressed
                                    : look === PushButton.Look.Danger ? Theme.dangerPressed : Theme.selected
    readonly property int sidePadding: size === PushButton.Size.Small ? Theme.space8
                                     : size === PushButton.Size.Large ? Theme.space16 : Theme.space12

    implicitWidth: label.implicitWidth + 2 * sidePadding
    implicitHeight: size === PushButton.Size.Small ? Theme.controlChip
                  : size === PushButton.Size.Large ? Theme.controlHero : Theme.control
    radius: size === PushButton.Size.Large ? Theme.radiusField : Theme.radiusControl
    color: pointer.pressed || assisted ? heldDown : pointer.containsMouse ? underMouse : atRest
    border.width: Theme.hairline
    border.color: look !== PushButton.Look.Plain ? "transparent"
                : pointer.containsMouse ? Theme.lineStrong : Theme.line
    opacity: enabled ? 1 : Theme.offOpacity
    Accessible.role: Accessible.Button
    Accessible.name: label.text

    Behavior on color { ColorAnimation { duration: Theme.hoverMs } }

    Text {
        id: label
        anchors.centerIn: parent
        color: button.filled ? Theme.textBright
             : button.look === PushButton.Look.Ghost && !pointer.containsMouse ? Theme.textMuted : Theme.text
        font.pixelSize: button.size === PushButton.Size.Small ? Theme.textLabel
                      : button.size === PushButton.Size.Large ? Theme.textTitle : Theme.textBody
        font.weight: button.look === PushButton.Look.Primary ? Theme.weightStrong : Theme.weightRegular
    }
    MouseArea {
        id: pointer
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: button.clicked()
    }

    // The assistant's press: an outline a little off the button, the tag, and
    // the ring that leaves it.
    Rectangle {
        visible: button.assisted
        anchors.fill: parent
        anchors.margins: -(Theme.outlineGap + Theme.litBorder)
        radius: button.radius + Theme.outlineGap + Theme.litBorder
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
        radius: button.radius + grown
        color: "transparent"
        border.color: Theme.accentLit
        border.width: grown
    }
    AssistantTag { visible: button.assisted }

    onAssistedChanged: if (assisted) press.restart()
    ParallelAnimation {
        id: press

        SequentialAnimation {
            NumberAnimation {
                target: button; property: "scale"
                to: Theme.pressScale
                duration: Theme.pressInMs
                easing.type: Easing.OutQuad
            }
            NumberAnimation {
                target: button; property: "scale"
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
            if (name !== button.controlName || !button.enabled || !button.visible) return
            Hand.took(name)
            button.clicked()
        }
    }
}
