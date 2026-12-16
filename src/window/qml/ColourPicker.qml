import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// A colour chosen by eye: a square (how strong, how light), the hue under it,
// and colours ready for a click. Where the handles are is colour::Pick's. The
// square and the bar take no key, as a slider's track: the ready colours do,
// and the field of hex digits that goes with the picker.
Column {
    id: picker

    // The colour as its owner holds it, in six hex digits.
    property string hex
    // Another one was chosen here.
    signal picked(string hex)

    spacing: Theme.space8

    onHexChanged: rule.hex = hex
    Component.onCompleted: rule.hex = hex

    ColourPick { id: rule }

    // What a drag left, when it is another colour.
    function give() { if (rule.hex !== hex) picked(rule.hex) }

    // Where the colour is: light, with a dark line to be seen on white.
    component Handle: Rectangle {
        width: Theme.pickHandle
        height: Theme.pickHandle
        radius: height / 2
        border.width: Theme.litBorder
        border.color: Theme.pickWhite

        Rectangle {
            anchors.fill: parent
            anchors.margins: -Theme.hairline
            radius: height / 2
            color: "transparent"
            border.width: Theme.hairline
            border.color: Theme.scrim
        }
    }

    Item {
        id: square
        width: parent.width
        height: Theme.pickSquare
        Accessible.role: Accessible.ColorChooser
        Accessible.name: "Strength and light"

        Rectangle {
            anchors.fill: parent
            radius: Theme.radiusSmall
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0; color: Theme.pickWhite }
                GradientStop { position: 1; color: rule.pure }
            }
        }
        Rectangle {
            anchors.fill: parent
            radius: Theme.radiusSmall
            gradient: Gradient {
                GradientStop { position: 0; color: "transparent" }
                GradientStop { position: 1; color: Theme.pickBlack }
            }
        }
        Handle {
            x: rule.strength * square.width - width / 2
            y: (1 - rule.light) * square.height - height / 2
            color: rule.shown
        }
        MouseArea {
            function dragTo(mouse) {
                rule.dragSquare(mouse.x / width, 1 - mouse.y / height)
                picker.give()
            }

            anchors.fill: parent
            cursorShape: Qt.CrossCursor
            preventStealing: true
            onPressed: (mouse) => dragTo(mouse)
            onPositionChanged: (mouse) => { if (pressed) dragTo(mouse) }
        }
    }
    Item {
        id: bar
        width: parent.width
        height: Theme.pickHandle
        Accessible.role: Accessible.Slider
        Accessible.name: "Hue"

        // The handle stays whole at both ends, as a slider's.
        readonly property real run: width - Theme.pickHandle

        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            height: Theme.pickBar
            radius: height / 2
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0 / 6; color: rule.hueAt(0 / 6) }
                GradientStop { position: 1 / 6; color: rule.hueAt(1 / 6) }
                GradientStop { position: 2 / 6; color: rule.hueAt(2 / 6) }
                GradientStop { position: 3 / 6; color: rule.hueAt(3 / 6) }
                GradientStop { position: 4 / 6; color: rule.hueAt(4 / 6) }
                GradientStop { position: 5 / 6; color: rule.hueAt(5 / 6) }
                GradientStop { position: 6 / 6; color: rule.hueAt(6 / 6) }
            }
        }
        Handle {
            x: rule.hue * bar.run
            color: rule.pure
        }
        MouseArea {
            function dragTo(x) {
                rule.dragHue((x - Theme.pickHandle / 2) / bar.run)
                picker.give()
            }

            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            preventStealing: true
            onPressed: (mouse) => dragTo(mouse.x)
            onPositionChanged: (mouse) => { if (pressed) dragTo(mouse.x) }
        }
    }
    Row {
        spacing: Theme.space4

        Repeater {
            model: rule.ready

            T.AbstractButton {
                id: one
                required property var modelData
                readonly property bool current: rule.hex === modelData.hex

                implicitWidth: Theme.pickReady
                implicitHeight: Theme.pickReady
                hoverEnabled: true
                focusPolicy: Qt.StrongFocus
                Accessible.name: modelData.name
                Accessible.checked: current
                onClicked: {
                    rule.hex = modelData.hex
                    picker.give()
                }
                Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
                Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

                background: Rectangle {
                    radius: Theme.radiusTiny
                    color: one.modelData.shown
                    border.width: one.current ? Theme.litBorder : Theme.hairline
                    border.color: one.current || one.hovered ? Theme.textBright : Theme.lineStrong
                }
                HoverHandler { cursorShape: Qt.PointingHandCursor }
                Tooltip {
                    text: one.modelData.name
                    side: Tooltip.Side.Below
                    visible: one.hovered
                }
                FocusRing {
                    visible: one.visualFocus
                    corner: Theme.radiusTiny
                }
            }
        }
    }
}
