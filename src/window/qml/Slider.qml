import QtQuick
import ImageGenerator

// A value set by dragging a handle, with a field beside it where the value is
// typed. The rules are not here (slider::Value, through SliderValue): a drag
// goes to a step, a typed value may fall between two, what is not a number
// is put back. The track takes no key: the field does.
Item {
    id: control

    // The range and the step of a drag: on a screen they come from the C++
    // object that knows them, not from the page.
    property alias min: rule.min
    property alias max: rule.max
    property alias step: rule.step
    // Only whole numbers (a count of steps).
    property alias whole: rule.whole
    // How far under min a typed value may go (a LoRA at -0.5).
    property alias below: rule.below
    property alias value: rule.value
    // What the value is, for a screen reader and the field.
    property string name
    // The name of its field for the assistant, who sets a value by typing
    // it; empty: it has none.
    property string controlName
    // The value was changed here, by a drag or by the field.
    signal edited(real value)

    implicitWidth: Theme.sliderWidth + Theme.space8 + Theme.sliderFieldWidth
    implicitHeight: Theme.controlSmall
    opacity: enabled ? 1 : Theme.offOpacity

    SliderValue {
        id: rule
        onChanged: field.text = rule.text
    }

    Item {
        id: track
        anchors.left: parent.left
        anchors.right: field.left
        anchors.rightMargin: Theme.space8
        anchors.verticalCenter: parent.verticalCenter
        height: parent.height
        Accessible.role: Accessible.Slider
        Accessible.name: control.name

        // The handle's middle runs from half a handle after the left end to
        // half a handle before the right one.
        readonly property real run: width - Theme.sliderHandle

        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            height: Theme.sliderTrack
            radius: height / 2
            color: Theme.line

            Rectangle {
                height: parent.height
                radius: parent.radius
                width: handle.x + handle.width / 2
                color: Theme.accentLit
            }
        }
        Rectangle {
            id: handle
            x: rule.position * track.run
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.sliderHandle
            height: Theme.sliderHandle
            radius: height / 2
            color: pointer.pressed || pointer.containsMouse ? Theme.textBright : Theme.textSoft
        }
        MouseArea {
            id: pointer

            function dragTo(x) {
                const before = rule.value
                rule.drag((x - Theme.sliderHandle / 2) / track.run)
                if (rule.value !== before) control.edited(rule.value)
            }

            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            // A drag is the slider's, also in a column that scrolls (QA pass
            // 37: the page moved under a drag that went up a little).
            preventStealing: true
            onPressed: (mouse) => dragTo(mouse.x)
            onPositionChanged: (mouse) => { if (pressed) dragTo(mouse.x) }
        }
    }
    Field {
        id: field
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        width: Theme.sliderFieldWidth
        small: true
        name: control.name
        controlName: control.controlName
        text: rule.text
        onCommitted: (typed) => {
            const before = rule.value
            rule.type(typed)
            // The one way the value is written, whatever was typed ("2,50",
            // "abc", "9" over the range).
            field.text = rule.text
            field.before = rule.text
            if (rule.value !== before) control.edited(rule.value)
        }
    }
}
