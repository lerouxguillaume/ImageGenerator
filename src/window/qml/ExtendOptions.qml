import QtQuick
import ImageGenerator

// What Extend offers in the row above the image: the sides that get more
// room, how much each does, and the size before and after. It wraps in the
// width it is given; `oneLine` is what it would take.
Flow {
    id: options

    required property ImageTools tools
    readonly property real oneLine: {
        let sum = -spacing
        for (const item of visibleChildren) sum += item.width + spacing
        return sum
    }

    spacing: Theme.space10

    // As high as the controls beside it.
    component Words: Text {
        height: Theme.control
        verticalAlignment: Text.AlignVCenter
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
    }

    // Several can be on.
    Item {
        width: sides.width
        height: Theme.control

        Row {
            id: sides
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.space4

            Repeater {
                model: options.tools.sides

                Chip {
                    required property string modelData
                    required property int index

                    text: modelData
                    checked: options.tools.sidesOn[index] ?? false
                    onClicked: Commands.run("create.extendside", options.tools.sideNameAt(index))
                }
            }
        }
        AssistantPress {
            name: "create.extendside"
            corner: Theme.controlChip / 2
            own: false
        }
    }
    // The word goes with its slider, on whichever line.
    Row {
        spacing: options.spacing

        Words { text: "Add" }
        Item {
            width: amount.width
            height: Theme.control

            Slider {
                id: amount
                anchors.verticalCenter: parent.verticalCenter
                width: Theme.sliderShortWidth
                name: "Pixels added on each side"
                controlName: "create.extendamount"
                whole: true
                min: options.tools.extendMin
                max: options.tools.extendMax
                step: options.tools.extendStep
                value: options.tools.extendAmount
                onEdited: (value) => options.tools.extendAmount = value
            }
        }
        Words { text: "px" }
    }
    Words {
        text: options.tools.extendText
        color: Theme.text
    }
    Words {
        visible: text.length > 0
        text: options.tools.extendLimit
        color: Theme.warn
    }
}
