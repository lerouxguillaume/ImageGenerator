import QtQuick
import ImageGenerator

// What Regions offers in the row above the image: the layouts, the text of
// the box selected, and what the boxes cost. It wraps in the width it is
// given; `oneLine` is what it would take.
Flow {
    id: options

    required property RegionBoxes regions
    // The most it can be given: what is in it is never wider.
    required property real room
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

    // The field shows the text of the box selected, and gives it at each
    // letter: Generate takes what is written there, the keyboard in it or not.
    function read() {
        if (field.text === regions.text) return
        field.text = regions.text
        field.before = field.text
    }
    Component.onCompleted: read()

    Connections {
        target: options.regions

        function onChanged() { options.read() }
        function onDrawn() { field.forceActiveFocus() }
    }

    Item {
        width: layouts.width
        height: Math.max(Theme.control, layouts.implicitHeight)

        Flow {
            id: layouts

            readonly property real inLine: {
                let sum = -spacing
                for (const chip of visibleChildren) sum += chip.width + spacing
                return sum
            }

            anchors.verticalCenter: parent.verticalCenter
            width: Math.min(inLine, options.room)
            spacing: Theme.space4

            Repeater {
                model: options.regions.layouts

                Chip {
                    required property string modelData
                    required property int index

                    text: modelData
                    onClicked: Commands.run("create.regionlayout", options.regions.layoutNameAt(index))
                }
            }
        }
        AssistantPress {
            name: "create.regionlayout"
            corner: Theme.controlChip / 2
            own: false
        }
    }
    Words {
        visible: options.regions.selected < 0
        text: options.regions.count === 0 ? "Or draw a box on the image"
            : options.regions.full ? "Click a box to write its text" : "Click a box to write its text, or draw another"
    }
    // The number goes with its field, on whichever line.
    Row {
        visible: options.regions.selected >= 0
        spacing: Theme.space6

        Words {
            text: options.regions.selected + 1
            color: Theme.text
        }
        Item {
            width: field.width
            height: Theme.control

            Field {
                id: field
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, options.room - 2 * Theme.control)
                small: true
                name: "What is drawn in this box"
                controlName: "create.regiontext"
                onTextChanged: if (options.regions.selected >= 0) options.regions.text = text
            }
        }
        IconButton {
            side: Theme.control
            path: Icons.x
            tip: "Remove this box"
            tipSide: Tooltip.Side.Below
            command: "create.regionremove"
        }
    }
    Words {
        visible: text.length > 0
        text: options.regions.costText
    }
    PushButton {
        visible: options.regions.count > 1
        text: "Remove all"
        look: PushButton.Look.Ghost
        command: "create.regionsclear"
    }
}
