import QtQuick
import ImageGenerator

// What Paint offers in the row above the image: the brush, what was painted,
// what that area starts from and its soft edge. It wraps in the width it is
// given; `oneLine` is what it would take.
Flow {
    id: options

    required property ImageTools tools
    readonly property real oneLine: {
        let sum = -spacing
        for (const item of visibleChildren) sum += item.width + spacing
        return sum
    }

    spacing: Theme.space10

    // A control lower than the row, in its middle.
    component Middle: Item {
        default property alias content: place.data
        property Item of

        width: of ? of.width : 0
        height: Theme.control

        Item {
            id: place
            width: parent.width
            height: parent.of ? parent.of.height : 0
            anchors.verticalCenter: parent.verticalCenter
        }
    }

    // A colour, shown and typed.
    component HexColour: Row {
        id: pair

        property color shown
        property string hex
        property string controlName
        signal typed(string text)

        spacing: Theme.space6

        Rectangle {
            width: Theme.controlSmall
            height: Theme.controlSmall
            radius: Theme.radiusSmall
            color: pair.shown
            border.width: Theme.hairline
            border.color: Theme.lineStrong
        }
        Field {
            id: digits
            width: Theme.hexFieldWidth
            small: true
            name: "Six hex digits"
            controlName: pair.controlName
            text: pair.hex
            onCommitted: (written) => {
                pair.typed(written)
                // The one way it is written, whatever was typed.
                digits.text = pair.hex
                digits.before = pair.hex
            }
        }
    }

    Middle {
        of: mode

        SegmentedControl {
            id: mode
            width: implicitWidth
            choices: ["Paint", "Erase"]
            commands: ["create.brush", "create.erase"]
            current: options.tools.erases ? 1 : 0
        }
    }
    Middle {
        of: size

        Slider {
            id: size
            width: Theme.sliderShortWidth
            name: "Brush size"
            controlName: "create.brushsize"
            min: options.tools.brushMin
            max: options.tools.brushMax
            step: options.tools.brushStep
            value: options.tools.brushSize
            onEdited: (value) => options.tools.brushSize = value

            HoverHandler { id: overSize }
            Tooltip {
                side: Tooltip.Side.Below
                visible: overSize.hovered
                text: "Brush size  " + Commands.keysOf("create.smallerbrush") + "  "
                      + Commands.keysOf("create.largerbrush")
            }
        }
    }
    // A result is shown, and not the image the area is painted on: a stroke
    // goes on from it, and the way back to the area is in the place of what
    // undoes it.
    PushButton {
        visible: !options.tools.sourceShown
        text: "Show the source"
        command: "create.source"
        controlName: ""
    }
    IconButton {
        visible: options.tools.sourceShown
        side: Theme.control
        path: Icons.undo
        tip: "Undo the last stroke  " + Commands.keysOf("create.undostroke")
        tipSide: Tooltip.Side.Below
        command: "create.undostroke"
    }
    PushButton {
        visible: options.tools.sourceShown
        text: "Clear"
        look: PushButton.Look.Ghost
        command: "create.clearpaint"
    }
    Middle {
        of: from

        Chip {
            id: from
            text: options.tools.fills[options.tools.fill] ?? ""
            arrow: true
            controlName: "create.fill"
            acts: false
            onClicked: fills.toggle()

            Menu {
                id: fills
                choices: options.tools.fills
                current: options.tools.fill
                onPicked: (index) => Commands.run("create.fill", options.tools.fillNameAt(index))
            }
        }
    }
    Middle {
        visible: options.tools.fillIsColour
        of: colour

        HexColour {
            id: colour
            shown: options.tools.fillShown
            hex: options.tools.fillColour
            controlName: "create.fillcolour"
            onTyped: (text) => options.tools.setFillColour(text)
        }
    }
    IconButton {
        side: Theme.control
        path: Icons.feather
        tip: edge.visible ? "" : "Soft edge: " + (options.tools.softAuto ? "Auto" : options.tools.softEdge + " px")
        tipSide: Tooltip.Side.Below
        checked: edge.visible
        controlName: "create.softedge"
        onClicked: edge.toggle()

        Popover {
            id: edge

            Text {
                text: "Soft edge, in pixels"
                color: Theme.textMuted
                font.pixelSize: Theme.textLabel
            }
            Slider {
                width: parent.width
                name: "Soft edge"
                whole: true
                min: 0
                max: options.tools.softMost
                step: 1
                value: options.tools.softEdge
                onEdited: (value) => Commands.run("create.softedge", String(value))
            }
            TickBox {
                x: -sidePadding
                text: "Auto, by the image's size"
                ticked: options.tools.softAuto
                onClicked: Commands.run("create.softedge", ticked ? String(options.tools.softEdge) : "auto")
            }
        }
    }
    IconButton {
        side: Theme.control
        path: Icons.palette
        tip: recolour.visible ? "" : "Recolour the painted area"
        tipSide: Tooltip.Side.Below
        checked: recolour.visible
        onClicked: recolour.toggle()

        Popover {
            id: recolour

            Text {
                width: parent.width
                text: "Recolour: a new image, the folds and the light kept"
                wrapMode: Text.Wrap
                color: Theme.textMuted
                font.pixelSize: Theme.textLabel
            }
            HexColour {
                shown: options.tools.recolourShown
                hex: options.tools.recolour
                controlName: "create.recolourcolour"
                onTyped: (text) => options.tools.setRecolour(text)
            }
            PushButton {
                id: go
                text: "Recolour"
                look: PushButton.Look.Primary
                command: "create.recolour"
            }
            Text {
                visible: go.whyNot.length > 0
                width: parent.width
                text: go.whyNot
                wrapMode: Text.Wrap
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
            }
        }
    }
}
