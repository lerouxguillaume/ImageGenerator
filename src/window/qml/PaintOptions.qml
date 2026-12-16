import QtQuick
import QtQuick.Templates as T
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

    // A colour, shown.
    component Swatch: Rectangle {
        width: Theme.controlSmall
        height: Theme.controlSmall
        radius: Theme.radiusSmall
        border.width: Theme.hairline
        border.color: Theme.lineStrong
    }
    // And typed.
    component HexField: Field {
        id: digits

        property string hex
        signal typed(string text)

        // The one way it is written, whatever was typed, also when the picker
        // gave another one.
        function show() {
            text = hex
            before = hex
        }

        width: Theme.hexFieldWidth
        small: true
        name: "Six hex digits"
        onHexChanged: show()
        Component.onCompleted: show()
        onCommitted: (written) => {
            digits.typed(written)
            show()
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

        Row {
            id: colour
            spacing: Theme.space6

            T.AbstractButton {
                id: plain
                implicitWidth: Theme.controlSmall
                implicitHeight: Theme.controlSmall
                hoverEnabled: true
                focusPolicy: Qt.StrongFocus
                Accessible.name: "Choose the colour"
                onClicked: plainPicker.toggle()
                Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
                Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

                background: Swatch {
                    color: options.tools.fillShown
                    border.color: plain.hovered || plainPicker.visible ? Theme.textBright : Theme.lineStrong
                }
                HoverHandler { cursorShape: Qt.PointingHandCursor }
                Tooltip {
                    text: "Choose the colour"
                    side: Tooltip.Side.Below
                    visible: plain.hovered && !plainPicker.visible
                }
                FocusRing {
                    visible: plain.visualFocus
                    corner: Theme.radiusSmall
                }
                Popover {
                    id: plainPicker

                    ColourPicker {
                        width: parent.width
                        hex: options.tools.fillColour
                        onPicked: (hex) => options.tools.setFillColour(hex)
                    }
                }
            }
            HexField {
                hex: options.tools.fillColour
                controlName: "create.fillcolour"
                onTyped: (text) => options.tools.setFillColour(text)
            }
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
            ColourPicker {
                width: parent.width
                hex: options.tools.recolour
                onPicked: (hex) => options.tools.setRecolour(hex)
            }
            Row {
                spacing: Theme.space6

                Swatch { color: options.tools.recolourShown }
                HexField {
                    hex: options.tools.recolour
                    controlName: "create.recolourcolour"
                    onTyped: (text) => options.tools.setRecolour(text)
                }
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
