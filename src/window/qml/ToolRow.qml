import QtQuick
import ImageGenerator

// The row above the image: what is shown, or the image the runs start from
// with how much of it may change. In a narrow window it goes on a second line.
Item {
    id: row

    required property ImageTools tools
    required property ShownImage shown
    required property RunSettings run
    required property Guide guide
    required property RegionBoxes regions
    // The tool in hand has options of its own here.
    readonly property bool options: tools.paint || tools.extend || tools.regions
    // What is said of the image the runs start from; not with Guide in hand,
    // whose picture is another one.
    readonly property bool redraws: tools.redraws && !tools.guide
    // The file shown is what is looked at, and not a run.
    property bool atFile: true

    implicitHeight: Math.max(Theme.contextBarHeight, flow.implicitHeight + 2 * Theme.space8)

    // As high as the controls beside it.
    component Words: Text {
        height: Theme.control
        verticalAlignment: Text.AlignVCenter
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
    }

    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: Theme.hairline
        color: Theme.lineSoft
    }
    Flow {
        id: flow
        anchors.left: parent.left
        anchors.leftMargin: Theme.space16
        anchors.right: stop.visible ? stop.left : parent.right
        anchors.rightMargin: Theme.space16
        anchors.top: parent.top
        anchors.topMargin: Theme.space8
        spacing: Theme.space12

        Words {
            visible: !row.tools.redraws && !row.tools.guide && !row.tools.regions && row.atFile && text.length > 0
            width: Math.min(implicitWidth, flow.width)
            elide: Text.ElideMiddle
            text: row.shown.name
            color: Theme.text
        }
        Words {
            visible: !row.tools.redraws && !row.tools.guide && !row.tools.regions && row.atFile && text.length > 0
            text: row.shown.sizeText
        }
        StripTile {
            visible: row.redraws
            width: Theme.control
            height: Theme.control
            current: row.tools.sourceShown
            controlName: "create.source"
            Accessible.name: "The image it starts from"
            onClicked: Commands.run("create.source")

            Image {
                anchors.fill: parent
                source: row.tools.source
                sourceSize.width: 2 * Theme.stripTile
                fillMode: Image.PreserveAspectCrop
                autoTransform: true
                asynchronous: true
                mipmap: true
            }
        }
        Words {
            visible: row.redraws && !row.options
            width: Math.min(implicitWidth, flow.width, Theme.menuWidth)
            elide: Text.ElideMiddle
            text: row.tools.sourceShown ? "Starting from this image" : "Starting from " + row.tools.sourceName
            color: Theme.text
        }
        PaintOptions {
            visible: row.tools.paint
            // Beside the source; in a narrow window, under it.
            width: Math.min(oneLine, flow.width > 2 * Theme.menuWidth
                                     ? flow.width - Theme.control - flow.spacing : flow.width)
            tools: row.tools
        }
        ExtendOptions {
            visible: row.tools.extend
            width: Math.min(oneLine, flow.width > 2 * Theme.menuWidth
                                     ? flow.width - Theme.control - flow.spacing : flow.width)
            tools: row.tools
        }
        GuideOptions {
            visible: row.tools.guide
            width: Math.min(oneLine, flow.width)
            guide: row.guide
        }
        RegionOptions {
            visible: row.tools.regions
            room: flow.width > 2 * Theme.menuWidth && row.redraws ? flow.width - Theme.control - flow.spacing
                                                                  : flow.width
            width: Math.min(oneLine, room)
            regions: row.regions
        }
        // The words go with their slider, on whichever line.
        Row {
            visible: row.redraws
            spacing: flow.spacing

            Words { text: row.options ? "Change" : "How much may change" }
            Item {
                width: amount.width
                height: Theme.control

                Slider {
                    id: amount
                    anchors.verticalCenter: parent.verticalCenter
                    width: row.options ? Theme.sliderShortWidth : implicitWidth
                    name: "How much may change"
                    controlName: "create.change"
                    min: row.tools.changeMin
                    max: row.tools.changeMax
                    step: row.tools.changeStep
                    value: row.tools.change
                    onEdited: (value) => row.tools.change = value
                }
            }
        }
        // Noise it starts from is not all taken away under that (edit::Session).
        Words {
            visible: row.tools.paint && row.tools.noiseStays
            text: "Grainy under 0.9"
            color: Theme.warn
        }
        // A guide is never on unseen.
        Item {
            visible: row.guide.active && !row.tools.guide
            width: guided.implicitWidth
            height: Theme.control

            Chip {
                id: guided
                anchors.verticalCenter: parent.verticalCenter
                text: row.guide.chipText
                checked: true
                cross: true
                command: "create.guideremove"
            }
        }
        // Nor are the regions.
        Item {
            visible: row.regions.count > 0 && !row.tools.regions
            width: boxed.implicitWidth
            height: Theme.control

            Chip {
                id: boxed
                anchors.verticalCenter: parent.verticalCenter
                text: row.regions.chipText
                checked: true
                cross: true
                command: "create.regionsclear"
            }
        }
        Item {
            visible: row.run.keeps
            width: kept.implicitWidth
            height: Theme.control

            Chip {
                id: kept
                anchors.verticalCenter: parent.verticalCenter
                text: "Composition kept"
                checked: true
                cross: true
                command: "create.keep"
                // The Keep of the toolbar has the name.
                controlName: ""
            }
        }
    }
    PushButton {
        id: stop
        visible: row.redraws
        anchors.right: parent.right
        anchors.rightMargin: Theme.space16
        anchors.top: flow.top
        text: "Stop"
        look: PushButton.Look.Ghost
        command: "create.stopredraw"
    }
}
