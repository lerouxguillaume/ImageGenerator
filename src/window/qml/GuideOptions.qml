import QtQuick
import QtQuick.Dialogs
import ImageGenerator

// What Guide offers in the row above the image: the picture, what is read in
// it and how, and how strongly the run follows it. It wraps in the width it is
// given; `oneLine` is what it would take.
Flow {
    id: options

    required property Guide guide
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
    // A chip that opens a list, in the middle of the row.
    component Choice: Item {
        id: choice

        property alias text: chip.text
        property alias choices: list.choices
        property alias current: list.current
        property string controlName
        signal picked(int index)

        width: chip.implicitWidth
        height: Theme.control

        Chip {
            id: chip
            anchors.verticalCenter: parent.verticalCenter
            arrow: true
            controlName: choice.controlName
            acts: false
            onClicked: list.toggle()

            Menu {
                id: list
                onPicked: (index) => choice.picked(index)
            }
        }
    }

    FileDialog {
        id: chooser
        title: "Choose a picture to guide by"
        currentFolder: options.guide.folder
        nameFilters: ["Images (*.png *.jpg *.jpeg *.webp *.bmp)"]
        onAccepted: Commands.run("create.guidepicture", selectedFile.toString())
    }

    StripTile {
        visible: options.guide.hasPicture
        width: Theme.control
        height: Theme.control
        Accessible.name: "The picture it is guided by"
        onClicked: chooser.open()

        Image {
            anchors.fill: parent
            source: options.guide.picture
            sourceSize.width: 2 * Theme.stripTile
            fillMode: Image.PreserveAspectCrop
            autoTransform: true
            asynchronous: true
            mipmap: true
        }
    }
    PushButton {
        text: options.guide.hasPicture ? "Other picture" : "Choose a picture"
        controlName: "create.guidepicture"
        onClicked: chooser.open()
    }
    PushButton {
        text: "Use the image shown"
        look: PushButton.Look.Ghost
        command: "create.guideshown"
    }
    IconButton {
        visible: options.guide.hasPicture
        side: Theme.control
        path: Icons.x
        tip: "Remove the guide"
        tipSide: Tooltip.Side.Below
        command: "create.guideremove"
    }
    Item {
        width: kinds.width
        height: Theme.control

        SegmentedControl {
            id: kinds
            anchors.verticalCenter: parent.verticalCenter
            width: implicitWidth
            choices: options.guide.kinds
            offered: options.guide.kindsThere
            current: options.guide.kind
            controlName: "create.guidekind"
            onPicked: (index) => Commands.run("create.guidekind", options.guide.kindNameAt(index))
        }
    }
    Choice {
        visible: options.guide.nets.length > 1
        text: options.guide.nets[options.guide.net] ?? ""
        choices: options.guide.nets
        current: options.guide.net
        controlName: "create.guidenet"
        onPicked: (index) => Commands.run("create.guidenet", options.guide.netIdAt(index))
    }
    Choice {
        text: options.guide.wayText
        choices: options.guide.ways
        current: options.guide.way
        controlName: "create.guideway"
        onPicked: (index) => Commands.run("create.guideway", options.guide.wayNameAt(index))
    }
    Choice {
        visible: options.guide.detectors.length > 1
        text: options.guide.detectors[options.guide.detector] ?? ""
        choices: options.guide.detectors
        current: options.guide.detector
        controlName: "create.guidedetector"
        onPicked: (index) => Commands.run("create.guidedetector", options.guide.detectorIdAt(index))
    }
    // The words go with their slider, on whichever line.
    Row {
        visible: options.guide.readsEdges
        spacing: options.spacing

        Words { text: "Detail" }
        Item {
            width: detail.width
            height: Theme.control

            Slider {
                id: detail
                anchors.verticalCenter: parent.verticalCenter
                width: Theme.sliderShortWidth
                name: "How many edges are read"
                controlName: "create.guidedetail"
                min: options.guide.detailMin
                max: options.guide.detailMax
                step: options.guide.detailStep
                value: options.guide.detail
                onEdited: (value) => options.guide.detail = value
            }
        }
    }
    Row {
        spacing: options.spacing

        Words { text: "Strength" }
        Item {
            width: strength.width
            height: Theme.control

            Slider {
                id: strength
                anchors.verticalCenter: parent.verticalCenter
                width: Theme.sliderShortWidth
                name: "How strongly it guides"
                controlName: "create.guidestrength"
                min: options.guide.strengthMin
                max: options.guide.strengthMax
                step: options.guide.strengthStep
                value: options.guide.strength
                onEdited: (value) => options.guide.strength = value
            }
        }
    }
    Words {
        visible: options.guide.hasPicture && text.length > 0
        text: options.guide.advice
        color: Theme.warn
    }
}
