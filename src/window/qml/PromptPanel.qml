import QtQuick
import ImageGenerator

// The right panel of Create: the prompt, the model, the size, Fine-tune, and
// Generate at its foot, always in sight: what is above it scrolls in a low
// window.
Rectangle {
    id: panel

    required property PromptDraft draft
    required property JobQueue jobs
    required property ModelChoice model
    required property RunSettings run
    required property LoraChoice loras
    required property ImageTools tools
    required property Guide guide
    required property RegionBoxes regions

    width: Theme.panelWidth
    color: Theme.side

    component Label: Text {
        color: Theme.textMuted
        font.pixelSize: Theme.textLabel
    }
    component Figure: Text {
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
    }

    // The margins are inside what scrolls: an outline a little off a control
    // is not cut.
    Flickable {
        id: scroll
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: foot.top
        contentHeight: column.implicitHeight + 2 * Theme.space16
        interactive: contentHeight > height
        // By the wheel: a drag is a selection in a text, or a slider's.
        acceptedButtons: Qt.NoButton
        boundsBehavior: Flickable.StopAtBounds
        clip: true

        Column {
            id: column
            x: Theme.space16
            y: Theme.space16
            width: scroll.width - 2 * Theme.space16
            spacing: Theme.space16

            PromptFields {
                width: parent.width
                draft: panel.draft
            }
            Column {
                width: parent.width
                spacing: Theme.space8

                Label { text: "Model" }
                ModelButton {
                    width: parent.width
                    names: panel.model.names
                    families: panel.model.families
                    current: panel.model.current
                    none: "No model yet"
                    enabled: panel.model.current >= 0
                    controlName: "create.model"
                    onPicked: (row) => Commands.run("create.model", panel.model.idAt(row))
                }
                LoraPicker {
                    width: parent.width
                    visible: panel.model.current >= 0
                    loras: panel.loras
                    draft: panel.draft
                }
            }
            Column {
                width: parent.width
                spacing: Theme.space8

                Item {
                    width: parent.width
                    height: sizeLabel.height

                    Label { id: sizeLabel; text: "Size" }
                    Figure { anchors.right: parent.right; text: panel.run.sizeText }
                }
                SegmentedControl {
                    width: parent.width
                    choices: panel.run.sizes
                    current: panel.run.size
                    enabled: (Commands.why["create.size"] ?? "").length === 0
                    controlName: "create.size"
                    onPicked: (index) => Commands.run("create.size", panel.run.sizes[index])
                }
                Figure {
                    visible: text.length > 0
                    text: Commands.why["create.size"] ?? ""
                }
            }
            Column {
                width: parent.width
                spacing: Theme.space8
                visible: panel.run.given.length > 0

                Label { text: "From the image" }
                Flow {
                    width: parent.width
                    spacing: Theme.space6

                    Repeater {
                        model: panel.run.given

                        Chip {
                            required property int index
                            required property string modelData

                            text: modelData
                            cross: true
                            controlName: ""
                            onClicked: Commands.run("create.dropgiven", panel.run.givenIdAt(index))
                        }
                    }
                }
            }
            Column {
                width: parent.width
                spacing: Theme.space8

                Item {
                    width: parent.width
                    height: fold.height

                    PushButton {
                        id: fold
                        // Its text in line with the labels above it.
                        x: -sidePadding
                        text: panel.run.tuneOpen ? "− Fine-tune" : "+ Fine-tune"
                        command: "create.tune"
                        look: PushButton.Look.Ghost
                        size: PushButton.Size.Small
                    }
                    Figure {
                        visible: !panel.run.tuneOpen
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        text: panel.run.tuneText
                    }
                }
                Column {
                    visible: panel.run.tuneOpen
                    width: parent.width
                    spacing: Theme.space8

                    Label { text: "Steps" }
                    Slider {
                        width: parent.width
                        name: "Steps"
                        controlName: "create.steps"
                        whole: true
                        min: panel.run.stepsMin
                        max: panel.run.stepsMax
                        step: panel.run.stepsStep
                        value: panel.run.steps
                        onEdited: (value) => panel.run.steps = value
                    }
                    Label { text: "Guidance" }
                    Slider {
                        width: parent.width
                        name: "Guidance"
                        controlName: "create.guidance"
                        min: panel.run.guidanceMin
                        max: panel.run.guidanceMax
                        step: panel.run.guidanceStep
                        value: panel.run.guidance
                        onEdited: (value) => panel.run.guidance = value
                    }
                    Item {
                        width: parent.width
                        height: reuse.height

                        Label {
                            anchors.verticalCenter: parent.verticalCenter
                            text: "Seed"
                        }
                        PushButton {
                            id: reuse
                            anchors.right: parent.right
                            // Its text in line with the field under it.
                            anchors.rightMargin: -sidePadding
                            text: "Use this image's seed"
                            look: PushButton.Look.Ghost
                            size: PushButton.Size.Small
                            command: "create.useseed"
                            controlName: ""
                        }
                    }
                    Item {
                        width: parent.width
                        height: seed.height

                        Field {
                            id: seed
                            anchors.left: parent.left
                            anchors.right: unlock.visible ? unlock.left : parent.right
                            anchors.rightMargin: unlock.visible ? Theme.space6 : 0
                            name: "Random"
                            Accessible.name: "Seed"
                            controlName: "create.seed"
                            onCommitted: (typed) => {
                                panel.run.setSeed(typed)
                                show()
                            }
                            // As it is typed, for a run asked by its keys
                            // meanwhile; Escape's text too.
                            onTextChanged: if (activeFocus) panel.run.setSeed(text)
                            Component.onCompleted: show()

                            // The seed that is locked, whatever was typed.
                            function show() {
                                text = panel.run.seed
                                before = text
                            }
                            Connections {
                                target: panel.run

                                // Not while another one is being typed.
                                function onChanged() { if (!seed.activeFocus || seed.text === seed.before) seed.show() }
                            }
                        }
                        IconButton {
                            id: unlock
                            visible: panel.run.seedLocked
                            anchors.right: parent.right
                            anchors.verticalCenter: seed.verticalCenter
                            side: Theme.controlField
                            path: Icons.x
                            tip: "Random seed for each run"
                            command: "create.randomseed"
                            controlName: ""
                        }
                    }
                    TickBox {
                        // Its mark in line with the labels above it.
                        x: -sidePadding
                        text: "Sharpen during the run (latent)"
                        ticked: panel.run.sharpens
                        command: "create.sharpenrun"
                    }
                }
            }
        }
    }
    Column {
        id: foot
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: Theme.space16
        topPadding: Theme.space12
        spacing: Theme.space8

        Row {
            width: parent.width

            PushButton {
                id: generate
                width: parent.width - counter.width
                // A press during a run adds a request behind it.
                text: panel.tools.runName
                      + (panel.jobs.waiting > 0 ? " · " + panel.jobs.waiting + " waiting" : "")
                command: "create.generate"
                look: PushButton.Look.Primary
                size: PushButton.Size.Large
                joined: true
            }
            CountButton {
                id: counter
                count: panel.run.images
                most: panel.run.imagesMost
                listed: panel.run.imagesListed
                sheet: panel.run.sheet
                faint: !generate.enabled
                controlName: "create.count"
                onPicked: (count) => Commands.run("create.count", String(count))
                onSheetAsked: Commands.run("create.sheet")
            }
        }
        Figure {
            width: parent.width
            visible: text.length > 0
            // Why Generate waits, but for an empty prompt, which is seen.
            text: panel.jobs.whyNot || panel.tools.whyNotRun || panel.guide.whyNotRun || panel.regions.whyNotRun
            wrapMode: Text.Wrap
        }
    }
}
