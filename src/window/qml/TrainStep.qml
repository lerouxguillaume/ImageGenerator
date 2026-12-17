pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Dialogs
import QtQuick.Templates as T
import ImageGenerator

// The Train step of the Train screen: on the left the training's fields (its
// name, trigger word, model and the model's original file, what it learns,
// its length) and Start, or the run going on with Stop; on the right the
// checks, a tick or a warning each with the details on hover, and the earlier
// trainings. Start under a name that is taken, Stop, Remove its files and
// Delete each ask once, in place, for a few seconds. Under Start, whether the
// sheet of its files is made at its end (PickPage's). Layout only: what is
// checked, started and removed is TrainPage's.
Item {
    id: step

    required property TrainPage training
    required property PickPage pick

    readonly property string whyNotStart: Commands.why["train.start"] ?? ""

    component Label: Text {
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
        font.weight: Theme.weightMedium
    }

    // ── The fields, and Start ───────────────────────────────────────────────
    Column {
        id: form
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.top: parent.top
        anchors.topMargin: Theme.space24
        width: Theme.trainFormWidth
        spacing: Theme.space16
        enabled: !step.training.running

        Row {
            width: parent.width
            spacing: Theme.space12

            Column {
                width: (parent.width - parent.spacing) / 2
                spacing: Theme.space6
                Label { text: "Name" }
                Field {
                    width: parent.width
                    name: "The LoRA's file name"
                    controlName: "train.name"
                    asTyped: true
                    text: step.training.name
                    onCommitted: (typed) => step.training.setName(typed)
                }
            }
            Column {
                width: (parent.width - parent.spacing) / 2
                spacing: Theme.space6
                Label { text: "Trigger word" }
                Field {
                    width: parent.width
                    name: "The word that calls it"
                    controlName: "train.trigger"
                    asTyped: true
                    text: step.training.trigger
                    onCommitted: (typed) => step.training.setTrigger(typed)
                }
            }
        }
        Column {
            width: parent.width
            spacing: Theme.space6

            Label { text: "Train on" }
            Chip {
                width: Math.min(implicitWidth, parent.width)
                text: step.training.model >= 0 ? step.training.modelName : "No SDXL model"
                arrow: step.training.models.length > 1
                checked: step.training.model >= 0
                acts: false
                onClicked: if (step.training.models.length > 1) models.toggle()

                Menu {
                    id: models
                    width: Theme.menuWideWidth
                    choices: step.training.models
                    current: step.training.model
                    onPicked: (index) => Commands.run("train.model", step.training.modelIdAt(index))
                }
            }
            Item {
                width: parent.width
                height: Math.max(original.implicitHeight, choose.height)

                Text {
                    id: original
                    anchors.left: parent.left
                    anchors.right: choose.left
                    anchors.rightMargin: Theme.space8
                    anchors.verticalCenter: parent.verticalCenter
                    text: step.training.checkpoint
                    color: step.training.checkpointKnown ? Theme.textDim : Theme.warn
                    font.pixelSize: Theme.textLabel
                    elide: Text.ElideMiddle
                    textFormat: Text.PlainText
                }
                PushButton {
                    id: choose
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    size: PushButton.Size.Small
                    text: "Choose…"
                    command: "train.checkpoint"
                }
            }
        }
        Column {
            width: parent.width
            spacing: Theme.space6

            Label { text: "It learns" }
            SegmentedControl {
                choices: ["A character", "An outfit or an object"]
                current: step.training.learns
                controlName: "train.learns"
                onPicked: (index) => Commands.run("train.learns", index === 0 ? "character" : "outfit")
            }
        }
        Column {
            width: parent.width
            spacing: Theme.space6

            Label { text: "Length" }
            Row {
                spacing: Theme.space8

                Field {
                    width: Theme.sliderFieldWidth
                    small: true
                    name: "Steps"
                    controlName: "train.length"
                    asTyped: true
                    text: step.training.length
                    onCommitted: (typed) => step.training.setLength(typed)
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "steps"
                    color: Theme.textDim
                    font.pixelSize: Theme.textBody
                }
            }
            Text {
                width: parent.width
                text: step.training.lengthWhy.length > 0 ? step.training.lengthWhy : step.training.lengthNote
                color: step.training.lengthWhy.length > 0 ? Theme.warn : Theme.textDim
                font.pixelSize: Theme.textLabel
                wrapMode: Text.Wrap
            }
        }
    }

    // Start, or the run.
    Column {
        anchors.left: form.left
        anchors.top: form.bottom
        anchors.topMargin: Theme.space24
        width: form.width
        spacing: Theme.space8
        visible: !step.training.running

        Text {
            width: parent.width
            visible: start.asking
            text: step.training.replaces
            color: Theme.errorText
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
        }
        PushButton {
            id: start
            // Under a name that is taken: once more, while it says so.
            property bool asking: false

            width: parent.width
            size: PushButton.Size.Large
            look: asking ? PushButton.Look.Danger : PushButton.Look.Primary
            text: asking ? "Replace it and start" : "Start training"
            controlName: "train.start"
            enabled: step.whyNotStart.length === 0
            onClicked: {
                if (step.training.replaces.length > 0 && !asking) {
                    asking = true
                    startAgain.restart()
                    return
                }
                asking = false
                Commands.run("train.start")
            }

            Timer {
                id: startAgain
                interval: Theme.askAgainMs
                // Not while the mouse is on it.
                onTriggered: start.hovered ? restart() : start.asking = false
            }
        }
        TickBox {
            text: "Then make the sheet of its files"
            ticked: step.pick.sheetAfter
            onClicked: Commands.run("train.sheetafter", step.pick.sheetAfter ? "off" : "on")
        }
        Text {
            width: parent.width
            visible: step.whyNotStart.length > 0 && !step.training.checking
            text: step.whyNotStart
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
        }
    }
    Column {
        anchors.left: form.left
        anchors.top: form.bottom
        anchors.topMargin: Theme.space24
        width: form.width
        spacing: Theme.space8
        visible: step.training.running

        Text {
            text: "Training " + step.training.runName
            color: Theme.text
            font.pixelSize: Theme.textBody
            font.weight: Theme.weightStrong
        }
        Rectangle {
            width: parent.width
            height: Theme.progressBarHeight
            radius: height / 2
            color: Theme.raised

            Rectangle {
                // Not counted yet: full, and faint.
                width: step.training.runShare < 0 ? parent.width : parent.width * step.training.runShare
                height: parent.height
                radius: parent.radius
                color: Theme.accent
                opacity: step.training.runShare < 0 ? Theme.pulseLow : 1
            }
        }
        Text {
            width: parent.width
            text: step.training.stopping ? "Stopping..." : step.training.runLine
            color: Theme.textSoft
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
        }
        Text {
            text: step.training.runFiles
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
        }
        Text {
            width: parent.width
            visible: stop.asking
            text: "Stop now? The files made so far are kept."
            color: Theme.errorText
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
        }
        Row {
            spacing: Theme.space8

            PushButton {
                id: stop
                property bool asking: false

                look: asking ? PushButton.Look.Danger : PushButton.Look.Plain
                path: Icons.stop
                text: asking ? "Stop" : "Stop…"
                controlName: "train.stop"
                enabled: !step.training.stopping
                onClicked: {
                    if (!asking) {
                        asking = true
                        stopAgain.restart()
                        return
                    }
                    asking = false
                    Commands.run("train.stop")
                }

                Timer {
                    id: stopAgain
                    interval: Theme.askAgainMs
                    // Not while the mouse is on it.
                    onTriggered: stop.hovered ? restart() : stop.asking = false
                }
            }
            PushButton {
                visible: stop.asking
                text: "Keep going"
                onClicked: stop.asking = false
            }
        }
    }

    // ── The checks, and the earlier trainings ───────────────────────────────
    Flickable {
        id: side
        anchors.left: form.right
        anchors.leftMargin: Theme.space24 * 2
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.top: parent.top
        anchors.topMargin: Theme.space24
        anchors.bottom: parent.bottom
        contentHeight: list.height + Theme.space24
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        T.ScrollBar.vertical: sideMark

        Column {
            id: list
            width: side.width
            spacing: Theme.space12

            Item {
                width: parent.width
                height: again.height

                Text {
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                    text: step.training.running ? "Training"
                          : step.training.checking ? "Checking…"
                          : step.whyNotStart.length === 0 ? "Ready to train" : "Not ready"
                    color: Theme.text
                    font.pixelSize: Theme.textTitle
                    font.weight: Theme.weightStrong
                }
                PushButton {
                    id: again
                    anchors.right: parent.right
                    size: PushButton.Size.Small
                    look: PushButton.Look.Ghost
                    text: "Check again"
                    command: "train.check"
                }
            }
            Text {
                width: parent.width
                visible: text.length > 0
                text: step.training.cardLine
                color: Theme.warn
                font.pixelSize: Theme.textLabel
                wrapMode: Text.Wrap
            }
            Repeater {
                model: step.training.running ? [] : step.training.checks

                Item {
                    id: check
                    required property var modelData
                    readonly property bool fine: modelData.mark === "fine"
                    readonly property bool warning: modelData.mark === "warning"
                    readonly property bool blocker: modelData.mark === "blocker"

                    width: list.width
                    height: Math.max(Theme.checkMark, said.implicitHeight)

                    Rectangle {
                        id: dot
                        width: Theme.checkMark
                        height: width
                        radius: width / 2
                        color: check.fine ? Theme.okBack : check.warning ? Theme.warnBack : Theme.errorIconBack

                        Icon {
                            anchors.centerIn: parent
                            size: Theme.iconTiny
                            stroke: Theme.iconStrokeBold
                            path: check.fine ? Icons.check : check.warning ? Icons.alert : Icons.x
                            color: check.fine ? Theme.okText : check.warning ? Theme.warn : Theme.errorText
                        }
                    }
                    Text {
                        id: said
                        anchors.left: dot.right
                        anchors.leftMargin: Theme.space10
                        anchors.right: parent.right
                        anchors.verticalCenter: dot.verticalCenter
                        text: check.modelData.line
                        color: check.blocker ? Theme.errorText : Theme.text
                        font.pixelSize: Theme.textBody
                        wrapMode: Text.Wrap
                        textFormat: Text.PlainText
                    }
                    HoverHandler { id: hover }
                    Tooltip {
                        side: Tooltip.Side.Below
                        text: check.modelData.detail
                        visible: hover.hovered && text.length > 0
                    }
                }
            }
            Text {
                topPadding: Theme.space12
                visible: step.training.runs.length > 0
                text: "Earlier trainings"
                color: Theme.text
                font.pixelSize: Theme.textTitle
                font.weight: Theme.weightStrong
            }
            Repeater {
                model: step.training.runs

                TrainingRow {
                    required property var modelData

                    width: list.width
                    name: modelData.name
                    facts: modelData.facts
                    status: modelData.state
                    canFiles: modelData.canFiles
                    deleteAsk: modelData.deleteAsk
                    filesAsk: modelData.filesAsk
                    other: modelData.other
                    canPick: modelData.canPick
                    onPicked: Commands.run("train.pickrun", modelData.name)
                    onFilesRemoved: Commands.run("train.removefiles", modelData.name)
                    onDeleted: Commands.run("train.delete", modelData.name)
                }
            }
        }
    }
    ScrollMark {
        id: sideMark
        visible: size < 1
        anchors.right: parent.right
        anchors.top: side.top
        anchors.bottom: side.bottom
    }

    // The model's original file.
    FileDialog {
        id: checkpointChooser
        title: "Choose the model's original file"
        nameFilters: ["Models (*.safetensors)"]
        currentFolder: step.training.chooserStart
        onAccepted: step.training.chosenCheckpoint(selectedFile)
        onRejected: step.training.chosenCheckpoint("")
    }
    Connections {
        target: step.training
        function onChoosingChanged() { if (step.training.choosing) checkpointChooser.open() }
    }
}
