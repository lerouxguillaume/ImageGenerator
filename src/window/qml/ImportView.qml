pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Dialogs
import QtQuick.Templates as T
import ImageGenerator

// The Import view of the Models screen: the file, what it is, Import or
// Cancel, the steps of the run with the checks of the model, and its end.
// Layout only: what each line says, and whether a button is offered, are
// ImportPage's and the commands'.
Item {
    id: view

    required property ImportPage importer

    Flickable {
        id: scroll
        anchors.fill: parent
        anchors.rightMargin: mark.width
        contentHeight: column.implicitHeight + 2 * Theme.space24
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        T.ScrollBar.vertical: mark

        Column {
            id: column
            x: Theme.space24
            y: Theme.space24
            width: Math.min(scroll.width - 2 * Theme.space24, Theme.settingsWidth)
            spacing: Theme.space16

            PushButton {
                look: PushButton.Look.Ghost
                size: PushButton.Size.Small
                path: Icons.left
                text: "Models"
                command: "import.back"
            }
            Text {
                text: "Import a model"
                color: Theme.text
                font.pixelSize: Theme.textHeading
                font.weight: Theme.weightStrong
                Accessible.role: Accessible.Heading
                Accessible.name: text
            }
            Text {
                width: parent.width
                text: "A checkpoint of SD 1.5 or SDXL, or a ControlNet, as a .safetensors file. "
                      + "An SD 1.5 model takes about a minute and a half, an SDXL model about four; "
                      + "the first import sets up Python, which needs the network."
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
                wrapMode: Text.Wrap
            }

            // The file, and what it is.
            Rectangle {
                width: parent.width
                height: fileColumn.implicitHeight + 2 * Theme.space16
                radius: Theme.radiusCard
                color: Theme.card
                border.width: Theme.hairline
                border.color: Theme.lineCard

                Column {
                    id: fileColumn
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: Theme.space16
                    spacing: Theme.space8

                    Item {
                        width: parent.width
                        height: Math.max(fileName.implicitHeight, buttons.height)

                        Text {
                            id: fileName
                            anchors.left: parent.left
                            anchors.right: buttons.left
                            anchors.rightMargin: Theme.space16
                            anchors.verticalCenter: parent.verticalCenter
                            text: view.importer.file.length > 0 ? view.importer.file : "No file chosen"
                            color: view.importer.file.length > 0 ? Theme.text : Theme.textDim
                            font.pixelSize: Theme.textBody
                            elide: Text.ElideMiddle
                            textFormat: Text.PlainText
                        }
                        Row {
                            id: buttons
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: Theme.space8

                            PushButton {
                                text: "Choose…"
                                command: "import.choose"
                            }
                            PushButton {
                                visible: !view.importer.running
                                look: PushButton.Look.Primary
                                text: "Import"
                                command: "import.start"
                            }
                            PushButton {
                                visible: view.importer.running
                                look: PushButton.Look.Danger
                                text: "Cancel"
                                command: "import.cancel"
                            }
                        }
                    }
                    Text {
                        visible: text.length > 0
                        text: view.importer.what
                        color: Theme.accentText
                        font.pixelSize: Theme.textLabel
                        font.weight: Theme.weightMedium
                    }
                    Row {
                        visible: view.importer.file.length > 0 && view.importer.whyNot.length > 0
                        spacing: Theme.space8

                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: view.importer.whyNot
                            color: Theme.warn
                            font.pixelSize: Theme.textLabel
                        }
                        PushButton {
                            visible: view.importer.lora
                            anchors.verticalCenter: parent.verticalCenter
                            look: PushButton.Look.Ghost
                            size: PushButton.Size.Small
                            text: "Open the LoRA folder"
                            onClicked: Commands.run("models.open", "loras")
                        }
                    }
                }
            }

            // The steps of the run, once one has started.
            Column {
                visible: view.importer.started
                width: parent.width
                spacing: Theme.space8

                Repeater {
                    model: view.importer.steps

                    Column {
                        id: step
                        required property var modelData
                        readonly property string mark: modelData.mark
                        // Named through the id: `mark` alone is the scroll bar's.
                        readonly property bool waits: step.mark === "waiting"
                        readonly property bool lit: step.mark === "now"
                        readonly property bool ok: step.mark === "done"
                        readonly property bool wrong: step.mark === "failed"

                        width: column.width
                        spacing: Theme.space4

                        Row {
                            spacing: Theme.space8

                            Icon {
                                anchors.verticalCenter: parent.verticalCenter
                                path: step.mark === "done" ? Icons.check
                                    : step.mark === "failed" || step.mark === "cancelled" ? Icons.x
                                    : step.mark === "now" ? Icons.right : Icons.dot
                                color: step.ok ? Theme.okText : step.wrong ? Theme.errorText
                                     : step.lit ? Theme.accentText : Theme.textDim
                            }
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: step.modelData.name
                                      + (step.mark === "cancelled" ? " (cancelled)" : "")
                                color: step.waits ? Theme.textDim : Theme.text
                                font.pixelSize: Theme.textBody
                                font.weight: step.mark === "now" || step.mark === "failed"
                                             ? Theme.weightStrong : Theme.weightRegular
                            }
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                visible: text.length > 0
                                text: step.modelData.detail
                                color: Theme.textDim
                                font.pixelSize: Theme.textLabel
                            }
                        }
                        // The checks of the model, under their step.
                        Repeater {
                            model: step.modelData.checks

                            Row {
                                id: check
                                required property var modelData

                                x: Theme.space24
                                spacing: Theme.space8

                                Text {
                                    width: Theme.infoLabelWidth
                                    text: check.modelData.name
                                    color: Theme.textSoft
                                    font.pixelSize: Theme.textLabel
                                }
                                Text {
                                    text: check.modelData.status
                                    color: check.modelData.bad ? Theme.warn : Theme.okText
                                    font.pixelSize: Theme.textLabel
                                    font.weight: Theme.weightMedium
                                }
                                Text {
                                    width: column.width - Theme.space24 - Theme.infoLabelWidth - Theme.space24 - Theme.space24
                                    text: check.modelData.detail
                                    color: Theme.textDim
                                    font.pixelSize: Theme.textLabel
                                    wrapMode: Text.Wrap
                                    textFormat: Text.PlainText
                                }
                            }
                        }
                    }
                }
                // The importer's last line and the time, while it runs.
                Text {
                    visible: view.importer.running
                    width: parent.width
                    topPadding: Theme.space4
                    text: view.importer.elapsed + (view.importer.line.length > 0 ? " · " + view.importer.line : "")
                    color: Theme.textDim
                    font.pixelSize: Theme.textLabel
                    elide: Text.ElideRight
                    textFormat: Text.PlainText
                }
            }

            // The end.
            Column {
                visible: view.importer.endTitle.length > 0
                width: parent.width
                spacing: Theme.space8

                Text {
                    width: parent.width
                    text: view.importer.endTitle + (view.importer.elapsed.length > 0 ? " (" + view.importer.elapsed + ")" : "")
                    color: view.importer.done ? Theme.okText : Theme.text
                    font.pixelSize: Theme.textTitle
                    font.weight: Theme.weightStrong
                    wrapMode: Text.Wrap
                }
                Text {
                    visible: text.length > 0
                    width: parent.width
                    text: view.importer.endText
                    color: Theme.errorText
                    font.pixelSize: Theme.textBody
                    wrapMode: Text.Wrap
                    textFormat: Text.PlainText
                }
                Text {
                    visible: text.length > 0
                    width: parent.width
                    text: view.importer.logPath.length > 0 ? "The whole log: " + view.importer.logPath : ""
                    color: Theme.textDim
                    font.pixelSize: Theme.textLabel
                    wrapMode: Text.WrapAnywhere
                    textFormat: Text.PlainText
                }
                Row {
                    spacing: Theme.space8

                    PushButton {
                        visible: view.importer.done && !view.importer.controlNet
                        look: PushButton.Look.Primary
                        text: "Use in Create"
                        command: "import.use"
                    }
                    PushButton {
                        visible: view.importer.logPath.length > 0
                        text: "Open the log's folder"
                        command: "import.log"
                    }
                }
            }
        }
    }
    ScrollMark {
        id: mark
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
    }

    // The system's chooser, when ImportPage says a file is being chosen.
    FileDialog {
        id: chooser
        title: "Choose a model to import"
        nameFilters: ["Safetensors files (*.safetensors)"]
        currentFolder: view.importer.chooserStart
        onAccepted: view.importer.chosen(selectedFile)
        onRejected: view.importer.chosen("")
    }
    Connections {
        target: view.importer
        function onChoosingChanged() {
            if (view.importer.choosing) chooser.open()
        }
    }
}
