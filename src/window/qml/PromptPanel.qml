import QtQuick
import ImageGenerator

// The right panel of Create: the prompt, the model, Generate. The negative
// field is a plain one until the prompt has its Blocks.
Rectangle {
    id: panel

    required property PromptDraft draft
    required property JobQueue jobs

    width: Theme.panelWidth
    color: Theme.side

    Column {
        anchors.fill: parent
        anchors.margins: Theme.space16
        spacing: Theme.space12

        Text {
            text: "Prompt"
            color: Theme.text
            font.pixelSize: Theme.textTitle
            font.weight: Theme.weightStrong
        }
        TextBox {
            id: positive
            width: parent.width
            height: Theme.promptHeight
            name: "Prompt"
            controlName: "create.prompt"
            onTextChanged: panel.draft.edit(positive.text, negative.text)
        }
        TextBox {
            id: negative
            width: parent.width
            height: Theme.negativeHeight
            name: "Not in the picture"
            controlName: "create.negative"
            onTextChanged: panel.draft.edit(positive.text, negative.text)
        }
        Text {
            width: parent.width
            visible: text.length > 0
            text: panel.jobs.modelName
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            elide: Text.ElideRight
        }
        PushButton {
            width: parent.width
            text: "Generate"
            controlName: "create.generate"
            look: PushButton.Look.Primary
            size: PushButton.Size.Large
            enabled: panel.jobs.canGenerate
            onClicked: panel.jobs.generate()
        }
        Text {
            width: parent.width
            visible: text.length > 0
            text: panel.jobs.whyNot
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
        }
    }
}
