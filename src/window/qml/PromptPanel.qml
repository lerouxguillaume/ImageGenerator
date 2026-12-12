import QtQuick
import ImageGenerator

// The right panel of Create: the prompt, the model, Generate. The negative
// field is a plain one until the prompt has its Blocks.
Rectangle {
    id: panel

    required property PromptDraft draft
    required property JobQueue jobs

    width: Theme.panelWidth
    color: Theme.panel

    Column {
        anchors.fill: parent
        anchors.margins: Theme.gap
        spacing: Theme.gap

        Text {
            text: "Prompt"
            color: Theme.text
            font.pixelSize: Theme.titleSize
        }
        TextBox {
            id: positive
            width: parent.width
            height: Theme.fieldHeight
            name: "Prompt"
            controlName: "create.prompt"
            onTextChanged: panel.draft.edit(positive.text, negative.text)
        }
        TextBox {
            id: negative
            width: parent.width
            height: Theme.fieldHeightSmall
            name: "Not in the picture"
            controlName: "create.negative"
            onTextChanged: panel.draft.edit(positive.text, negative.text)
        }
        Text {
            width: parent.width
            text: panel.jobs.modelName
            color: Theme.textDim
            font.pixelSize: Theme.textSize
            elide: Text.ElideRight
        }
        PushButton {
            width: parent.width
            text: "Generate"
            controlName: "create.generate"
            primary: true
            enabled: panel.jobs.canGenerate
            onClicked: panel.jobs.generate()
        }
        Text {
            width: parent.width
            visible: text.length > 0
            text: panel.jobs.whyNot
            color: Theme.textDim
            font.pixelSize: Theme.textSize
            wrapMode: Text.Wrap
        }
    }
}
