pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator

// The prompt: one text or six blocks, how long it is, and what to keep out
// behind a fold. The texts are PromptDraft's to move (a change of form, a
// word added); the fields here are where they are typed.
Column {
    id: fields

    required property PromptDraft draft

    readonly property list<string> hints: ["Who or what", "Clothes, armour", "Standing, running", "Where",
                                           "Morning sun, neon", "Ink, watercolour, photo"]

    spacing: Theme.space8

    // A field that gives its text at each edit, and takes one written by the
    // draft.
    component Entry: TextBox {
        id: entry

        required property int field

        onTextChanged: fields.draft.edit(field, text)
        Connections {
            target: fields.draft
            function onWritten(field, text) { if (field === entry.field) entry.put(text) }
        }
    }

    Item {
        width: parent.width
        height: forms.height

        Text {
            anchors.verticalCenter: parent.verticalCenter
            text: "Prompt"
            color: Theme.textMuted
            font.pixelSize: Theme.textLabel
        }
        SegmentedControl {
            id: forms
            anchors.right: parent.right
            choices: ["Simple", "Blocks"]
            commands: ["create.simple", "create.blocks"]
            current: fields.draft.blocks ? 1 : 0
        }
    }
    Entry {
        visible: !fields.draft.blocks
        width: parent.width
        height: Theme.promptHeight
        field: PromptDraft.OneText
        name: "Describe the image"
        controlName: "create.prompt"
    }
    Repeater {
        model: fields.draft.labels

        Column {
            id: block

            required property int index
            required property string modelData

            visible: fields.draft.blocks
            width: fields.width
            spacing: Theme.space4

            Text {
                text: block.modelData
                color: Theme.textDim
                font.pixelSize: Theme.textCaption
            }
            Entry {
                width: parent.width
                grows: true
                field: PromptDraft.FirstBlock + block.index
                name: fields.hints[block.index]
                controlName: "create." + fields.draft.names[block.index]
            }
        }
    }
    Item {
        width: parent.width
        height: fold.height

        PushButton {
            id: fold
            x: -sidePadding
            text: fields.draft.negativeOpen ? "− Negative prompt" : "+ Negative prompt"
            command: "create.keepout"
            look: PushButton.Look.Ghost
            size: PushButton.Size.Small
        }
        Text {
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            text: fields.draft.count
            color: fields.draft.tooLong ? Theme.errorText : Theme.textDim
            font.pixelSize: Theme.textLabel
        }
    }
    Entry {
        id: negative
        visible: fields.draft.negativeOpen
        width: parent.width
        height: Theme.negativeHeight
        field: PromptDraft.Negative
        name: "What to keep out"
        controlName: "create.negative"
    }
    // Closed, what it holds still counts: said in a line.
    Text {
        visible: !fields.draft.negativeOpen && negative.text.length > 0
        width: parent.width
        text: negative.text
        textFormat: Text.PlainText
        maximumLineCount: 1
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
        elide: Text.ElideRight
    }
}
