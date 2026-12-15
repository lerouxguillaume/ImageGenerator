pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator

// The LoRAs under the model: a chip for each in use, with its strength, and
// "+ LoRA" for the others of the model's family. A click on a chip opens its
// card: the strength, the words it is called with, Remove.
Item {
    id: picker

    required property LoraChoice loras
    required property PromptDraft draft

    implicitHeight: flow.height

    Flow {
        id: flow
        width: parent.width
        spacing: Theme.space6

        Repeater {
            model: picker.loras.used

            Chip {
                required property int index
                required property string modelData

                width: Math.min(implicitWidth, flow.width)
                text: modelData
                value: String(picker.loras.strengths[index] ?? "")
                checked: true
                onClicked: card.show(index)
            }
        }
        Chip {
            visible: picker.loras.whyNot.length === 0
            text: "+ LoRA"
            dashed: true
            controlName: "create.addlora"
            acts: false
            onClicked: {
                card.close()
                list.toggle()
            }
        }
        Text {
            visible: picker.loras.whyNot.length > 0 && picker.loras.used.length === 0
            height: Theme.controlChip
            verticalAlignment: Text.AlignVCenter
            text: picker.loras.whyNot
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
        }
    }
    Menu {
        id: list
        width: picker.width
        choices: picker.loras.offered
        notes: picker.loras.offeredNotes
        onPicked: (index) => Commands.run("create.addlora", picker.loras.offeredFile(index))
    }
    Popover {
        id: card

        property int row: -1

        function show(index) {
            list.close()
            const same = visible && row === index
            row = index
            if (same) close()
            else open()
        }

        width: picker.width

        Text {
            width: parent.width
            text: picker.loras.used[card.row] ?? ""
            color: Theme.text
            font.pixelSize: Theme.textBody
            elide: Text.ElideMiddle
        }
        Slider {
            width: parent.width
            name: "Strength"
            min: picker.loras.strengthMin
            max: picker.loras.strengthMax
            step: picker.loras.strengthStep
            below: picker.loras.strengthBelow
            value: picker.loras.strengths[card.row] ?? 1
            onEdited: (value) => picker.loras.setStrength(card.row, value)
        }
        Text {
            visible: text.length > 0
            text: card.row >= 0 ? picker.loras.wordsNote(card.row) : ""
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
        }
        Flow {
            id: words
            width: parent.width
            visible: each.count > 0
            spacing: Theme.space6

            Repeater {
                id: each
                model: card.row >= 0 ? picker.loras.words(card.row) : []

                Chip {
                    required property string modelData

                    width: Math.min(implicitWidth, words.width)
                    text: modelData
                    // In the prompt already; a click puts it there.
                    checked: picker.draft.holds(modelData, picker.draft.edits)
                    onClicked: if (!checked) Commands.run("create.addword", modelData)
                }
            }
        }
        PushButton {
            text: "Remove"
            size: PushButton.Size.Small
            onClicked: {
                const file = picker.loras.usedFile(card.row)
                card.close()
                Commands.run("create.droplora", file)
            }
        }
    }
    // The rows are others now: the card would be another LoRA's.
    Connections {
        target: picker.loras
        function onListChanged() { card.close() }
    }
}
