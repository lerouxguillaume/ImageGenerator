import QtQuick
import ImageGenerator

// The Captions step of Train: the image large on the left; on the right its
// name and place in the dataset, its caption to write with the count of its
// tokens (the trigger word, shown above it, left out), the prompt its file
// records to start from, and the images around
// it. Escape in the field puts back the caption of the file, and once nothing
// was typed over it goes back to the images. Layout only: CaptionPage says
// what is shown and writes the caption.
Item {
    id: step

    required property CaptionPage captions
    // The trigger word of the training: the trainer puts it before each
    // caption that does not have it. Empty: none.
    property string trigger

    onVisibleChanged: if (visible) caption.takeKeyboard()
    Keys.onEscapePressed: Commands.run("train.images")

    Connections {
        target: step.captions
        function onWritten(text) { caption.text = text }
        function onPromptGiven(text) { caption.replace(text) }
    }

    Rectangle {
        id: frame
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: column.left
        anchors.rightMargin: Theme.space24
        anchors.top: parent.top
        anchors.topMargin: Theme.space24
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space24
        radius: Theme.radiusField
        color: Theme.card

        Image {
            anchors.fill: parent
            anchors.margins: Theme.space8
            source: step.captions.image
            fillMode: Image.PreserveAspectFit
            asynchronous: true
            mipmap: true
            // Not decoded larger than a screen needs.
            sourceSize.width: Theme.captionImageMax
            sourceSize.height: Theme.captionImageMax
        }
    }

    Column {
        id: column
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.top: parent.top
        anchors.topMargin: Theme.space24
        width: Theme.panelWidth
        spacing: Theme.space12

        Item {
            width: parent.width
            height: Math.max(title.implicitHeight, place.implicitHeight)

            Text {
                id: title
                anchors.left: parent.left
                anchors.right: place.left
                anchors.rightMargin: Theme.space8
                text: step.captions.name
                color: Theme.text
                font.pixelSize: Theme.textBody
                font.weight: Theme.weightStrong
                elide: Text.ElideMiddle
                textFormat: Text.PlainText
            }
            Text {
                id: place
                anchors.right: parent.right
                text: step.captions.position
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
            }
        }
        Row {
            visible: step.trigger.length > 0
            width: parent.width
            spacing: Theme.space8

            Chip {
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, parent.width / 2)
                text: step.trigger
                checked: true
                acts: false
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                width: parent.width / 2
                text: "comes first: the training puts it there"
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
                wrapMode: Text.Wrap
            }
        }
        TextBox {
            id: caption
            width: parent.width
            name: "What the image shows"
            controlName: "train.captiontext"
            onTextChanged: step.captions.type(text)
            Keys.onEscapePressed: {
                if (!step.captions.escape()) Commands.run("train.images")
            }
        }
        Item {
            width: parent.width
            height: Math.max(tokens.implicitHeight, fromPrompt.height)

            PushButton {
                id: fromPrompt
                visible: step.captions.offersPrompt
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                look: PushButton.Look.Ghost
                size: PushButton.Size.Small
                text: "Start from its prompt"
                command: "train.fromprompt"
            }
            Text {
                id: tokens
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, parent.width - (fromPrompt.visible ? fromPrompt.width + Theme.space8 : 0))
                horizontalAlignment: Text.AlignRight
                text: step.captions.tokensText
                color: step.captions.tokensOver ? Theme.warn : Theme.textDim
                font.pixelSize: Theme.textLabel
                wrapMode: Text.Wrap
            }
        }
    }
    // The images around it, at the foot of the column.
    Row {
        anchors.right: column.right
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space24
        spacing: Theme.space8

        PushButton {
            text: "Previous"
            command: "train.previous"
        }
        PushButton {
            text: "Next without a caption"
            command: "train.nextwithout"
        }
        PushButton {
            look: PushButton.Look.Primary
            text: "Next"
            command: "train.next"
        }
    }
}
