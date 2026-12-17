pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The Models screen: a tab per kind (checkpoints, LoRAs, guides, upscalers),
// the things of the tab shown in two columns of cards, under each part the
// folder it is read from. Layout only: what a card says and whether it can be
// used are ModelsPage's.
Item {
    id: page

    required property ModelsPage models
    required property ImportPage importer

    // The import, in place of the tabs while it is open.
    ImportView {
        anchors.fill: parent
        visible: page.importer.open
        importer: page.importer
    }

    Flickable {
        id: scroll
        visible: !page.importer.open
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
            width: Math.min(scroll.width - 2 * Theme.space24, Theme.modelsWidth)
            spacing: Theme.space16

            Item {
                width: parent.width
                height: Math.max(heading.height, add.height)

                Row {
                    id: heading
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: Theme.space16

                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Models"
                        color: Theme.text
                        font.pixelSize: Theme.textHeading
                        font.weight: Theme.weightStrong
                        Accessible.role: Accessible.Heading
                        Accessible.name: text
                    }
                    SegmentedControl {
                        anchors.verticalCenter: parent.verticalCenter
                        choices: page.models.tabs
                        current: page.models.tab
                        controlName: "models.tab"
                        onPicked: (index) => Commands.run("models.tab", page.models.tabIds[index])
                    }
                }
                PushButton {
                    id: add
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    look: PushButton.Look.Primary
                    path: Icons.upload
                    text: "Import a model…"
                    command: "models.import"
                }
            }

            Repeater {
                model: page.models.parts

                Column {
                    id: part
                    required property var modelData

                    width: column.width
                    spacing: Theme.space12

                    Text {
                        visible: text.length > 0
                        topPadding: Theme.space8
                        text: part.modelData.title
                        color: Theme.textDim
                        font.pixelSize: Theme.textCaption
                        font.weight: Theme.weightStrong
                        font.capitalization: Font.AllUppercase
                        Accessible.role: Accessible.Heading
                        Accessible.name: text
                    }
                    Text {
                        visible: part.modelData.cards.length === 0
                        text: part.modelData.empty
                        color: Theme.textDim
                        font.pixelSize: Theme.textBody
                    }
                    Grid {
                        id: grid
                        columns: 2
                        spacing: Theme.space12
                        readonly property real cardWidth: (part.width - spacing) / 2

                        Repeater {
                            model: part.modelData.cards

                            ModelCard {
                                required property var modelData

                                width: grid.cardWidth
                                name: modelData.name
                                kind: modelData.kind
                                about: modelData.about
                                whyNot: modelData.whyNot
                                inUse: modelData.inUse
                                faint: modelData.faint
                                canForget: modelData.forget
                                useText: modelData.faint ? "" : page.models.useText
                                onUsed: Commands.run("models.use", modelData.id)
                                onForgotten: Commands.run("models.forget", modelData.id)
                            }
                        }
                    }
                    // Where they are read from, and that folder opened.
                    Row {
                        visible: part.modelData.folder.length > 0
                        spacing: Theme.space8

                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            width: Math.min(implicitWidth, part.width - open.width - parent.spacing)
                            text: "Read from " + part.modelData.where
                            color: Theme.textDim
                            font.pixelSize: Theme.textLabel
                            elide: Text.ElideMiddle
                            textFormat: Text.PlainText
                        }
                        PushButton {
                            id: open
                            look: PushButton.Look.Ghost
                            size: PushButton.Size.Small
                            text: "Open folder"
                            onClicked: Commands.run("models.open", part.modelData.folder)
                        }
                    }
                }
            }
        }
    }
    ScrollMark {
        id: mark
        visible: !page.importer.open
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
    }
}
