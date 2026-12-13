pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator

// Every component of the design system, in each of its looks, on one page:
// what a QA pass looks at (`window --debug-components`). They are the real
// ones, live: a state under the mouse is seen with the mouse. The names are
// for the assistant's hand (--debug-press components.primary@MS).
Window {
    id: root

    width: Theme.windowWidth
    height: Theme.windowHeight
    minimumWidth: Theme.windowMinWidth
    minimumHeight: Theme.windowMinHeight
    visible: true
    title: "Image Generator: components"
    color: Theme.window

    component Heading: Text {
        color: Theme.textDim
        font.pixelSize: Theme.textLabel
        font.weight: Theme.weightMedium
    }

    Flickable {
        anchors.fill: parent
        anchors.margins: Theme.space24
        contentHeight: page.implicitHeight
        clip: true

        Row {
            id: page
            spacing: 2 * Theme.space24

            Column {
                spacing: Theme.space16

                Heading { text: "Button: plain, primary, danger, ghost; then each not offered" }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Plain"; controlName: "components.plain" }
                    PushButton { text: "Primary"; look: PushButton.Look.Primary; controlName: "components.primary" }
                    PushButton { text: "Danger"; look: PushButton.Look.Danger; controlName: "components.danger" }
                    PushButton { text: "Ghost"; look: PushButton.Look.Ghost; controlName: "components.ghost" }
                }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Plain"; enabled: false }
                    PushButton { text: "Primary"; look: PushButton.Look.Primary; enabled: false; controlName: "components.off" }
                    PushButton { text: "Danger"; look: PushButton.Look.Danger; enabled: false }
                    PushButton { text: "Ghost"; look: PushButton.Look.Ghost; enabled: false }
                }
                Heading { text: "Button: small, normal, large" }
                Row {
                    spacing: Theme.space12

                    PushButton { text: "Cancel"; size: PushButton.Size.Small; anchors.verticalCenter: parent.verticalCenter }
                    PushButton { text: "Normal"; anchors.verticalCenter: parent.verticalCenter }
                    PushButton {
                        text: "Generate"
                        look: PushButton.Look.Primary
                        size: PushButton.Size.Large
                        width: Theme.menuWidth
                        controlName: "components.large"
                    }
                }
                Heading { text: "Field: empty, with a text, not offered" }
                TextBox {
                    width: Theme.panelWidth
                    height: Theme.negativeHeight
                    name: "What the image shows"
                    controlName: "components.field"
                }
                TextBox {
                    width: Theme.panelWidth
                    height: Theme.promptHeight
                    name: "What the image shows"
                    text: "A fox in a forest, soft morning light"
                }
                TextBox {
                    width: Theme.panelWidth
                    height: Theme.negativeHeight
                    name: "Not offered"
                    enabled: false
                }
            }
            Column {
                spacing: Theme.space16

                Heading { text: "Notice: done, an error" }
                NoticeCard {
                    title: "Saved without its data"
                    text: "The image is in the output folder."
                }
                NoticeCard {
                    error: true
                    title: "The image was not made"
                    text: "The output folder cannot be written to: /a/folder/that/is/long/enough/to/wrap"
                }
                NoticeCard { title: "A title alone" }
                Heading { text: "Progress card: steps counted, none to count, stopping" }
                ProgressCard {
                    stage: "Step 10 of 25"
                    progress: 0.4
                    cancelName: "components.cancel"
                }
                ProgressCard {
                    stage: "Loading the model"
                    progress: -1
                }
                ProgressCard {
                    stage: "Stopping"
                    progress: 0.4
                    stopping: true
                }
            }
            Column {
                spacing: Theme.space16

                Heading { text: "Icons" }
                Grid {
                    columns: 5
                    spacing: Theme.space12

                    Repeater {
                        model: Icons.names

                        Column {
                            id: entry

                            required property string modelData

                            width: Theme.navWidth
                            spacing: Theme.space4

                            Icon {
                                anchors.horizontalCenter: parent.horizontalCenter
                                path: Icons[entry.modelData]
                                size: Theme.iconNav
                            }
                            Text {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: entry.modelData
                                color: Theme.textDim
                                font.pixelSize: Theme.textMicro
                            }
                        }
                    }
                }
                Heading { text: "Icon: the four sizes, and the bold stroke of a notice" }
                Row {
                    spacing: Theme.space12

                    Icon { path: Icons.create; size: Theme.iconNav }
                    Icon { path: Icons.create }
                    Icon { path: Icons.create; size: Theme.iconSmall }
                    Icon { path: Icons.create; size: Theme.iconTiny }
                    Icon { path: Icons.check; size: Theme.iconTiny; stroke: Theme.iconStrokeBold; color: Theme.okText }
                }
            }
        }
    }
}
