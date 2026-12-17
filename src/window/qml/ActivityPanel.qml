pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator
import QtQuick.Effects

// The Activity panel: the jobs that run now, the requests that wait behind
// them, each with a cross that removes it, then what was said (the errors
// and the things done), the latest first. It is put at the right of the
// window, over the page. It decides nothing: the two lists are given, and
// its cross says `closed`.
Rectangle {
    id: panel

    // Each a map: title, note.
    property var running: []
    // Each a map: id, title, note.
    property var waiting: []
    // Each a map: error (bool), title, note, and what it offers: command,
    // action (the word on its button), both "" for nothing.
    property var kept: []
    signal closed()

    // The keyboard goes to the panel that opens: Tab goes on from its cross.
    function takeKeyboard() { closer.forceActiveFocus() }

    width: Theme.panelWidth
    color: Theme.side

    RectangularShadow {
        anchors.fill: parent
        z: -1
        offset.x: -Theme.shadowDrop
        blur: Theme.shadowBlur
        color: Theme.shadow
    }
    // A click on an empty place of the panel is not one on the page under it.
    MouseArea {
        anchors.fill: parent
        onPressed: forceActiveFocus()
    }
    // The line between the panel and the page.
    Rectangle {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: Theme.hairline
        color: Theme.hover
    }
    Item {
        id: head
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: closer.height + Theme.space16 + Theme.space12

        Text {
            anchors.left: parent.left
            anchors.leftMargin: Theme.space16 + Theme.space4
            anchors.verticalCenter: closer.verticalCenter
            text: "Activity"
            color: Theme.text
            font.pixelSize: Theme.textLead
            font.weight: Theme.weightStrong
        }
        IconButton {
            id: closer
            anchors.right: parent.right
            anchors.rightMargin: Theme.space16
            anchors.top: parent.top
            anchors.topMargin: Theme.space16
            path: Icons.x
            tip: "Close"
            tipSide: Tooltip.Side.Below
            side: Theme.controlSmall
            onClicked: panel.closed()
        }
    }
    Flickable {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: head.bottom
        anchors.bottom: parent.bottom
        anchors.leftMargin: Theme.space12
        anchors.rightMargin: Theme.space12
        anchors.bottomMargin: Theme.space12
        contentHeight: list.height
        clip: true

        Column {
            id: list
            width: parent.width
            spacing: Theme.space8

            Repeater {
                model: panel.running

                ActivityCard {
                    required property var modelData

                    width: list.width
                    look: ActivityCard.Look.Running
                    title: modelData.title
                    note: modelData.note
                    // A task of the frame that can be stopped (an import).
                    action: (modelData.command ?? "").length > 0 ? "Cancel" : ""
                    actionCommand: modelData.command ?? ""
                }
            }
            Item {
                visible: panel.waiting.length > 0
                width: list.width
                height: clearer.height

                Text {
                    anchors.left: parent.left
                    anchors.leftMargin: Theme.space8
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Waiting"
                    color: Theme.textDim
                    font.pixelSize: Theme.textLabel
                }
                PushButton {
                    id: clearer
                    anchors.right: parent.right
                    text: "Clear"
                    look: PushButton.Look.Ghost
                    size: PushButton.Size.Small
                    command: "activity.clear"
                    // Its command has no control: the panel comes and goes.
                    controlName: ""
                }
            }
            Repeater {
                model: panel.waiting

                ActivityCard {
                    required property var modelData

                    width: list.width
                    look: ActivityCard.Look.Waiting
                    title: modelData.title
                    note: modelData.note
                    onRemoved: Commands.run("activity.remove", String(modelData.id))
                }
            }
            Repeater {
                model: panel.kept

                ActivityCard {
                    required property var modelData

                    width: list.width
                    look: modelData.error ? ActivityCard.Look.Error : ActivityCard.Look.Done
                    title: modelData.title
                    note: modelData.note
                    action: modelData.action ?? ""
                    actionCommand: modelData.command ?? ""
                }
            }
            Text {
                visible: panel.running.length === 0 && panel.waiting.length === 0 && panel.kept.length === 0
                leftPadding: Theme.space8
                text: "Nothing yet"
                color: Theme.textDim
                font.pixelSize: Theme.textBody
            }
        }
    }
}
