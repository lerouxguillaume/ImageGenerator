import QtQuick
import ImageGenerator

// A training made before, on the Train step: its name, what is known of it
// and what is left of it, with Remove its files and Delete. Each asks once, in
// place, for a few seconds: the second click, while the row says so, removes.
// What a removal takes is the page's (TrainPage).
Rectangle {
    id: row

    property string name
    property string facts
    property string status
    property bool canFiles
    property string deleteAsk
    property string filesAsk
    // Of no known dataset: dimmer.
    property bool other: false
    // It has files: Pick the best is offered.
    property bool canPick: false
    signal picked()
    signal filesRemoved()
    signal deleted()

    // "": not asking; "files" or "delete": the question shown.
    property string asking: ""

    implicitHeight: words.implicitHeight + 2 * Theme.space12
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: asking.length > 0 ? Theme.errorLine : Theme.lineCard

    function ask(kind) {
        asking = kind
        again.restart()
    }

    Timer {
        id: again
        interval: Theme.askAgainMs
        // Not while the mouse is on the row: a slow click would land on what comes back.
        onTriggered: rowHover.hovered ? restart() : row.asking = ""
    }
    HoverHandler { id: rowHover }

    Column {
        id: words
        anchors.left: parent.left
        anchors.leftMargin: Theme.space12
        anchors.right: buttons.left
        anchors.rightMargin: Theme.space12
        anchors.verticalCenter: parent.verticalCenter
        spacing: Theme.space2
        opacity: row.other && row.asking.length === 0 ? Theme.offOpacity : 1

        Text {
            width: parent.width
            text: row.asking === "files" ? row.filesAsk : row.asking === "delete" ? row.deleteAsk : row.name
            color: row.asking.length > 0 ? Theme.errorText : Theme.text
            font.pixelSize: Theme.textBody
            font.weight: Theme.weightMedium
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
        Text {
            width: parent.width
            visible: row.asking.length === 0
            text: row.facts
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
        Text {
            width: parent.width
            visible: row.asking.length === 0
            text: row.status
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
    }
    Row {
        id: buttons
        anchors.right: parent.right
        anchors.rightMargin: Theme.space12
        anchors.verticalCenter: parent.verticalCenter
        spacing: Theme.space6

        PushButton {
            visible: row.asking.length === 0 && row.canPick
            size: PushButton.Size.Small
            text: "Pick the best"
            onClicked: row.picked()
        }
        PushButton {
            visible: row.asking.length === 0 && row.canFiles
            size: PushButton.Size.Small
            text: "Remove its files"
            onClicked: row.ask("files")
        }
        PushButton {
            visible: row.asking.length === 0
            size: PushButton.Size.Small
            look: PushButton.Look.Ghost
            text: "Delete"
            onClicked: row.ask("delete")
        }
        PushButton {
            visible: row.asking.length > 0
            size: PushButton.Size.Small
            text: "Keep"
            onClicked: row.asking = ""
        }
        PushButton {
            visible: row.asking.length > 0
            size: PushButton.Size.Small
            look: PushButton.Look.Danger
            text: row.asking === "files" ? "Remove" : "Delete"
            onClicked: {
                const kind = row.asking
                row.asking = ""
                if (kind === "files") row.filesRemoved()
                else row.deleted()
            }
        }
    }
}
