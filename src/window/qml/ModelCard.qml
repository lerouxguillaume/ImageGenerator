import QtQuick

// A thing of the Models page: its name, what it is, what it allows, and what
// can be done with it there: used (`useText`), marked as in use, or, for a
// model whose folder is missing, forgotten after a second click. Why it cannot
// be used is said in place of the button. Faint: listed, not usable.
Rectangle {
    id: card

    property string name
    property string kind
    property string about
    property string whyNot
    property bool inUse
    property bool faint
    property bool canForget
    // The button's text; empty: no button (a guide is chosen in Create).
    property string useText
    signal used()
    signal forgotten()

    implicitWidth: Theme.modelsWidth / 2
    implicitHeight: Math.max(texts.implicitHeight, side.implicitHeight) + 2 * Theme.space16
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: card.inUse ? Theme.accentLine : Theme.lineCard
    Accessible.role: Accessible.Grouping
    Accessible.name: name

    Column {
        id: texts
        anchors.left: parent.left
        anchors.right: side.left
        anchors.top: parent.top
        anchors.margins: Theme.space16
        spacing: Theme.space4
        opacity: card.faint ? Theme.offOpacity : 1

        Text {
            width: parent.width
            text: card.name
            color: Theme.text
            font.pixelSize: Theme.textBody
            font.weight: Theme.weightStrong
            elide: Text.ElideMiddle
            textFormat: Text.PlainText
        }
        Text {
            width: parent.width
            text: card.kind
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
        Text {
            width: parent.width
            visible: text.length > 0
            text: card.about
            color: Theme.textSoft
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
            maximumLineCount: 3
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
        // Why it cannot be used, where a button would be offered.
        Text {
            width: parent.width
            visible: card.whyNot.length > 0 && !card.inUse && !card.faint && card.useText.length > 0
            text: card.whyNot
            color: Theme.warn
            font.pixelSize: Theme.textCaption
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
    }

    // On the right: the button, the mark of the one in use, or why not.
    Column {
        id: side
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.space16
        width: Math.max(button.implicitWidth, forget.implicitWidth, mark.implicitWidth)
        spacing: Theme.space6

        PushButton {
            id: button
            anchors.right: parent.right
            visible: card.useText.length > 0 && card.whyNot.length === 0
            size: PushButton.Size.Small
            text: card.useText
            onClicked: card.used()
        }
        Text {
            id: mark
            anchors.right: parent.right
            visible: card.inUse
            text: "In use"
            color: Theme.accentText
            font.pixelSize: Theme.textLabel
            font.weight: Theme.weightMedium
        }
        // Asks once, in place: the second click, while it says so, forgets.
        PushButton {
            id: forget
            property bool asking: false

            anchors.right: parent.right
            visible: card.canForget
            size: PushButton.Size.Small
            look: asking ? PushButton.Look.Danger : PushButton.Look.Ghost
            text: asking ? "Forget it?" : "Forget"
            onClicked: {
                if (!asking) {
                    asking = true
                    again.restart()
                    return
                }
                asking = false
                card.forgotten()
            }

            Timer {
                id: again
                interval: Theme.askAgainMs
                // Not while the mouse is on it: a slow click would land on what comes back.
                onTriggered: forget.hovered ? restart() : forget.asking = false
            }
        }
    }
}
