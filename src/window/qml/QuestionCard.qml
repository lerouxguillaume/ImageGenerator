import QtQuick

// A question before something runs, where the card of the running job goes:
// its title, a few words, and two answers, each a command.
Rectangle {
    id: card

    property string title
    property string text
    property string yesText
    property string yesCommand
    property string noText
    property string noCommand

    width: Theme.questionCardWidth
    height: column.implicitHeight + 2 * Theme.space16
    radius: Theme.radiusCard
    color: Theme.raised
    border.width: Theme.hairline
    border.color: Theme.lineStrong
    Accessible.role: Accessible.AlertMessage
    Accessible.name: title + ". " + text

    Column {
        id: column
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: Theme.space16
        spacing: Theme.space8

        Text {
            width: parent.width
            text: card.title
            color: Theme.text
            font.pixelSize: Theme.textTitle
            font.weight: Theme.weightStrong
            wrapMode: Text.Wrap
        }
        Text {
            width: parent.width
            text: card.text
            color: Theme.textSoft
            font.pixelSize: Theme.textBody
            wrapMode: Text.Wrap
        }
        Row {
            anchors.right: parent.right
            topPadding: Theme.space8
            spacing: Theme.space8

            PushButton { text: card.noText; command: card.noCommand }
            PushButton { text: card.yesText; command: card.yesCommand }
        }
    }
}
