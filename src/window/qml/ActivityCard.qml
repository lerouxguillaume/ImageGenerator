import QtQuick

// One entry of the Activity panel: a job that runs, a request that waits (its
// title on one line, and a cross, which says `removed`), something that was done,
// or an error; a square mark that says which, a title, and a second line
// (what the job is doing, or what was said and when).
Rectangle {
    id: card

    enum Look { Running, Done, Error, Waiting }

    property int look: ActivityCard.Look.Done
    property string title
    property string note
    // What it offers: the word on its button and its command. The button is
    // there as long as the command is offered (an Undo with nothing left goes).
    property string action
    property string actionCommand
    readonly property bool waits: look === ActivityCard.Look.Waiting
    signal removed()

    implicitWidth: Theme.noticeWidth
    implicitHeight: Math.max(words.implicitHeight, mark.height) + 2 * Theme.space12
    height: implicitHeight
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: look === ActivityCard.Look.Error ? Theme.activityErrorLine : Theme.lineCard
    Accessible.role: Accessible.StaticText
    Accessible.name: title + ". " + note

    Rectangle {
        id: mark
        anchors.left: parent.left
        anchors.leftMargin: Theme.space12
        anchors.verticalCenter: parent.verticalCenter
        width: Theme.activityIcon
        height: Theme.activityIcon
        radius: Theme.radiusControl
        color: card.look === ActivityCard.Look.Error ? Theme.activityErrorBack
             : card.look === ActivityCard.Look.Running ? Theme.navOn
             : card.waits ? Theme.raised : Theme.okBack

        Icon {
            visible: card.look !== ActivityCard.Look.Running && !card.waits
            anchors.centerIn: parent
            path: card.look === ActivityCard.Look.Error ? Icons.alert : Icons.check
            color: card.look === ActivityCard.Look.Error ? Theme.activityErrorText : Theme.okText
            size: Theme.iconSmall
        }
        // A job that runs: a round dot (the icon of that name is a point,
        // too small to be seen here).
        Rectangle {
            visible: card.look === ActivityCard.Look.Running || card.waits
            anchors.centerIn: parent
            width: Theme.space8
            height: Theme.space8
            radius: height / 2
            color: card.waits ? Theme.textDim : Theme.accentLit
        }
    }
    IconButton {
        id: cross
        visible: card.waits
        anchors.right: parent.right
        anchors.rightMargin: Theme.space8
        anchors.verticalCenter: parent.verticalCenter
        path: Icons.x
        tip: "Remove"
        side: Theme.controlSmall
        onClicked: card.removed()
    }
    PushButton {
        id: offer
        visible: card.action.length > 0 && whyNot.length === 0
        anchors.right: parent.right
        anchors.rightMargin: Theme.space8
        anchors.verticalCenter: parent.verticalCenter
        text: card.action
        command: card.actionCommand
        // Its command has no control: the panel comes and goes.
        controlName: ""
        size: PushButton.Size.Small
    }
    Column {
        id: words
        anchors.left: mark.right
        anchors.leftMargin: Theme.space10
        anchors.right: card.waits ? cross.left : offer.visible ? offer.left : parent.right
        anchors.rightMargin: card.waits || offer.visible ? Theme.space6 : Theme.space12
        anchors.verticalCenter: parent.verticalCenter
        spacing: Theme.space2

        Text {
            width: parent.width
            text: card.title
            color: Theme.text
            font.pixelSize: Theme.textBody
            font.weight: Theme.weightMedium
            textFormat: Text.PlainText
            wrapMode: card.waits ? Text.NoWrap : Text.Wrap
            elide: card.waits ? Text.ElideRight : Text.ElideNone
        }
        Text {
            width: parent.width
            visible: text.length > 0
            text: card.note
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
            wrapMode: Text.Wrap
        }
    }
}
