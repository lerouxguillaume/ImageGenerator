pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// The left bar: the assistant, then one entry per screen, Settings at the
// bottom. The entry of the screen shown is lit; the assistant's is lit while
// its panel is open, beside it. It keeps nothing: Shell has both, and each
// entry runs its command (nav.train), which is its name for the assistant's
// hand too.
Rectangle {
    id: bar

    readonly property list<string> labels: ["Assistant", "Create", "Train", "Library", "Models", "Settings"]
    readonly property list<string> commands: ["nav.assistant", "nav.create", "nav.train", "nav.library",
                                              "nav.models", "nav.settings"]
    // The screen of each entry, for its light. The first entry is the
    // assistant's, which shows none: its place in the list is not read.
    readonly property list<int> screens: [Shell.Create, Shell.Create, Shell.Train, Shell.Library, Shell.Models,
                                          Shell.Settings]
    readonly property list<string> paths: [Icons.chat, Icons.create, Icons.train, Icons.library, Icons.models,
                                           Icons.settings]

    component Entry: T.Button {
        id: entry

        required property int index
        readonly property bool lit: index === 0 ? Shell.assistantOpen : Shell.screen === bar.screens[index]

        implicitWidth: Theme.navWidth
        implicitHeight: words.implicitHeight + 2 * Theme.space8
        padding: 0
        hoverEnabled: true
        focusPolicy: Qt.StrongFocus
        text: bar.labels[index]
        onClicked: Commands.run(bar.commands[index])
        Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
        Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

        background: Rectangle {
            radius: Theme.radiusField
            color: entry.lit ? Theme.navOn : entry.hovered ? Theme.raised : "transparent"

            Behavior on color { ColorAnimation { duration: Theme.hoverMs } }
        }
        contentItem: Item {
            Column {
                id: words
                anchors.centerIn: parent
                spacing: Theme.space4

                Icon {
                    anchors.horizontalCenter: parent.horizontalCenter
                    path: bar.paths[entry.index]
                    size: Theme.iconNav
                    color: entry.lit ? Theme.accentLit : entry.hovered ? Theme.text : Theme.textDim
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: entry.text
                    color: entry.lit ? Theme.textBright : entry.hovered ? Theme.text : Theme.textDim
                    font.pixelSize: Theme.textCaption
                    font.weight: Theme.weightMedium
                }
            }
        }

        HoverHandler { cursorShape: Qt.PointingHandCursor }
        FocusRing {
            visible: entry.visualFocus && !assist.active
            corner: Theme.radiusField
        }
        AssistantPress {
            id: assist
            name: bar.commands[entry.index]
            corner: Theme.radiusField
            own: false
        }
    }

    width: Theme.iconBarWidth
    color: Theme.bar

    // The line between the bar and the page.
    Rectangle {
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: Theme.hairline
        color: Theme.lineSoft
    }
    Column {
        anchors.top: parent.top
        anchors.topMargin: Theme.space12
        anchors.horizontalCenter: parent.horizontalCenter
        spacing: Theme.space6

        Entry { index: 0 }
        Item {
            width: Theme.navWidth
            height: Theme.space8 + Theme.hairline

            Rectangle {
                anchors.centerIn: parent
                width: parent.width - 2 * Theme.space12
                height: Theme.hairline
                color: Theme.hover
            }
        }
        Repeater {
            model: bar.labels.length - 2

            Entry {
                required property int modelData
                index: modelData + 1
            }
        }
    }
    Entry {
        index: bar.labels.length - 1
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space12
        anchors.horizontalCenter: parent.horizontalCenter
    }
}
