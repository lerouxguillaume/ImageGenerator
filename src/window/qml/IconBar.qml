pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T

// The left bar: the assistant, then one entry per screen, Settings at the
// bottom. Until the shell has its screens (roadmap_ui.md, step 2) an entry
// only marks itself.
Rectangle {
    id: bar

    property int current: 1
    readonly property list<string> labels: ["Assistant", "Create", "Train", "Library", "Models", "Settings"]
    readonly property list<string> paths: [Icons.chat, Icons.create, Icons.train, Icons.library, Icons.models,
                                           Icons.settings]

    component Entry: T.Button {
        id: entry

        required property int index
        readonly property bool lit: bar.current === index

        implicitWidth: Theme.navWidth
        implicitHeight: words.implicitHeight + 2 * Theme.space8
        padding: 0
        hoverEnabled: true
        focusPolicy: Qt.StrongFocus
        text: bar.labels[index]
        onClicked: bar.current = index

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
            visible: entry.visualFocus
            corner: Theme.radiusField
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
