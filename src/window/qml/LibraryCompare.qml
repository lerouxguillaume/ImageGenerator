pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// Two to four images of the Library side by side, in the place of its grid, the
// oldest at the left. The wheel, a drag and a double click zoom and move them
// all at once. One button turns them all over: on the back of each are all its
// settings, the same one at the same height on each, what differs lit. They
// scroll together. Escape goes back to all the images.
FocusScope {
    id: page

    required property CompareImages pair

    readonly property int count: Math.max(1, pair.sides.length)
    readonly property int gap: count > 2 ? Theme.space16 : Theme.space24
    readonly property real sideWidth: (width - 2 * Theme.space24 - (count - 1) * gap) / count
    // Not wide enough for a label beside its value, or a size beside a name.
    readonly property bool narrow: sideWidth < Theme.infoWidth
    // Where the images are, and their backs.
    readonly property real paneTop: back.y + back.height + Theme.space8 + Theme.controlField + Theme.space8
    readonly property real paneBottom: Theme.space16 + Theme.control + Theme.space8

    // How far they are turned over, 0 to 1: a side is narrowed to its edge, and
    // its back widened from there.
    property real turned: pair.turned ? 1 : 0
    Behavior on turned {
        enabled: page.visible
        NumberAnimation { duration: Theme.turnMs; easing.type: Easing.InOutQuad }
    }

    function takeKeyboard() { keys.forceActiveFocus() }

    Keys.onEscapePressed: Commands.run("library.close")

    Item { id: keys; focus: true }

    // One side of a row: its label and its value, what differs lit.
    component Cell: Item {
        id: cell

        property string label
        property bool block: false
        property var parts: []
        readonly property bool under: block || page.narrow

        function textOf(parts) {
            return parts.map(part => {
                const words = part.text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
                                       .replace(/\n/g, "<br>")
                return part.lit ? "<span style=\"color:" + Theme.accentLit + "; font-weight:" + Theme.weightStrong
                                  + "\">" + words + "</span>" : words
            }).join("")
        }

        height: value.y + value.height

        Text {
            id: name
            y: cell.under ? 0 : Theme.textBody - Theme.textCaption
            text: cell.label
            color: Theme.textDim
            font.pixelSize: Theme.textCaption
            font.weight: Theme.weightMedium
        }
        InfoText {
            id: value
            x: cell.under ? 0 : Theme.infoLabelWidth
            y: cell.under ? name.height + Theme.space2 : 0
            width: cell.width - x
            textFormat: TextEdit.RichText
            text: cell.parts.length > 0 ? cell.textOf(cell.parts) : "none"
            color: cell.parts.length > 0 ? Theme.textSoft : Theme.textDim
        }
    }

    PushButton {
        id: back
        anchors.left: parent.left
        anchors.leftMargin: Theme.space12
        anchors.top: parent.top
        anchors.topMargin: Theme.space16
        look: PushButton.Look.Ghost
        path: Icons.left
        text: "All images"
        command: "library.close"
        controlName: ""
    }
    Text {
        anchors.left: back.right
        anchors.leftMargin: Theme.space12
        anchors.verticalCenter: back.verticalCenter
        text: "Compare"
        color: Theme.text
        font.pixelSize: Theme.textBody
        font.weight: Theme.weightStrong
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }

    PushButton {
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.verticalCenter: back.verticalCenter
        path: page.pair.turned ? Icons.library : Icons.info
        text: page.pair.turned ? "Show the images" : "Show the settings"
        command: "library.turn"
    }

    Repeater {
        model: page.pair.sides

        Item {
            id: side

            required property int index
            required property var modelData

            x: Theme.space24 + index * (page.sideWidth + page.gap)
            width: page.sideWidth
            anchors.top: back.bottom
            anchors.topMargin: Theme.space8
            anchors.bottom: parent.bottom
            anchors.bottomMargin: Theme.space16

            Text {
                id: title
                anchors.left: parent.left
                anchors.verticalCenter: heart.verticalCenter
                width: Math.min(implicitWidth, heart.x - (size.visible ? size.width + Theme.space12 : 0) - Theme.space12)
                text: side.modelData.name
                color: Theme.text
                font.pixelSize: Theme.textBody
                elide: Text.ElideMiddle
            }
            Text {
                id: size
                visible: !page.narrow
                anchors.left: title.right
                anchors.leftMargin: Theme.space12
                anchors.verticalCenter: heart.verticalCenter
                text: side.modelData.size
                color: Theme.textDim
                font.pixelSize: Theme.textBody
            }
            IconButton {
                id: heart
                anchors.right: parent.right
                anchors.top: parent.top
                path: Icons.heart
                favourite: page.pair.hearts.includes(side.modelData.name)
                tip: favourite ? "Remove from favourites" : "Favourite"
                tipSide: Tooltip.Side.Below
                onClicked: Commands.run("library.heart", side.modelData.name)
            }
            Item {
                id: pane

                readonly property rect at: page.pair.place(side.index, width, height, page.pair.factor, page.pair.at)

                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: heart.bottom
                anchors.topMargin: Theme.space8
                anchors.bottom: remove.top
                anchors.bottomMargin: Theme.space8
                clip: true
                visible: page.turned < 0.5
                transform: Scale { origin.x: pane.width / 2; xScale: Math.max(0, 1 - 2 * page.turned) }

                Image {
                    id: picture
                    x: pane.at.x
                    y: pane.at.y
                    width: pane.at.width
                    height: pane.at.height
                    source: side.modelData.image
                    autoTransform: true
                    cache: false
                    asynchronous: true
                    mipmap: true
                    Accessible.role: Accessible.Graphic
                    Accessible.name: side.modelData.name
                }
                Text {
                    anchors.centerIn: parent
                    visible: picture.status === Image.Error
                    text: "This file could not be read"
                    color: Theme.textDim
                    font.pixelSize: Theme.textBody
                }
                MouseArea {
                    id: mouse

                    property point from

                    anchors.fill: parent
                    cursorShape: page.pair.factor <= 1 ? Qt.ArrowCursor
                               : pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
                    onPressed: (event) => {
                        page.takeKeyboard()
                        from = Qt.point(event.x, event.y)
                    }
                    onPositionChanged: (event) => {
                        page.pair.drag(event.x - from.x, event.y - from.y, side.index, width, height)
                        from = Qt.point(event.x, event.y)
                    }
                    onDoubleClicked: (event) => page.pair.toggle(side.index, event.x, event.y, width, height,
                                                                 Screen.devicePixelRatio)
                    // A notch of a wheel is 120; a touchpad gives parts of one.
                    onWheel: (event) => page.pair.wheel(event.angleDelta.y / 120, side.index, event.x, event.y,
                                                        width, height)
                }
            }
            Rectangle {
                id: reverse
                anchors.fill: pane
                visible: page.turned > 0.5
                transform: Scale { origin.x: reverse.width / 2; xScale: Math.max(0, 2 * page.turned - 1) }
                radius: Theme.radiusCard
                color: Theme.card
                border.width: Theme.hairline
                border.color: Theme.lineCard

                Text {
                    visible: !side.modelData.data && page.turned === 1
                    x: Theme.space16
                    y: Theme.space16
                    width: parent.width - 2 * Theme.space16
                    text: "No generation data in this file"
                    color: Theme.textDim
                    font.pixelSize: Theme.textBody
                    wrapMode: Text.Wrap
                }
            }
            PushButton {
                id: remove
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.bottom: parent.bottom
                path: Icons.trash
                text: "Delete"
                onClicked: Commands.run("library.deleteone", side.modelData.name)
            }
        }
    }

    // On the backs, once they are there.
    Flickable {
        id: data
        visible: page.turned === 1
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.top: parent.top
        anchors.topMargin: page.paneTop + Theme.hairline
        anchors.bottom: parent.bottom
        anchors.bottomMargin: page.paneBottom + Theme.hairline
        contentHeight: list.implicitHeight
        boundsBehavior: Flickable.StopAtBounds
        // The mouse selects the text: the wheel and the mark scroll.
        acceptedButtons: Qt.NoButton
        clip: true
        T.ScrollBar.vertical: mark

        Connections {
            target: page.pair
            function onOpenChanged() { data.contentY = 0 }
        }
        Column {
            id: list
            width: data.width
            topPadding: Theme.space16
            bottomPadding: Theme.space16
            spacing: Theme.space10

            Repeater {
                model: page.pair.rows

                Row {
                    id: row

                    required property var modelData

                    leftPadding: Theme.space16
                    spacing: page.gap + 2 * Theme.space16

                    Repeater {
                        model: row.modelData.sides

                        // A file without data says nothing of a row, and keeps its place.
                        Cell {
                            required property int index
                            required property var modelData

                            width: page.sideWidth - 2 * Theme.space16
                            label: row.modelData.label
                            block: row.modelData.block
                            parts: modelData
                            opacity: page.pair.sides[index]?.data ? 1 : 0
                        }
                    }
                }
            }
        }
    }
    ScrollMark {
        id: mark
        visible: data.visible && size < 1
        anchors.right: parent.right
        anchors.top: data.top
        anchors.bottom: data.bottom
    }
}
