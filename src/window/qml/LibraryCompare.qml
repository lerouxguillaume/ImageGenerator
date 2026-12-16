pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// Two images of the Library side by side, in the place of its grid, the older
// one at the left. The wheel, a drag and a double click zoom and move both at
// once. Under them what differs in their data, each side under its image, then
// in one line what does not. Escape goes back to all.
FocusScope {
    id: page

    required property CompareImages pair

    readonly property real sideWidth: (width - 3 * Theme.space24) / 2

    function takeKeyboard() { keys.forceActiveFocus() }

    Keys.onEscapePressed: Commands.run("library.close")

    Item { id: keys; focus: true }

    // One side of a row: its label and its value, the words of this side only
    // lit.
    component Cell: Item {
        id: cell

        property string label
        property bool block: false
        property var parts: []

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
            y: cell.block ? 0 : Theme.textBody - Theme.textCaption
            text: cell.label
            color: Theme.textDim
            font.pixelSize: Theme.textCaption
            font.weight: Theme.weightMedium
        }
        InfoText {
            id: value
            x: cell.block ? 0 : Theme.infoLabelWidth
            y: cell.block ? name.height + Theme.space2 : 0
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

    Repeater {
        model: page.pair.sides

        Item {
            id: side

            required property int index
            required property var modelData

            x: Theme.space24 + index * (page.sideWidth + Theme.space24)
            width: page.sideWidth
            anchors.top: back.bottom
            anchors.topMargin: Theme.space8
            anchors.bottom: data.top
            anchors.bottomMargin: Theme.space16

            Text {
                id: title
                anchors.left: parent.left
                anchors.verticalCenter: heart.verticalCenter
                width: Math.min(implicitWidth, heart.x - size.width - 2 * Theme.space12)
                text: side.modelData.name
                color: Theme.text
                font.pixelSize: Theme.textBody
                elide: Text.ElideMiddle
            }
            Text {
                id: size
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

    Flickable {
        id: data
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: parent.right
        anchors.rightMargin: Theme.space24
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space16
        // The images keep most of the page: a long list scrolls.
        readonly property real most: Math.round(page.height / 3)
        height: Math.min(contentHeight, most)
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
            spacing: Theme.space8

            Row {
                visible: page.pair.sides.some(side => !side.data)
                spacing: Theme.space24

                Repeater {
                    model: page.pair.sides

                    Text {
                        required property var modelData

                        width: page.sideWidth
                        text: modelData.data ? "" : "No generation data in this file"
                        color: Theme.textDim
                        font.pixelSize: Theme.textBody
                    }
                }
            }
            Repeater {
                model: page.pair.rows

                Row {
                    id: row

                    required property var modelData

                    spacing: Theme.space24

                    // A file without data says nothing of a row, and keeps its place.
                    Cell {
                        width: page.sideWidth
                        label: row.modelData.label
                        block: row.modelData.block
                        parts: row.modelData.left
                        opacity: page.pair.sides[0]?.data ? 1 : 0
                    }
                    Cell {
                        width: page.sideWidth - Theme.space12
                        label: row.modelData.label
                        block: row.modelData.block
                        parts: row.modelData.right
                        opacity: page.pair.sides[1]?.data ? 1 : 0
                    }
                }
            }
            Text {
                visible: text.length > 0
                width: parent.width
                text: page.pair.same
                color: Theme.textDim
                font.pixelSize: Theme.textBody
                wrapMode: Text.Wrap
            }
        }
    }
    ScrollMark {
        id: mark
        visible: size < 1
        anchors.right: parent.right
        anchors.top: data.top
        anchors.bottom: data.bottom
    }
}
