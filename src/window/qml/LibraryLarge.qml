pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Templates as T
import ImageGenerator

// An image of the Library, open over the grid, which is seen through the dark:
// as large as it fits, the newer and the older one at its sides, and at its
// right a card with its data and what it was made from, each of which opens.
// The arrows go through the images. A click on the dark closes it, as its
// cross and Escape do.
FocusScope {
    id: page

    required property LibraryView view

    // To the page itself and not to what had the keys in it: a text of the
    // image before, which may be gone.
    function takeKeyboard() { keys.forceActiveFocus() }

    Keys.onLeftPressed: Commands.run("library.previous")
    Keys.onRightPressed: Commands.run("library.next")
    Keys.onEscapePressed: Commands.run("library.close")

    Item { id: keys; focus: true }

    // Everything the page under it would take of the mouse stops here.
    Rectangle {
        anchors.fill: parent
        color: Theme.scrimDark

        MouseArea {
            anchors.fill: parent
            acceptedButtons: Qt.AllButtons
            hoverEnabled: true
            onClicked: (event) => { if (event.button === Qt.LeftButton) Commands.run("library.close") }
            onWheel: {}
        }
    }
    // A click there is not one on the dark: the image, the card, and an arrow
    // or a button that is faint.
    component Solid: MouseArea {
        onPressed: page.takeKeyboard()
    }
    component Label: Text {
        color: Theme.textDim
        font.pixelSize: Theme.textCaption
        font.weight: Theme.weightMedium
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
        command: "library.close"
    }
    Text {
        id: title
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.verticalCenter: closer.verticalCenter
        width: Math.min(implicitWidth, heart.x - x - more.width - 2 * Theme.space12)
        text: page.view.name
        color: Theme.text
        font.pixelSize: Theme.textBody
        font.weight: Theme.weightStrong
        elide: Text.ElideMiddle
    }
    Text {
        id: more
        anchors.left: title.right
        anchors.leftMargin: Theme.space12
        anchors.verticalCenter: closer.verticalCenter
        text: [page.view.sizeText, page.view.position].filter(part => part.length > 0).join("  ·  ")
        color: Theme.textDim
        font.pixelSize: Theme.textBody
    }

    IconButton {
        id: heart
        anchors.right: closer.left
        anchors.rightMargin: Theme.space4
        anchors.verticalCenter: closer.verticalCenter
        path: Icons.heart
        tip: page.view.favourite ? "Remove from favourites" : "Favourite"
        tipSide: Tooltip.Side.Below
        favourite: page.view.favourite
        command: "library.favourite"
    }
    Item {
        id: middle
        anchors.left: parent.left
        anchors.leftMargin: Theme.space24
        anchors.right: card.left
        anchors.rightMargin: Theme.space8
        anchors.top: closer.bottom
        anchors.topMargin: Theme.space12
        anchors.bottom: parent.bottom
        anchors.bottomMargin: Theme.space24

        Solid { anchors.fill: newer }
        Solid { anchors.fill: older }
        IconButton {
            id: newer
            anchors.left: parent.left
            anchors.verticalCenter: parent.verticalCenter
            path: Icons.left
            tip: "Newer image"
            command: "library.previous"
        }
        IconButton {
            id: older
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            path: Icons.right
            tip: "Older image"
            command: "library.next"
        }
        Image {
            id: picture
            anchors.left: newer.right
            anchors.leftMargin: Theme.space10
            anchors.right: older.left
            anchors.rightMargin: Theme.space10
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            source: page.view.image
            fillMode: Image.PreserveAspectFit
            autoTransform: true
            cache: false
            asynchronous: true
            retainWhileLoading: true
            mipmap: true
            Accessible.role: Accessible.Graphic
            Accessible.name: page.view.name

            // The image as it is drawn, without the room around it.
            Solid {
                anchors.centerIn: parent
                width: picture.paintedWidth
                height: picture.paintedHeight
            }
        }
        Text {
            anchors.centerIn: picture
            visible: picture.status === Image.Error
            text: "This file could not be read"
            color: Theme.textDim
            font.pixelSize: Theme.textBody
        }
    }

    Rectangle {
        id: card
        anchors.right: parent.right
        anchors.rightMargin: Theme.space16
        anchors.top: middle.top
        anchors.bottom: middle.bottom
        width: Theme.infoWidth + 2 * Theme.space16
        radius: Theme.radiusCard
        color: Theme.card
        border.width: Theme.hairline
        border.color: Theme.lineCard

        Solid { anchors.fill: parent }
    }
    Item {
        id: side
        anchors.fill: card
        anchors.margins: Theme.space16

        Flickable {
            id: scroll
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.bottom: toCreate.top
            anchors.bottomMargin: Theme.space16
            contentHeight: data.implicitHeight
            boundsBehavior: Flickable.StopAtBounds
            // The mouse selects the text: the wheel and the mark scroll.
            acceptedButtons: Qt.NoButton
            clip: true
            T.ScrollBar.vertical: mark

            Connections {
                target: page.view
                function onChosen() {
                    scroll.contentY = 0
                    if (page.visible) page.takeKeyboard()
                }
            }
            Column {
                id: data
                width: scroll.width - Theme.space12
                spacing: Theme.space10

                Text {
                    visible: page.view.rows.length === 0
                    width: parent.width
                    text: "No generation data in this file"
                    color: Theme.textDim
                    font.pixelSize: Theme.textBody
                    wrapMode: Text.Wrap
                }
                Repeater {
                    model: page.view.rows

                    Item {
                        id: row

                        required property var modelData

                        width: data.width
                        height: value.y + value.height

                        Label {
                            id: label
                            y: row.modelData.block ? 0 : value.y + (Theme.textBody - Theme.textCaption)
                            text: row.modelData.label
                        }
                        InfoText {
                            id: value
                            x: row.modelData.block ? 0 : Theme.infoLabelWidth
                            y: row.modelData.block ? label.height + Theme.space2 : 0
                            width: parent.width - x
                            text: row.modelData.value
                        }
                    }
                }
                Label {
                    visible: page.view.steps.length > 0
                    topPadding: Theme.space10
                    text: "MADE FROM"
                }
                Repeater {
                    model: page.view.steps

                    HistoryStep {
                        required property var modelData

                        width: data.width
                        what: modelData.what
                        file: modelData.file
                        thumb: modelData.thumb
                        here: modelData.here
                        onClicked: Commands.run("library.open", modelData.file)
                    }
                }
            }
        }
        ScrollMark {
            id: mark
            anchors.left: scroll.right
            anchors.top: scroll.top
            anchors.bottom: scroll.bottom
        }
        PushButton {
            id: toCreate
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: buttons.top
            anchors.bottomMargin: Theme.space8
            look: PushButton.Look.Primary
            text: "Open in Create"
            command: "library.tocreate"
        }
        Row {
            id: buttons
            anchors.left: parent.left
            anchors.bottom: parent.bottom
            spacing: Theme.space8

            PushButton {
                width: (side.width - buttons.spacing) / 2
                path: Icons.copy
                text: "Copy"
                command: "library.copy"
            }
            PushButton {
                width: (side.width - buttons.spacing) / 2
                path: Icons.trash
                text: "Delete"
                keys: ""
                command: "library.delete"
            }
        }
    }

    // The second click of a double click on a tile is not one on what came
    // under the mouse meanwhile: the dark, which would close the image, or Delete.
    onVisibleChanged: if (visible) second.restart()
    Timer {
        id: second
        interval: Application.styleHints.mouseDoubleClickInterval
    }
    MouseArea {
        anchors.fill: parent
        visible: second.running
        acceptedButtons: Qt.AllButtons
    }
}
