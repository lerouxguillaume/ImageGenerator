pragma ComponentBehavior: Bound
import QtQuick
import ImageGenerator

// The images made since the app was opened, the newest first, under the image
// shown: a click shows one. While a run goes on its own square is before
// them, with the image forming or the one it is made from; a click there comes back to it.
Rectangle {
    id: strip

    required property ShownImage shown
    required property JobQueue jobs

    height: Theme.stripHeight
    color: "transparent"

    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        height: Theme.hairline
        color: Theme.lineSoft
    }
    StripTile {
        id: making
        visible: strip.shown.running
        anchors.left: parent.left
        anchors.leftMargin: Theme.space16
        anchors.verticalCenter: parent.verticalCenter
        current: strip.shown.watching
        controlName: "create.watch"
        Accessible.name: "The image being made"
        onClicked: Commands.run("create.watch")

        Image {
            visible: !strip.jobs.forming
            anchors.fill: parent
            source: strip.shown.source
            sourceSize.width: 2 * Theme.stripTile
            autoTransform: true
            fillMode: Image.PreserveAspectCrop
            asynchronous: true
            mipmap: true
        }
        FormingImage {
            visible: strip.jobs.forming
            anchors.fill: parent
            frame: strip.jobs.frame
        }
        Rectangle {
            anchors.left: parent.left
            anchors.bottom: parent.bottom
            height: Theme.progressBarHeight
            width: parent.width * Math.max(strip.jobs.progress, 0)
            color: Theme.accentLit
        }
    }
    PushButton {
        id: all
        anchors.right: parent.right
        anchors.rightMargin: Theme.space16
        anchors.verticalCenter: parent.verticalCenter
        look: PushButton.Look.Ghost
        text: "All in Library"
        command: "nav.library"
        // The assistant opens the Library from the icon bar, which has the name.
        controlName: ""
    }
    ListView {
        id: list
        anchors.left: making.visible ? making.right : parent.left
        anchors.leftMargin: making.visible ? Theme.space8 : Theme.space16
        anchors.right: all.left
        anchors.rightMargin: Theme.space16
        anchors.verticalCenter: parent.verticalCenter
        height: Theme.stripTile
        orientation: ListView.Horizontal
        spacing: Theme.space8
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        model: strip.shown.tiles
        currentIndex: strip.shown.tile
        // The one shown is in sight; no row moves by itself otherwise.
        highlightMoveDuration: 0

        delegate: StripTile {
            id: tile

            required property int index
            required property string modelData

            current: index === strip.shown.tile && !strip.shown.watching
            Accessible.name: "Image " + (index + 1)
            onClicked: Commands.run("create.show", strip.shown.fileOfTile(index))

            Image {
                anchors.fill: parent
                source: tile.modelData
                sourceSize.width: 2 * Theme.stripTile
                autoTransform: true
                fillMode: Image.PreserveAspectCrop
                asynchronous: true
                mipmap: true
            }
        }
        // The wheel goes along it.
        WheelHandler {
            onWheel: (event) => {
                const by = event.angleDelta.y !== 0 ? event.angleDelta.y : event.angleDelta.x
                list.contentX = Math.max(list.originX, Math.min(list.contentX - by,
                                         list.originX + Math.max(0, list.contentWidth - list.width)))
            }
        }
    }
}
