import QtQuick
import QtQuick.Effects
import ImageGenerator

// What is done with the images selected in the Library, over the bottom of
// its grid: how many they are, two side by side, a sheet of them, a copy in a
// dataset of Train (one opened last, or one chosen), the trash, and the cross
// that selects none. `trash`: they are in the trash, and what is done is to
// restore them.
Rectangle {
    id: bar

    property string text
    property bool trash: false
    // The datasets opened last in Train: their names and folders.
    property list<string> datasets
    property list<string> datasetFolders
    // A row of that menu was picked: one of `datasets`, or past them the
    // row that chooses a folder.
    signal datasetPicked(int row)

    implicitWidth: row.implicitWidth + Theme.space16 + Theme.space6
    implicitHeight: row.implicitHeight + 2 * Theme.space6
    radius: Theme.radiusCard
    color: Theme.card
    border.width: Theme.hairline
    border.color: Theme.lineCard

    RectangularShadow {
        anchors.fill: parent
        z: -1
        offset.y: Theme.shadowDrop
        radius: parent.radius
        blur: Theme.shadowBlur
        color: Theme.shadow
    }
    // A click beside its buttons is not one on the image under it.
    MouseArea { anchors.fill: parent }
    Row {
        id: row
        anchors.left: parent.left
        anchors.leftMargin: Theme.space16
        anchors.verticalCenter: parent.verticalCenter
        spacing: Theme.space6

        Text {
            anchors.verticalCenter: parent.verticalCenter
            rightPadding: Theme.space8
            text: bar.text
            color: Theme.text
            font.pixelSize: Theme.textBody
            font.weight: Theme.weightStrong
        }
        PushButton {
            anchors.verticalCenter: parent.verticalCenter
            visible: !bar.trash
            look: PushButton.Look.Ghost
            path: Icons.compare
            text: "Compare"
            command: "library.compare"
        }
        PushButton {
            anchors.verticalCenter: parent.verticalCenter
            visible: !bar.trash
            look: PushButton.Look.Ghost
            path: Icons.library
            text: "Sheet"
            command: "library.sheet"
        }
        PushButton {
            anchors.verticalCenter: parent.verticalCenter
            visible: !bar.trash
            look: PushButton.Look.Ghost
            path: Icons.train
            text: "Add to a dataset"
            enabled: (Commands.why["library.todataset"] ?? "").length === 0
            onClicked: toDataset.toggle()

            Menu {
                id: toDataset
                above: true
                width: Theme.menuWideWidth
                choices: bar.datasets.concat(["Choose a folder…"])
                notes: bar.datasetFolders
                // After the menu has closed: the add puts that dataset first,
                // and rows that change under the press keep the menu open.
                onPicked: (index) => Qt.callLater(bar.datasetPicked, index)
            }
        }
        PushButton {
            anchors.verticalCenter: parent.verticalCenter
            visible: !bar.trash
            look: PushButton.Look.Ghost
            path: Icons.trash
            text: "Delete"
            command: "library.delete"
            keys: ""
        }
        PushButton {
            anchors.verticalCenter: parent.verticalCenter
            visible: bar.trash
            look: PushButton.Look.Ghost
            path: Icons.undo
            text: "Restore"
            command: "library.restore"
        }
        IconButton {
            anchors.verticalCenter: parent.verticalCenter
            path: Icons.x
            tip: "Select none"
            command: "library.unselect"
        }
    }
}
