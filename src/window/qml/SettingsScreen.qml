pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Dialogs
import QtQuick.Templates as T
import ImageGenerator

// The Settings screen: the folders of the app, the Python packages of the
// import, and what this computer is, one row each: a label with what it is
// for, its value, its buttons. A change is made at once, with no Save.
// Layout only: whether a folder is taken, and what the row of the packages
// says, are SettingsPage's.
Item {
    id: page

    required property SettingsPage settings

    Flickable {
        id: scroll
        anchors.fill: parent
        anchors.rightMargin: mark.width
        contentHeight: column.implicitHeight + 2 * Theme.space24
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        T.ScrollBar.vertical: mark

        Column {
            id: column
            x: Theme.space24
            y: Theme.space24
            width: Math.min(scroll.width - 2 * Theme.space24, Theme.settingsWidth)

            Text {
                text: "Settings"
                color: Theme.text
                font.pixelSize: Theme.textHeading
                font.weight: Theme.weightStrong
                bottomPadding: Theme.space16
                Accessible.role: Accessible.Heading
                Accessible.name: text
            }

            Part { text: "Folders" }
            Repeater {
                model: page.settings.folderCount

                SettingRow {
                    id: folderRow
                    required property int index
                    readonly property var row: page.settings.folders[index]

                    // A typing (the user's, the assistant's) replaces the
                    // field's binding: the field follows the row again here,
                    // unless the keyboard is in it.
                    onRowChanged: if (!field.activeFocus) field.text = row.text
                    label: row.label
                    note: row.note
                    Item {
                        width: parent.width
                        height: field.height + (why.visible ? why.height + Theme.space6 : 0)

                        Field {
                            id: field
                            anchors.left: parent.left
                            anchors.right: choose.left
                            anchors.rightMargin: Theme.space8
                            name: "A folder"
                            controlName: "settings." + folderRow.row.id
                            text: folderRow.row.text
                            onCommitted: (typed) => page.settings.setFolder(folderRow.row.id, typed)
                            // Escape: the folder in use, its refusal let go (QA pass 44).
                            onEscaped: {
                                page.settings.setFolder(folderRow.row.id, folderRow.row.inUse)
                                text = folderRow.row.inUse
                                before = text
                                selectAll()
                            }
                        }
                        PushButton {
                            id: choose
                            anchors.right: openButton.left
                            anchors.rightMargin: Theme.space8
                            anchors.verticalCenter: field.verticalCenter
                            text: "Choose…"
                            onClicked: Commands.run("settings.choose", folderRow.row.id)
                        }
                        PushButton {
                            id: openButton
                            anchors.right: parent.right
                            anchors.verticalCenter: field.verticalCenter
                            look: PushButton.Look.Ghost
                            text: "Open"
                            onClicked: Commands.run("settings.open", folderRow.row.id)
                        }
                        Text {
                            id: why
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: field.bottom
                            anchors.topMargin: Theme.space6
                            visible: text.length > 0
                            text: folderRow.row.why
                            color: Theme.errorText
                            font.pixelSize: Theme.textLabel
                            wrapMode: Text.Wrap
                        }
                    }
                }
            }

            Part {
                visible: page.settings.pythonShown
                text: "Import"
            }
            SettingRow {
                visible: page.settings.pythonShown
                label: "Python packages"
                note: "What an import checks a model with"
                Item {
                    width: parent.width
                    height: Math.max(state.height, buttons.height)

                    Column {
                        id: state
                        anchors.left: parent.left
                        anchors.right: buttons.left
                        anchors.rightMargin: Theme.space16
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: Theme.space4

                        Text {
                            width: parent.width
                            text: page.settings.pythonText
                            color: Theme.text
                            font.pixelSize: Theme.textBody
                            wrapMode: Text.Wrap
                        }
                        Text {
                            width: parent.width
                            visible: text.length > 0
                            text: page.settings.pythonNote
                            color: Theme.textDim
                            font.pixelSize: Theme.textLabel
                            wrapMode: Text.Wrap
                            elide: Text.ElideRight
                            maximumLineCount: 3
                        }
                    }
                    Row {
                        id: buttons
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: Theme.space8

                        PushButton {
                            visible: page.settings.pythonSecondary.length > 0
                            look: PushButton.Look.Ghost
                            text: page.settings.pythonSecondary
                            command: "settings.pythonother"
                        }
                        PushButton {
                            visible: page.settings.pythonPrimary.length > 0
                            text: page.settings.pythonPrimary
                            command: "settings.python"
                        }
                    }
                }
            }

            Part { text: "This computer" }
            SettingRow {
                label: "Graphics card"
                Value { text: page.settings.card }
            }
            SettingRow {
                label: "This build"
                Value { text: page.settings.build }
            }
        }
    }
    ScrollMark {
        id: mark
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom
    }

    // The system's chooser, for the folder SettingsPage says is being chosen.
    FolderDialog {
        id: chooser
        title: "Choose a folder"
        currentFolder: page.settings.chooserStart
        onAccepted: page.settings.chosen(selectedFolder)
        onRejected: page.settings.chosen("")
    }
    Connections {
        target: page.settings
        function onChoosingChanged() {
            if (page.settings.choosing.length > 0) chooser.open()
        }
    }

    // The title of a part of the page.
    component Part: Text {
        topPadding: Theme.space24
        bottomPadding: Theme.space4
        color: Theme.textDim
        font.pixelSize: Theme.textCaption
        font.weight: Theme.weightStrong
        font.capitalization: Font.AllUppercase
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    // A row: its label and what it is for on the left, its value on the
    // right, a line under it.
    component SettingRow: Item {
        id: row
        property string label
        property string note
        default property alias value: place.data
        readonly property real valueWidth: width - Theme.settingsLabelWidth - Theme.space16

        width: column.width
        height: Math.max(labels.implicitHeight, place.childrenRect.height) + 2 * Theme.settingsRowSpace

        Column {
            id: labels
            y: Theme.settingsRowSpace
            width: Theme.settingsLabelWidth
            spacing: Theme.space4

            Text {
                width: parent.width
                text: row.label
                color: Theme.text
                font.pixelSize: Theme.textBody
                font.weight: Theme.weightMedium
                wrapMode: Text.Wrap
            }
            Text {
                width: parent.width
                visible: text.length > 0
                text: row.note
                color: Theme.textDim
                font.pixelSize: Theme.textLabel
                wrapMode: Text.Wrap
            }
        }
        Item {
            id: place
            x: Theme.settingsLabelWidth + Theme.space16
            y: Theme.settingsRowSpace
            width: row.valueWidth
            height: childrenRect.height
        }
        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: Theme.hairline
            color: Theme.lineSoft
        }
    }
    // A value that is only read.
    component Value: Text {
        width: parent.width
        color: Theme.textSoft
        font.pixelSize: Theme.textBody
        wrapMode: Text.Wrap
        textFormat: Text.PlainText
    }
}
