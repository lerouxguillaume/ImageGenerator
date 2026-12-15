pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Effects
import QtQuick.Templates as T

// A short list that opens over the page, under the control it is put in or
// above it (toggle()): one row is chosen with the mouse, or with the arrows and Enter;
// a click elsewhere or Escape closes it. It holds no choice: `current` is
// given, and `picked` says which row was asked for.
T.Menu {
    id: menu

    // The rows, each a text and, for some, a second line under it.
    property list<string> choices
    property list<string> notes
    property int current: -1
    // Opens above the control: for one near the bottom of the window, where a
    // menu under it would be cut to what is left of the window.
    property bool above: false
    // Its name for the assistant: its rows are NAME.0, NAME.1...; empty:
    // they have none.
    property string controlName
    signal picked(int index)
    // A choice of its own over the rows, side by side; empty: none. A press
    // of it leaves the menu open.
    property list<string> segments
    property int segment: -1
    signal segmentPicked(int index)
    // A last row that is a tick, apart from the choices; empty: none. Its
    // press leaves the menu open.
    property string tick
    property bool ticked: false
    property bool tickOffered: true
    signal tickPressed()

    // A press on the control it is put in is that control's, which closes it
    // (toggle()): closed by the press, it would be opened again by the click.
    closePolicy: T.Popup.CloseOnEscape | T.Popup.CloseOnPressOutsideParent

    function toggle() {
        if (visible) close()
        else open()
    }

    y: !parent ? 0 : above ? -height - Theme.space4 : parent.height + Theme.space4
    implicitWidth: Theme.menuWidth
    implicitHeight: rows.contentHeight + 2 * Theme.space6
    // A long list scrolls.
    height: Math.min(implicitHeight, Theme.menuMaxHeight)
    padding: Theme.space6
    // The keyboard goes to the open menu: the arrows, Enter, Escape.
    focus: true
    // The arrows start from the row that is chosen.
    onAboutToShow: {
        currentIndex = current
        if (segments.length > 0) rows.positionViewAtBeginning()
    }

    background: Rectangle {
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
    }
    contentItem: ListView {
        id: rows
        model: menu.contentModel
        currentIndex: menu.currentIndex
        interactive: contentHeight > height
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        header: Item {
            visible: menu.segments.length > 0
            width: rows.width
            height: visible ? over.height + Theme.space6 : 0

            SegmentedControl {
                id: over
                width: parent.width
                choices: menu.segments
                current: menu.segment
                onPicked: (index) => menu.segmentPicked(index)
            }
        }
    }

    Repeater {
        model: menu.choices

        T.MenuItem {
            id: row

            required property int index
            required property string modelData
            readonly property bool chosen: index === menu.current
            readonly property string note: index < menu.notes.length ? menu.notes[index] : ""

            width: menu.availableWidth
            implicitHeight: words.implicitHeight + 2 * Theme.space8
            padding: 0
            hoverEnabled: true
            text: modelData
            onTriggered: menu.picked(index)

            background: Rectangle {
                radius: Theme.radiusSmall
                color: row.highlighted || row.hovered || assist.active ? Theme.hover : "transparent"
            }
            contentItem: Item {
                Column {
                    id: words
                    anchors.left: parent.left
                    anchors.leftMargin: Theme.space10
                    anchors.right: parent.right
                    anchors.rightMargin: Theme.space10
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: Theme.hairline

                    Text {
                        width: parent.width
                        text: row.text
                        color: row.chosen ? Theme.accentText : Theme.text
                        font.pixelSize: Theme.textBody
                        elide: Text.ElideRight
                    }
                    Text {
                        width: parent.width
                        visible: row.note.length > 0
                        text: row.note
                        color: Theme.textDim
                        font.pixelSize: Theme.textCaption
                        wrapMode: Text.Wrap
                    }
                }
            }

            HoverHandler { cursorShape: Qt.PointingHandCursor }
            AssistantPress {
                id: assist
                name: menu.controlName.length > 0 ? menu.controlName + "." + row.index : ""
                corner: Theme.radiusSmall
                onFired: row.triggered()
            }
        }
    }

    T.MenuSeparator {
        visible: menu.tick.length > 0
        width: menu.availableWidth
        height: visible ? implicitHeight : 0
        implicitHeight: Theme.hairline + 2 * Theme.space6
        contentItem: Item {
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: parent.width
                height: Theme.hairline
                color: Theme.line
            }
        }
    }
    // A check box, not a MenuItem, whose press would close the menu.
    T.CheckBox {
        id: box

        visible: menu.tick.length > 0
        enabled: menu.tickOffered
        opacity: enabled ? 1 : Theme.offOpacity
        width: menu.availableWidth
        implicitHeight: visible ? Theme.control : 0
        padding: 0
        hoverEnabled: true
        text: menu.tick
        checked: menu.ticked
        // The choice is the owner's: what is drawn follows it.
        nextCheckState: () => menu.ticked ? Qt.Checked : Qt.Unchecked
        onClicked: menu.tickPressed()
        Keys.onReturnPressed: (event) => { if (!event.isAutoRepeat) click() }
        Keys.onEnterPressed: (event) => { if (!event.isAutoRepeat) click() }

        background: Rectangle {
            radius: Theme.radiusSmall
            color: box.enabled && (box.hovered || box.activeFocus) ? Theme.hover : "transparent"
        }
        contentItem: Item {
            Rectangle {
                id: mark
                anchors.left: parent.left
                anchors.leftMargin: Theme.space10
                anchors.verticalCenter: parent.verticalCenter
                width: Theme.tickSize
                height: Theme.tickSize
                radius: Theme.radiusTiny
                color: menu.ticked ? Theme.accent : "transparent"
                border.width: Theme.hairline
                border.color: menu.ticked ? Theme.accent : Theme.textDim

                Icon {
                    anchors.centerIn: parent
                    visible: menu.ticked
                    path: Icons.check
                    color: Theme.textBright
                    size: Theme.iconTiny
                    stroke: Theme.iconStrokeBold
                }
            }
            Text {
                anchors.left: mark.right
                anchors.leftMargin: Theme.space8
                anchors.verticalCenter: parent.verticalCenter
                text: box.text
                color: Theme.text
                font.pixelSize: Theme.textBody
            }
        }

        HoverHandler { cursorShape: Qt.PointingHandCursor }
    }
}
