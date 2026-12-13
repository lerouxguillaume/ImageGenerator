import QtQuick
import ImageGenerator

// How full the graphics card is: a small bar, green, then orange
// when the card is tight and red when it is full; the figures are its
// tip. Without a card the bar is empty and dim, and the tip says so. It
// decides nothing: the share, the level and the tip are given (GpuMeter).
Item {
    id: meter

    // 0 to 1.
    property real used: 0
    // A GpuMeter.Level.
    property int level: GpuMeter.Unknown
    property string tip

    implicitWidth: row.implicitWidth
    implicitHeight: row.implicitHeight
    opacity: level === GpuMeter.Unknown ? Theme.offOpacity : 1
    Accessible.role: Accessible.Indicator
    Accessible.name: tip

    Row {
        id: row
        spacing: Theme.space8

        Text {
            anchors.verticalCenter: parent.verticalCenter
            text: "GPU"
            color: Theme.textDim
            font.pixelSize: Theme.textLabel
        }
        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.meterWidth
            height: Theme.meterHeight
            radius: height / 2
            color: Theme.hover
            clip: true

            Rectangle {
                width: parent.width * meter.used
                height: parent.height
                radius: parent.radius
                color: meter.level === GpuMeter.Full ? Theme.meterFull
                     : meter.level === GpuMeter.Tight ? Theme.meterTight : Theme.ok

                Behavior on width { NumberAnimation { duration: Theme.slideMs } }
                Behavior on color { ColorAnimation { duration: Theme.slideMs } }
            }
        }
    }
    HoverHandler { id: mouse }
    Tooltip {
        text: meter.tip
        side: Tooltip.Side.Below
        visible: mouse.hovered && meter.tip.length > 0
    }
}
