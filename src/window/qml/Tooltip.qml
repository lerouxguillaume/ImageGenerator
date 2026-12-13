import QtQuick
import QtQuick.Templates as T

// A few words about the control it is put in, light on the dark window,
// shown a moment after the mouse stops on the control: above it, or below,
// or at its right. The control says when (visible: hovered). One that would
// go past an edge of the window is moved in.
T.ToolTip {
    id: tip

    enum Side { Above, Below, Right }

    property int side: Tooltip.Side.Above

    x: side === Tooltip.Side.Right ? parent.width + Theme.space8 : (parent.width - width) / 2
    y: side === Tooltip.Side.Right ? (parent.height - height) / 2
     : side === Tooltip.Side.Below ? parent.height + Theme.space8 : -height - Theme.space8
    implicitWidth: words.implicitWidth + 2 * Theme.space8
    implicitHeight: words.implicitHeight + 2 * Theme.space4
    padding: 0
    margins: Theme.space4
    delay: Theme.tipDelayMs
    closePolicy: T.Popup.NoAutoClose

    background: Rectangle {
        radius: Theme.radiusSmall
        color: Theme.tipBack
    }
    contentItem: Text {
        id: words
        text: tip.text
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        color: Theme.tipText
        font.pixelSize: Theme.textLabel
        font.weight: Theme.weightMedium
    }
}
