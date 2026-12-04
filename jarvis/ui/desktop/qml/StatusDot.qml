import QtQuick
import "."

/// A small state lamp. Breathes while live so the panel is never completely static.
Rectangle {
    id: dot
    property bool ok: true
    property bool breathing: true

    width: 5
    height: 5
    radius: 2.5
    color: ok ? Theme.live : Theme.fault

    SequentialAnimation on opacity {
        running: dot.breathing
        loops: Animation.Infinite
        NumberAnimation { to: 0.35; duration: 1500; easing.type: Easing.InOutSine }
        NumberAnimation { to: 1.00; duration: 1500; easing.type: Easing.InOutSine }
    }
}
