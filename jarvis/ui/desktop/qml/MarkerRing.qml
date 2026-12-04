import QtQuick
import "."

/*
  A handful of small blocks at irregular angles around a circle.

  These are what stop the instrumentation reading as decoration. A ring of evenly
  spaced identical things is a pattern; a few markers at 10, 55, 130, 200, 265 degrees
  are *positions on a scale*, and the eye reads them as measurements even when it has
  no idea what is being measured.

  Irregularity is the whole point. Evenly spaced markers would just be a coarser tick
  ring.
*/
Item {
    id: ring

    property real radius: 100
    /// Degrees, 0 at three o'clock. Deliberately uneven.
    property var angles: [10, 55, 130, 200, 265, 310]
    property real markerLength: 7
    property real markerWidth: 2
    property color colour: Theme.glowDim
    property int period: 0
    property bool reverse: false
    property real baseOpacity: 0.7

    Item {
        id: rotor
        anchors.fill: parent

        RotationAnimator on rotation {
            from: ring.reverse ? 360 : 0
            to: ring.reverse ? 0 : 360
            duration: ring.period > 0 ? ring.period : 1
            loops: Animation.Infinite
            running: ring.period > 0
        }

        Repeater {
            model: ring.angles
            delegate: Rectangle {
                required property var modelData
                required property int index

                readonly property real radians: modelData * Math.PI / 180

                // Alternating lengths, so even six markers do not look like a set.
                width: ring.markerWidth
                height: ring.markerLength * (index % 3 === 0 ? 1.6 : (index % 2 ? 0.7 : 1.0))
                color: ring.colour
                opacity: ring.baseOpacity * (index % 3 === 0 ? 1.0 : 0.6)
                antialiasing: false

                x: rotor.width / 2 + ring.radius * Math.cos(radians) - width / 2
                y: rotor.height / 2 + ring.radius * Math.sin(radians) - height / 2
                transformOrigin: Item.Center
                rotation: modelData + 90
            }
        }
    }
}
