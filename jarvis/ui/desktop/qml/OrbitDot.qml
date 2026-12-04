import QtQuick
import "."

/*
  A single small marker travelling round a thin path.

  One moving point does more to suggest a live system than any amount of pulsing:
  it implies something is being tracked. Used sparingly -- one or two per screen.
*/
Item {
    id: orbit

    property real radius: 100
    property color colour: Theme.glow
    property int period: 40000
    property bool reverse: false
    property real dotSize: 2.5
    property real trailOpacity: 0.55

    Item {
        id: rotor
        anchors.fill: parent

        RotationAnimator on rotation {
            from: orbit.reverse ? 360 : 0
            to: orbit.reverse ? 0 : 360
            duration: orbit.period
            loops: Animation.Infinite
            running: true
        }

        Rectangle {
            width: orbit.dotSize
            height: orbit.dotSize
            radius: width / 2
            color: orbit.colour
            opacity: orbit.trailOpacity
            x: rotor.width / 2 + orbit.radius - width / 2
            y: rotor.height / 2 - height / 2
        }
    }
}
