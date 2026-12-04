import QtQuick
import "."

/*
  A ring of radial tick marks -- the texture that makes a circle read as an instrument
  rather than a decoration.

  Ticks are Rectangles placed on a circle and rotated to point outward. Every tick is a
  single quad, so a 90-tick ring costs the scene graph almost nothing and, more
  importantly, costs the CPU nothing at all once built: rotation happens on the
  container via RotationAnimator, which runs on the render thread. The ring keeps
  turning at a steady rate while Python is busy with Whisper, which is exactly when a
  frozen instrument would be most alarming.
*/
Item {
    id: ring

    property real radius: 100
    property int count: 60
    property real tickLength: 6
    property real tickWidth: 1
    property color colour: Theme.glowDim
    /// Milliseconds per revolution. 0 leaves the ring stationary.
    property int period: 0
    property bool reverse: false
    /// Every nth tick is drawn longer and brighter, like a gauge's major graduations.
    property int majorEvery: 0
    property real majorScale: 2.0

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
            model: ring.count
            delegate: Rectangle {
                id: tick
                required property int index

                readonly property bool major: ring.majorEvery > 0
                                              && (index % ring.majorEvery) === 0
                readonly property real angle: index * 2 * Math.PI / ring.count

                width: ring.tickWidth
                height: major ? ring.tickLength * ring.majorScale : ring.tickLength
                color: ring.colour
                opacity: major ? 1.0 : 0.55
                antialiasing: false   // axis-aligned quads; AA would only cost fill

                x: rotor.width / 2 + ring.radius * Math.cos(angle) - width / 2
                y: rotor.height / 2 + ring.radius * Math.sin(angle) - height / 2
                transformOrigin: Item.Center
                rotation: index * 360 / ring.count + 90
            }
        }
    }
}
