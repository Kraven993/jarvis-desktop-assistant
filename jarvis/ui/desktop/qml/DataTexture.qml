import QtQuick
import "."

/*
  Unreadable machine data following a curved path.

  A run of tiny blocks of varying width, tangent to a circle, occupying one sector and
  absent everywhere else. This replaces the uniform tick rings that earlier passes used
  as their main texture: evenly spaced identical marks read as a ruler, whereas blocks
  of irregular width read as *encoded information*, and the eye treats the two very
  differently even at sizes where neither is legible.

  Sector placement matters as much as the marks. The reference carries dense data at
  one or two bearings and nothing at all elsewhere; texture spread evenly over the whole
  circle would just be a busier ring.

  Widths come from a fixed hash of the index, so the pattern is stable across launches
  -- data that reshuffled every frame would read as noise.
*/
Item {
    id: texture

    property real radius: 100
    /// Degrees, 0 at three o'clock.
    property real startAngle: 0
    property real sweep: 70
    property int count: 26
    property real blockHeight: 3
    property color colour: Theme.glowDim
    property real baseOpacity: 0.45
    /// Optional very slow drift along the path. 0 leaves it stationary.
    property int period: 0

    Item {
        id: rotor
        anchors.fill: parent

        RotationAnimator on rotation {
            from: 0
            to: 360
            duration: texture.period > 0 ? texture.period : 1
            loops: Animation.Infinite
            running: texture.period > 0
        }

        Repeater {
            model: texture.count

            delegate: Rectangle {
                required property int index

                readonly property real hash: ((index * 2654435761) % 997) / 997
                readonly property real bearing: texture.startAngle
                                                + (index / texture.count) * texture.sweep
                readonly property real radians: bearing * Math.PI / 180

                // Four width classes, so runs of narrow blocks alternate with the
                // occasional long one -- the visual signature of encoded data.
                width: texture.blockHeight * (hash > 0.86 ? 4.0
                                            : hash > 0.62 ? 2.2
                                            : hash > 0.34 ? 1.3 : 0.6)
                height: texture.blockHeight
                color: texture.colour
                antialiasing: false
                // Gaps: roughly one block in six is simply missing.
                opacity: (hash > 0.12 ? texture.baseOpacity : 0)
                         * (0.55 + 0.45 * hash)

                x: rotor.width / 2 + texture.radius * Math.cos(radians) - width / 2
                y: rotor.height / 2 + texture.radius * Math.sin(radians) - height / 2
                transformOrigin: Item.Center
                rotation: bearing
            }
        }
    }
}
