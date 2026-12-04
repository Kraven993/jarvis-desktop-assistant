import QtQuick
import "."

/*
  A distant planetary horizon along the bottom edge.

  Procedural, not a photograph: an enormous dark circle whose upper edge crosses the
  window, a very faint rim, a sparse graticule, and a scatter of settlement points.
  That gives a cinematic floor without shipping a raster that would soften at 150%
  scaling and cost megabytes.

  Deliberately much fainter than the first attempt, which drew one bright arc that
  competed with the core and cut through the text above it. A horizon should be
  something you notice second, and only when you look for it.

  The dots and meridians are placed from a fixed hash of their index, so the lights are
  identical on every launch -- a constellation that reshuffled itself each run would
  read as noise rather than a place.
*/
Item {
    id: horizon
    clip: true

    property color colour: Theme.glow
    property real intensity: 1.0

    // The body of the planet: black, so it occludes rather than draws.
    Rectangle {
        id: globe
        width: horizon.width * 3.4
        height: width
        radius: width / 2
        x: (horizon.width - width) / 2
        y: horizon.height * 0.50
        color: Theme.black

        // The rim: one hairline, low opacity. This is the whole horizon line.
        Rectangle {
            anchors.centerIn: parent
            width: parent.width + 2
            height: width
            radius: width / 2
            color: "transparent"
            border.width: 1
            border.color: horizon.colour
            opacity: 0.26 * horizon.intensity
        }
    }

    // A trace of atmosphere. Wide and extremely faint -- at this opacity it reads as
    // depth rather than as a drawn band.
    Rectangle {
        anchors.centerIn: globe
        width: globe.width + 30
        height: width
        radius: width / 2
        color: "transparent"
        border.width: 15
        border.color: horizon.colour
        opacity: 0.020 * horizon.intensity
    }

    // Graticule: a few meridians converging towards the pole, drawn as thin chords
    // fanning from the globe's centre and clipped by the item. Enough to suggest a
    // surveyed sphere, far too faint to count as a grid.
    Repeater {
        model: 19
        delegate: Rectangle {
            required property int index

            readonly property real spread: (index - 9) * 6.5
            width: Theme.hairline
            height: horizon.height * 0.62
            color: horizon.colour
            opacity: 0.085 * horizon.intensity * (1 - Math.abs(index - 9) / 11)

            x: globe.x + globe.width / 2
            y: globe.y - height * 0.5
            transformOrigin: Item.Bottom
            rotation: spread
        }
    }

    // Two latitude arcs below the rim.
    Repeater {
        model: 4
        delegate: Rectangle {
            required property int index

            anchors.horizontalCenter: globe.horizontalCenter
            width: globe.width - (index + 1) * horizon.width * 0.19
            height: width
            radius: width / 2
            y: globe.y + (index + 1) * horizon.height * 0.105
            color: "transparent"
            border.width: Theme.hairline
            border.color: horizon.colour
            opacity: 0.06 * horizon.intensity
        }
    }

    // Faint horizontal structure above the rim: three hairlines at decreasing opacity,
    // suggesting atmospheric banding. Almost subliminal individually; together they stop
    // the sky above the horizon reading as flat black.
    Repeater {
        model: 3
        delegate: Rectangle {
            required property int index

            anchors.horizontalCenter: parent.horizontalCenter
            width: horizon.width * (0.86 - index * 0.14)
            height: Theme.hairline
            color: horizon.colour
            y: horizon.height * (0.30 + index * 0.13)
            opacity: (0.035 - index * 0.009) * horizon.intensity
        }
    }

    // Distant points above the horizon -- satellites, or stars. A handful, unevenly
    // placed, so the space above the planet has depth rather than being empty.
    Repeater {
        model: 34
        delegate: Rectangle {
            required property int index

            readonly property real hx: ((index * 1103515245 + 12345) % 10007) / 10007
            readonly property real hy: ((index * 22695477 + 1) % 6011) / 6011

            width: 1
            height: 1
            color: horizon.colour
            opacity: (0.10 + 0.22 * hy) * horizon.intensity
            x: hx * horizon.width
            y: hy * horizon.height * 0.52

            SequentialAnimation on opacity {
                running: index % 7 === 0
                loops: Animation.Infinite
                PauseAnimation { duration: (index * 613) % 6000 }
                NumberAnimation { to: 0.03; duration: 3200; easing.type: Easing.InOutSine }
                NumberAnimation { to: 0.26; duration: 3200; easing.type: Easing.InOutSine }
            }
        }
    }

    // Settlements.
    Repeater {
        model: 64
        delegate: Rectangle {
            required property int index

            // Deterministic pseudo-random placement along the visible arc.
            readonly property real t: ((index * 2654435761) % 1000) / 1000
            readonly property real spread: ((index * 40503) % 1000) / 1000
            readonly property real angle: Math.PI + t * Math.PI
            readonly property real rr: globe.width / 2 + 2 + spread * horizon.height * 0.34

            width: 1
            height: 1
            color: index % 9 === 0 ? Theme.glowHot : horizon.colour
            opacity: (0.10 + 0.30 * (1 - spread)) * horizon.intensity

            x: globe.x + globe.width / 2 + rr * Math.cos(angle) - width / 2
            y: globe.y + globe.height / 2 + rr * Math.sin(angle) - height / 2

            SequentialAnimation on opacity {
                running: index % 11 === 0
                loops: Animation.Infinite
                PauseAnimation { duration: (index * 397) % 5000 }
                NumberAnimation { to: 0.04; duration: 2600; easing.type: Easing.InOutSine }
                NumberAnimation { to: 0.30; duration: 2600; easing.type: Easing.InOutSine }
            }
        }
    }
}
