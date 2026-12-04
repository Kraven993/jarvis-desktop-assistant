import QtQuick
import "."

/*
  The reactor: a manufactured object standing in a dark room.

  Every previous version drew it as strokes -- concentric arcs on black -- and no
  amount of extra rings, brighter cyan or added "mechanical" outlines could fix that,
  because the problem was never detail. It was that nothing had a surface. With no
  filled area there is no material, nowhere for a specular edge to sit, and no way to
  tell structure from energy except by opacity. Concentric partial arcs plus continuous
  rotation is also, precisely, the visual grammar of a loading spinner.

  The model here is different in kind:

      STRUCTURE   is filled surface        -- ReactorHousing, CentralWell
      ENERGY      is light emitted from it -- ApertureRing
      ENVIRONMENT is what the light falls on -- ReactorLighting

  Assembly, back to front:

      lighting     the spill onto the surrounding dark
      housing      filled annular plates with gradients and bevels
      specular     short discontinuous highlights on selected band edges
      apertures    ten emitting windows cut into the recessed channel
      well         a dark bore at the centre, ringed by one bright hairline
      instruments  thin peripheral arcs and graduations, outside the housing

  The housing does not rotate. A faceplate is bolted down; only the light changes.
*/
Item {
    id: root

    /// idle | listening | transcribing | thinking | tool | speaking | error
    property string state_: "idle"
    /// 0..1 speech envelope, supplied by Main.
    property real level: 0

    readonly property bool isListening: state_ === "listening"
    readonly property bool isTranscribing: state_ === "transcribing"
    readonly property bool isThinking: state_ === "thinking" || state_ === "tool"
    readonly property bool isSpeaking: state_ === "speaking"
    readonly property bool isError: state_ === "error"
    readonly property bool isIdle: state_ === "idle"

    readonly property color live: isError ? Theme.fault : Theme.glow
    readonly property color hot: isError ? Theme.fault : Theme.glowHot

    readonly property real unit: Math.min(width, height)
    readonly property real r: unit / 2

    implicitWidth: 560
    implicitHeight: 560

    property real energy: isIdle ? 0.0 : (isSpeaking || isListening ? 1.0 : 0.7)
    Behavior on energy { NumberAnimation { duration: 700; easing.type: Easing.InOutQuad } }

    // ------------------------------------------------------------ environment
    ReactorLighting {
        anchors.centerIn: parent
        width: root.unit * 1.55
        height: width
        tint: Theme.glow
        strength: root.isError ? 0.45 : (0.85 + 0.35 * root.energy)
        Behavior on strength { NumberAnimation { duration: 800 } }
    }

    // ---------------------------------------------------------------- housing
    // Outer edge at 0.84 of the radius, leaving the band beyond it for peripheral
    // instrumentation. The reference's housing is about 44% of frame width against
    // roughly 54% for its outermost arcs, and holding that ratio is what keeps the
    // object looking seated inside a larger instrument rather than filling the frame.
    ReactorHousing {
        id: housing
        anchors.fill: parent
        shellOuter: 0.84
        shellInner: 0.70
        channelInner: 0.375
        innerBandInner: 0.272
        energy: root.energy
    }

    // Specular edges: short, discontinuous highlights along selected band boundaries.
    // Deliberately not full outlines -- an edge catches light where it faces the source
    // and goes dark where it does not, so outlining every boundary would flatten the
    // object back into line art.
    ArcRing {
        anchors.fill: parent
        radius: root.r * 0.84
        thickness: 1
        colour: root.live
        segments: [[-128, 96], [22, 41], [128, 63]]
        peakAt: 0.22
        opacity: 0.52 + 0.20 * root.energy
    }

    ArcRing {
        anchors.fill: parent
        radius: root.r * 0.70
        thickness: 1
        colour: root.hot
        segments: [[-96, 128], [64, 47], [162, 78]]
        peakAt: 0.18
        opacity: 0.66 + 0.25 * root.energy
    }

    ArcRing {
        anchors.fill: parent
        radius: root.r * 0.375
        thickness: 1
        colour: root.hot
        segments: [[-142, 108], [34, 86], [186, 52]]
        opacity: 0.60 + 0.25 * root.energy
    }

    // --------------------------------------------------------------- emission
    ApertureRing {
        anchors.fill: parent
        bandCentre: 0.495
        apertureWidth: 0.262
        apertureLength: 0.170
        core: Theme.glowCore
        edge: Theme.glow
        energy: root.energy
        active: !root.isIdle
        // On a fault the emitters drop back rather than changing colour: the cyan
        // structure is still plainly there, just no longer the brightest thing.
        opacity: root.isError ? 0.42 : 1.0
        Behavior on opacity { NumberAnimation { duration: 600 } }
    }

    // ------------------------------------------------------------------- well
    CentralWell {
        anchors.centerIn: parent
        width: root.unit * 0.277
        height: width
        rim: root.live
        hot: root.hot
        energy: root.energy
        fault: root.isError
    }

    // ------------------------------------------- peripheral instrumentation
    // Everything from here outwards sits beyond the housing. It is instrumentation
    // around the machine rather than part of it -- which is exactly what the earlier
    // passes mistook for the machine itself.
    TickRing {
        anchors.fill: parent
        radius: root.r * 0.955
        count: 144
        tickLength: root.r * 0.014
        colour: Theme.shell
        majorEvery: 12
        majorScale: 2.6
        opacity: 0.55
    }

    ArcRing {
        anchors.fill: parent
        radius: root.r * 0.995
        thickness: 1
        colour: root.live
        segments: [[-132, 171], [96, 27]]
        peakAt: 0.09
        opacity: 0.62 + 0.20 * root.energy
    }

    ArcRing {
        anchors.fill: parent
        radius: root.r * 0.915
        thickness: 1
        colour: Theme.glowDim
        segments: [[38, 84], [166, 121]]
        opacity: 0.42
    }

    MarkerRing {
        anchors.fill: parent
        radius: root.r * 0.885
        angles: [8, 52, 61, 97, 176, 241, 299, 334]
        markerLength: root.r * 0.032
        markerWidth: 1
        colour: Theme.glowDim
        baseOpacity: 0.30 + 0.22 * root.energy
    }

    // ------------------------------------------------------------ data texture
    // Dense at two bearings, absent elsewhere. Uneven sector density is the point: a
    // ring of texture all the way round is decoration, whereas a run of unreadable
    // blocks at one bearing and nothing at the next reads as a machine that is
    // instrumented where it needs to be.
    DataTexture {
        anchors.fill: parent
        radius: root.r * 0.775
        startAngle: -74
        sweep: 96
        count: 44
        blockHeight: Math.max(2, root.r * 0.011)
        colour: root.live
        baseOpacity: 0.34 + 0.20 * root.energy
    }

    DataTexture {
        anchors.fill: parent
        radius: root.r * 0.745
        startAngle: -58
        sweep: 54
        count: 26
        blockHeight: Math.max(1, root.r * 0.007)
        colour: Theme.glowDim
        baseOpacity: 0.30
    }

    DataTexture {
        anchors.fill: parent
        radius: root.r * 0.79
        startAngle: 108
        sweep: 74
        count: 34
        blockHeight: Math.max(2, root.r * 0.009)
        colour: Theme.glowDim
        baseOpacity: 0.26
    }

    // The one piece of texture that drifts, and extremely slowly -- a five minute
    // revolution is below the threshold at which the eye reads motion at all, but it
    // stops the reactor looking like a still image.
    DataTexture {
        anchors.fill: parent
        radius: root.r * 0.905
        startAngle: 14
        sweep: 58
        count: 30
        blockHeight: Math.max(1, root.r * 0.007)
        colour: Theme.glowDim
        baseOpacity: 0.22
        period: root.isThinking ? 64000 : 300000
    }

    // --------------------------------------------------------- rectilinear marks
    // Screen-aligned, and deliberately not rotated with anything. The reference sets
    // rectilinear interface marks against circular mechanical geometry, and that
    // tension is a large part of why the reactor reads as an object sitting *inside*
    // an interface rather than as the interface itself.
    Column {
        x: root.width / 2 - root.r * 0.995
        y: root.height / 2 - root.r * 0.055
        spacing: root.r * 0.030
        opacity: 0.42

        Repeater {
            model: 3
            delegate: Rectangle {
                required property int index
                width: root.r * (index === 1 ? 0.085 : 0.052)
                height: Theme.hairline
                color: Theme.glowDim
            }
        }
    }

    Item {
        x: root.width / 2 + root.r * 0.925
        y: root.height / 2 - root.r * 0.075
        width: root.r * 0.085
        height: root.r * 0.150
        opacity: 0.44

        // A bracket opening away from the reactor.
        Rectangle {
            width: parent.width * 0.5; height: Theme.hairline
            color: Theme.glowDim
        }
        Rectangle {
            width: Theme.hairline; height: parent.height
            x: parent.width * 0.5
            color: Theme.glowDim
        }
        Rectangle {
            width: parent.width * 0.5; height: Theme.hairline
            y: parent.height - Theme.hairline
            color: Theme.glowDim
        }
        Rectangle {
            width: parent.width * 0.72; height: Theme.hairline
            x: parent.width * 0.5
            y: parent.height * 0.5
            color: Theme.glow
            opacity: 0.7
        }
    }

    // ------------------------------------------------------------ specular point
    // One small highlight on the outer arc, with a faint cross. A single point of
    // specular return establishes where the light is coming from; without it the
    // glow is rotationally uniform and the object has no lighting direction at all.
    Item {
        readonly property real bearing: -118 * Math.PI / 180
        x: root.width / 2 + root.r * 0.995 * Math.cos(bearing) - width / 2
        y: root.height / 2 + root.r * 0.995 * Math.sin(bearing) - height / 2
        width: root.r * 0.09
        height: width
        opacity: 0.75

        Rectangle {
            anchors.centerIn: parent
            width: Math.max(2, root.r * 0.015)
            height: width
            radius: width / 2
            color: Theme.white
        }
        Rectangle {
            anchors.centerIn: parent
            width: parent.width
            height: Theme.hairline
            color: Theme.white
            opacity: 0.35
        }
        Rectangle {
            anchors.centerIn: parent
            width: Theme.hairline
            height: parent.height * 0.62
            color: Theme.white
            opacity: 0.28
        }
    }

    // A single slow orbiting marker -- the only element still travelling, so the
    // reactor reads as powered without reading as spinning.
    OrbitDot {
        anchors.fill: parent
        radius: root.r * 0.955
        colour: root.live
        dotSize: Math.max(2, root.r * 0.012)
        period: root.isThinking ? 14000 : 68000
        trailOpacity: 0.35 + 0.4 * root.energy
    }

    // One soft amber flash on entering a fault, then nothing. The interface reports a
    // problem; it does not sit there alarmed about it.
    Rectangle {
        anchors.centerIn: parent
        width: root.unit * 0.72
        height: width
        radius: width / 2
        color: "transparent"
        border.width: 1
        border.color: Theme.fault
        opacity: 0

        SequentialAnimation on opacity {
            running: root.isError
            NumberAnimation { from: 0; to: 0.5; duration: 150 }
            NumberAnimation { to: 0; duration: 1300; easing.type: Easing.OutQuad }
        }
    }
}
