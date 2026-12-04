import QtQuick
import QtQuick.Effects
import "."

/*
  The speech waveform under the readout.

  Not a spectrum: the pipeline reports speech *boundaries* (SpeechStarted /
  SpeechFinished), not samples, so a real FFT display would be a lie dressed as data.
  What this does instead is honest -- an envelope that is alive while the assistant is
  talking and settled when it is not -- and it reads correctly at a glance, which is
  all this element is for.

  Each bar animates a private `amp` property and *binds* its height to it, rather than
  animating `height` directly. That distinction matters: a property value source
  (`NumberAnimation on height`) and a static assignment (`height: 2`) both claim the
  same property, the assignment wins, and every bar sits flat through an entire
  utterance while looking perfectly correct in the source. Animating a property nothing
  else writes to, and deriving height from it, removes the conflict entirely.
*/
Item {
    id: wave

    property int bars: 56
    property color colour: Theme.glow
    property bool active: false
    /// Overall amplitude, 0..1.
    property real level: 1.0

    implicitHeight: 26

    // A soft bloom under the bars while they are moving. Off entirely at rest, so an
    // idle screen pays nothing for it.
    MultiEffect {
        anchors.fill: bars
        source: bars
        blurEnabled: true
        blur: 1.0
        blurMax: 18
        brightness: 0.08
        opacity: wave.active ? 0.65 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.medium } }
    }

    Row {
        id: bars
        layer.enabled: wave.active
        layer.smooth: true
        anchors.centerIn: parent
        spacing: Math.max(1, wave.width / wave.bars * 0.42)

        Repeater {
            model: wave.bars
            delegate: Rectangle {
                id: bar
                required property int index

                // Taper towards both ends so the strip has a shape rather than being a
                // solid block of bars.
                readonly property real taper: {
                    var t = index / (wave.bars - 1)
                    return Math.sin(t * Math.PI)
                }

                // Owned solely by the animation below. Nothing else assigns it.
                property real amp: 0

                readonly property real peak: wave.implicitHeight * 0.82 * taper
                                             * (0.45 + ((index * 67) % 100) / 180)

                width: Math.max(1, wave.width / wave.bars * 0.58)
                radius: width / 2
                color: wave.colour
                anchors.verticalCenter: parent.verticalCenter

                // At rest the strip keeps a faint uneven baseline, so it reads as a
                // settled signal rather than a dotted rule someone forgot to hide.
                height: wave.active
                        ? 2 + amp * peak * wave.level
                        : 1 + (index % 4) * 0.8 * taper

                opacity: wave.active ? (0.35 + 0.55 * taper) : 0.18
                Behavior on opacity { NumberAnimation { duration: Theme.medium } }

                SequentialAnimation on amp {
                    running: wave.active
                    loops: Animation.Infinite
                    PauseAnimation { duration: (bar.index * 149) % 520 }
                    NumberAnimation {
                        to: 1.0
                        duration: 170 + ((bar.index * 53) % 190)
                        easing.type: Easing.OutQuad
                    }
                    NumberAnimation { to: 0.0; duration: 230; easing.type: Easing.InQuad }
                }
            }
        }
    }
}
