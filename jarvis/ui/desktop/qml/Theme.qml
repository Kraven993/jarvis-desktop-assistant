pragma Singleton
import QtQuick

/*
  The visual system.

  Two rules hold the whole design together:

    * Black is the default state of every pixel. Light is *emitted*, never painted on.
      Nothing is grey-on-grey; a surface is either black or it is glowing because
      something is happening there.
    * One hue. Everything luminous sits between deep instrument blue and near-white
      cyan, and brightness alone carries hierarchy. A second accent colour would make
      this look like a product; a single one makes it look like a machine.

  Amber appears only for faults and green only for a live subsystem, so both keep their
  meaning by being almost never used.
*/
QtObject {
    // --- ground -----------------------------------------------------------
    readonly property color black:        "#00030A"   // the window itself
    readonly property color panel:        "#04080F"   // barely lifted off black
    readonly property color panelEdge:    "#0D1B26"   // panel hairlines
    readonly property color rule:         "#16303E"   // HUD divider lines

    // --- illumination -----------------------------------------------------
    // A ramp, not a palette. Pick by how *bright* a thing should read.
    readonly property color white:        "#F4FCFF"   // the nucleus alone
    readonly property color glowCore:     "#CFEFFF"   // pale blue-white; hottest arcs
    readonly property color shell:        "#0A2836"   // desaturated: the deep shell
    readonly property color glowHot:      "#7FE4FF"
    readonly property color glow:         "#3FC6EE"   // the working accent
    readonly property color glowMid:      "#2B93BC"
    readonly property color glowDim:      "#166C8F"
    readonly property color glowFaint:    "#0D3F57"   // instrument ticks at rest

    // --- semantic ---------------------------------------------------------
    readonly property color fault:        "#E0913C"   // amber, never red
    readonly property color live:         "#3FD9A0"   // a module that is actually up

    // --- text -------------------------------------------------------------
    readonly property color textBright:   "#DCEEF7"
    readonly property color text:         "#8FB2C4"
    readonly property color textDim:      "#4A6675"
    readonly property color textFaint:    "#2A3F4C"

    // --- type -------------------------------------------------------------
    // Segoe UI ships with Windows, so nothing is downloaded and nothing falls back to
    // something wrong. The technical feel comes from tracking and weight, not from a
    // novelty face: wide letter-spacing on light uppercase reads as instrumentation,
    // and it is the single cheapest thing that separates this from a web page.
    readonly property string font: "Segoe UI"
    readonly property string mono: "Consolas"

    // The JARVIS wordmark is not set in a font at all -- it is baked vector geometry
    // in Wordmark.qml, derived from Cinzel. fonts/Cinzel-Variable.ttf stays in the
    // repository as the source of record for that derivation, and because the OFL has
    // to travel with it -- but nothing loads it at runtime, so startup pays nothing
    // for a 125 KB face that renders no glyphs.

    // Large type is rare on purpose. The reactor carries the hierarchy; text is here
    // to label things precisely, not to announce them. Nothing is set above 15px
    // except the clock, which earns it by being the one thing read at a distance.
    readonly property int sizeWordmark: 19   // cap height of the vector wordmark
    readonly property int sizeClock: 15
    readonly property int sizeHeading: 9
    readonly property int sizeReadout: 11   // the status word; secondary to the core
    readonly property int sizeBody: 11
    readonly property int sizeSmall: 10
    readonly property int sizeMicro: 8

    // Tracking is restrained. Wide-spaced caps everywhere is the single loudest
    // "sci-fi UI" tell there is; used sparingly it reads as engraving, used everywhere
    // it reads as a screensaver.
    readonly property real trackWide: 1.9    // the JARVIS wordmark only
    readonly property real trackHead: 1.1    // small labels
    readonly property real trackBody: 0.2

    // --- motion -----------------------------------------------------------
    // Slow. Everything here should feel like heavy machinery holding steady, not like
    // a web page reacting to a click.
    readonly property int fast: 180
    readonly property int medium: 420
    readonly property int slow: 900
    readonly property int breath: 4200

    // --- geometry ---------------------------------------------------------
    readonly property int hairline: 1
    readonly property int bracket: 7        // corner-bracket arm length
    readonly property int gutter: 22
}
