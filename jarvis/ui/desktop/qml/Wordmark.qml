import QtQuick
import QtQuick.Window
import "."

/*
  The JARVIS identity.

  This is the approved artwork, not a reconstruction. `assets/JarvisWordmark.png` is
  the hero wordmark lifted straight out of the supplied identity board: cropped to the
  lettering alone and keyed to transparency by luminance, with the metallic gradient
  across the strokes and the small accent in the A preserved exactly as drawn. Nothing
  about the letterforms, weights, proportions or spacing has been touched.

  Earlier passes tried to rebuild these letters as vector geometry and kept producing
  something adjacent but wrong. Fidelity to the approved design matters more here than
  the asset being a vector, so the asset is a lossless PNG.

  Sizing is driven by `capHeight` -- the distance from cap line to baseline, which is
  the only measurement that matters when placing a wordmark. The artwork's cap height
  is 120px of its 145px height, and those ratios are baked in below so callers never
  have to know them.
*/
Item {
    id: mark

    /// Cap-line to baseline, in pixels. Everything else follows.
    property real capHeight: 19
    property url source: "assets/JarvisWordmark.png"

    // Measured from the extracted artwork: 1114 x 145 with a 120px cap height.
    readonly property real __heightPerCap: 1.2083
    readonly property real __widthPerCap: 9.2833

    implicitWidth: capHeight * __widthPerCap
    implicitHeight: capHeight * __heightPerCap

    Image {
        anchors.fill: parent
        source: mark.source
        fillMode: Image.PreserveAspectFit
        smooth: true
        mipmap: true
        // Decode at the size actually drawn, in device pixels, so the mark stays sharp
        // at 125% and 150% scaling rather than being resampled from a layout-pixel
        // bitmap. mipmap keeps the downscale clean at small cap heights.
        sourceSize.width: Math.max(1, Math.round(mark.implicitWidth * Screen.devicePixelRatio))
        sourceSize.height: Math.max(1, Math.round(mark.implicitHeight * Screen.devicePixelRatio))
    }
}
