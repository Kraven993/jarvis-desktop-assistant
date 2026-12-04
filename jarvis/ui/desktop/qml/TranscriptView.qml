import QtQuick
import "."

/*
  The exchange, as HUD lines rather than chat bubbles.

  Speaker labels are tiny tracked capitals in the margin and the text sits flush left
  beneath them -- a log, not a conversation. Bubbles, avatars and alternating alignment
  are exactly the generic assistant pattern this redesign exists to get away from.
*/
ListView {
    id: view

    property var source: null

    model: source
    clip: true
    spacing: 12
    boundsBehavior: Flickable.StopAtBounds

    // Follows the newest line unless the user has scrolled up to read. Decided only by
    // the user's own scrolling: deciding it from every contentY change unpinned the view
    // whenever a long reply animated in, and later replies then landed out of sight.
    property bool pinned: true
    onMovementEnded: pinned = atYEnd

    function scrollToEnd() {
        if (pinned)
            positionViewAtEnd()
    }

    onCountChanged: Qt.callLater(scrollToEnd)
    onContentHeightChanged: Qt.callLater(scrollToEnd)

    delegate: Item {
        id: entry
        required property string speaker
        required property string text
        required property string kind

        width: view.width
        height: column.implicitHeight

        Column {
            id: column
            width: entry.width
            spacing: 3

            // The slide lives on the column, never on the delegate's y: a ListView
            // positions delegates by setting y, so animating it there stacks every
            // entry on top of the last one.
            y: 6
            NumberAnimation on y {
                to: 0; duration: Theme.medium; easing.type: Easing.OutCubic; running: true
            }

            Row {
                spacing: 7
                Rectangle {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 4; height: Theme.hairline
                    color: entry.kind === "error" ? Theme.fault : Theme.glowMid
                }
                Text {
                    text: entry.speaker.toUpperCase()
                    color: entry.kind === "error" ? Theme.fault
                         : entry.kind === "user" ? Theme.textFaint : Theme.glowMid
                    font.family: Theme.font
                    font.pixelSize: Theme.sizeMicro
                    font.letterSpacing: 1.8
                    font.weight: Font.DemiBold
                }
            }

            Text {
                width: column.width
                text: entry.text
                color: entry.kind === "user" ? Theme.textDim
                     : entry.kind === "error" ? Theme.fault : Theme.text
                font.family: Theme.font
                font.pixelSize: Theme.sizeSmall
                font.weight: Font.Light
                wrapMode: Text.WordWrap
                lineHeight: 1.35
            }
        }

        opacity: 0
        NumberAnimation on opacity { to: 1; duration: Theme.medium; running: true }
    }
}
