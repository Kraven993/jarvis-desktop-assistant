import QtQuick
import "."

/*
  Phase 7C: the prepared-work review.

  This is NOT a submission control. Approving here records that the user accepts the
  local prepared files as they are -- nothing is sent, uploaded or turned in, and the
  button says so. It slides up from the bottom when `vm.hasReview`; it is not modal,
  because a review is something to read, not an interruption to clear.
*/
Item {
    id: root

    property bool open: vm ? vm.hasReview : false
    // How far the sheet is drawn up, 0..1. Animated only when `open` changes: animating
    // `y` itself also animated every window resize -- including the one at start-up, so
    // an empty sheet slid down across the window on every launch.
    property real reveal: open ? 1 : 0
    Behavior on reveal { NumberAnimation { duration: Theme.medium; easing.type: Easing.OutCubic } }
    visible: reveal > 0.001
    width: parent.width
    height: Math.min(parent.height * 0.62, column.implicitHeight + 40)
    y: parent.height - height * reveal

    Rectangle {
        anchors.fill: parent
        color: Theme.panel
        border.width: Theme.hairline
        border.color: Theme.panelEdge
    }
    Rectangle {
        anchors { left: parent.left; right: parent.right; top: parent.top }
        height: Theme.hairline
        color: Theme.glowMid
    }

    Column {
        id: column
        anchors { fill: parent; margins: 20 }
        spacing: 12

        Text {
            text: "PREPARED WORK · REVIEW"
            color: Theme.glowMid
            font.family: Theme.font
            font.pixelSize: Theme.sizeHeading
            font.letterSpacing: Theme.trackHead
        }
        Text {
            width: parent.width
            text: vm ? vm.reviewTitle : ""
            color: Theme.textBright
            font.family: Theme.font
            font.pixelSize: Theme.sizeBody + 1
            font.weight: Font.Light
            elide: Text.ElideRight
        }

        Flickable {
            width: parent.width
            height: Math.max(60, parent.height - 170)
            clip: true
            contentWidth: width
            contentHeight: body.implicitHeight
            boundsBehavior: Flickable.StopAtBounds

            Text {
                id: body
                width: parent.width
                text: vm ? vm.reviewText : ""
                color: Theme.text
                font.family: Theme.mono
                font.pixelSize: Theme.sizeMicro + 1
                wrapMode: Text.WordWrap
                lineHeight: 1.3
            }
        }

        Text {
            width: parent.width
            visible: vm ? vm.reviewNote.length > 0 : false
            text: vm ? vm.reviewNote : ""
            color: Theme.fault
            font.family: Theme.font
            font.pixelSize: Theme.sizeSmall
            wrapMode: Text.WordWrap
        }

        Row {
            anchors.right: parent.right
            spacing: 9
            DialogButton {
                label: "REJECT"
                onClicked: if (vm) vm.decideReview("reject", "")
            }
            DialogButton {
                label: "REQUEST CHANGES"
                onClicked: if (vm) vm.decideReview("changes", "changes requested from the panel")
            }
            DialogButton {
                label: "APPROVE PREPARED WORK"
                primary: true
                onClicked: if (vm) vm.decideReview("approve", "")
            }
        }
        Text {
            anchors.right: parent.right
            text: "Approving records acceptance of local work. It does not submit or send anything."
            color: Theme.textFaint
            font.family: Theme.font
            font.pixelSize: Theme.sizeMicro
        }
    }
}
