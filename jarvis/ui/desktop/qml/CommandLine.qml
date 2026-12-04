import QtQuick
import "."

/*
  The command line: the same turn as speaking, typed.

  A typed request goes through the trigger the microphone button uses, so it reaches the
  same agent, the same permission gate and the same spoken answer -- it only skips the
  recording and transcription. Framed with the HUD's corner brackets rather than a field
  box, so it reads as part of the instrument rather than a form.
*/
Item {
    id: line

    property bool busy: false
    readonly property alias inputFocus: input.activeFocus
    signal submitted(string text)
    signal cancelRequested()
    /// Esc on an empty line: give the keyboard back to the window (Space speaks again).
    signal releaseFocus()

    implicitHeight: 34

    function focusInput() { input.forceActiveFocus() }
    /// Start typing from anywhere in the window: the first character lands here.
    function typeIn(text) {
        input.forceActiveFocus()
        input.insert(input.cursorPosition, text)
    }
    /// Ctrl+V from anywhere in the window pastes here.
    function pasteIn() {
        input.forceActiveFocus()
        input.paste()
    }

    Rectangle {
        anchors.fill: parent
        color: Theme.panel
        opacity: input.activeFocus ? 0.55 : 0.25
        Behavior on opacity { NumberAnimation { duration: Theme.fast } }
    }

    // The whole frame is the target, not only the line of text inside it.
    MouseArea {
        anchors.fill: parent
        cursorShape: Qt.IBeamCursor
        onPressed: function (mouse) { input.forceActiveFocus(); mouse.accepted = false }
    }

    Repeater {
        model: 4
        delegate: Item {
            required property int index
            readonly property bool atRight: index === 1 || index === 2
            readonly property bool atBottom: index >= 2
            width: Theme.bracket; height: Theme.bracket
            x: atRight ? line.width - width : 0
            y: atBottom ? line.height - height : 0
            Rectangle {
                width: parent.width; height: Theme.hairline
                color: input.activeFocus ? Theme.glowMid : Theme.glowFaint
                y: parent.atBottom ? parent.height - height : 0
            }
            Rectangle {
                width: Theme.hairline; height: parent.height
                color: input.activeFocus ? Theme.glowMid : Theme.glowFaint
                x: parent.atRight ? parent.width - width : 0
            }
        }
    }

    Text {
        id: prompt
        anchors.left: parent.left
        anchors.leftMargin: 12
        anchors.verticalCenter: parent.verticalCenter
        text: "›"
        color: line.busy ? Theme.textFaint : Theme.glowMid
        font.family: Theme.mono
        font.pixelSize: Theme.sizeBody + 2
    }

    TextInput {
        id: input
        objectName: "commandInput"
        anchors.left: prompt.right
        anchors.leftMargin: 8
        anchors.right: parent.right
        anchors.rightMargin: 12
        anchors.verticalCenter: parent.verticalCenter
        color: Theme.textBright
        selectionColor: Theme.glowDim
        selectedTextColor: Theme.white
        font.family: Theme.font
        font.pixelSize: Theme.sizeSmall + 1
        clip: true
        maximumLength: 2000
        readOnly: line.busy
        selectByMouse: true

        Keys.onReturnPressed: line.send()
        Keys.onEnterPressed: line.send()
        Keys.onEscapePressed: {
            if (line.busy) line.cancelRequested()
            else if (input.text.length > 0) input.text = ""
            else line.releaseFocus()
        }

        Text {
            anchors.verticalCenter: parent.verticalCenter
            visible: input.text.length === 0
            text: line.busy ? "WORKING  ·  ESC TO CANCEL" : "TYPE A COMMAND  ·  ENTER TO SEND"
            color: Theme.textFaint
            font.family: Theme.font
            font.pixelSize: Theme.sizeMicro
            font.letterSpacing: Theme.trackHead
        }
    }

    function send() {
        const text = input.text.trim()
        if (line.busy || text.length === 0)
            return
        line.submitted(text)
        input.text = ""
    }
}
