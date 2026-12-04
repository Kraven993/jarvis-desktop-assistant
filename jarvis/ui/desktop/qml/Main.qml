import QtQuick
import QtQuick.Window
import "."

/*
  The JARVIS window: one continuous HUD.

  There is no navigation, and there are no columns. The reactor sits at the optical
  centre and everything else is placed *in relation to it* -- identity and clock pinned
  to the top corners, a peripheral telemetry line low on the left, and transient
  readouts that appear beside the core only while there is something to say.

  What is deliberately absent matters more than what is present. No module list, no
  permanent activity log, no status cards, no sidebar. An idle screen is the reactor,
  four small pieces of text and the horizon; if that looks empty, it is because nothing
  is happening, which is the honest thing for it to look like.

  Frameless, because a native title bar's light chrome would undo the whole design.
  Dragging and resizing use Qt's own startSystemMove/startSystemResize, so snapping and
  aero-shake behave like Windows rather than an approximation of it.
*/
Window {
    id: window

    width: 1120
    height: 820
    minimumWidth: 900
    minimumHeight: 700
    // Shown by app.py once it is placed and has its taskbar identity.
    visible: false
    title: "JARVIS"
    color: "transparent"
    flags: Qt.Window | Qt.FramelessWindowHint

    readonly property string state_: vm ? vm.state : "idle"
    readonly property bool busy: state_ !== "idle" && state_ !== "error"
    readonly property bool speaking: state_ === "speaking"

    // Speech envelope. The pipeline reports boundaries, not samples, so this is an
    // honest approximation driven while speech plays -- never a fabricated spectrum
    // presented as analysis.
    property real speechLevel: 0
    SequentialAnimation on speechLevel {
        running: window.speaking
        loops: Animation.Infinite
        NumberAnimation { to: 0.95; duration: 260; easing.type: Easing.OutQuad }
        NumberAnimation { to: 0.45; duration: 200; easing.type: Easing.InOutSine }
        NumberAnimation { to: 0.80; duration: 300; easing.type: Easing.InOutSine }
        NumberAnimation { to: 0.35; duration: 240; easing.type: Easing.InOutSine }
    }
    onSpeakingChanged: if (!speaking) speechLevel = 0

    /// Scene coordinates of the listen control's centre, for interaction tests.
    ///
    /// mapToItem is a function call rather than a reactive expression, so the binding
    /// is given dependencies explicitly; without them it evaluates once, before layout,
    /// and reports the item's own coordinates forever.
    readonly property point micCentre: {
        void window.width; void window.height
        void micControl.x; void micControl.y
        return micControl.mapToItem(null, micControl.width / 2, micControl.height / 2)
    }

    Rectangle {
        id: shell
        anchors.fill: parent
        color: Theme.black
        border.width: Theme.hairline
        border.color: Theme.panelEdge

        // ------------------------------------------------------------ backdrop
        Horizon {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: parent.height * 0.30
            colour: Theme.glow
            intensity: window.state_ === "error" ? 0.5 : (window.busy ? 1.0 : 0.8)
            Behavior on intensity { NumberAnimation { duration: Theme.slow } }
        }

        // -------------------------------------------------------------- corners
        // Identity and time. Small, dim, pinned out of the way -- the two things worth
        // keeping on screen permanently, and nothing else.
        Item {
            id: titleBar
            anchors { top: parent.top; left: parent.left; right: parent.right }
            height: 52

            // Handlers, not a MouseArea that calls startSystemMove() on press: Windows' move
            // loop swallows the release, the MouseArea stayed "pressed" and kept the mouse
            // grab, and after a double-click the close button stopped responding. The
            // move now starts only once the pointer is actually dragged.
            DragHandler {
                target: null
                onActiveChanged: if (active) window.startSystemMove()
            }
            TapHandler {
                onDoubleTapped: window.visibility = window.visibility === Window.Maximized
                                                    ? Window.Windowed : Window.Maximized
            }

            Row {
                anchors.left: parent.left
                anchors.leftMargin: Theme.gutter
                anchors.verticalCenter: parent.verticalCenter
                spacing: 9

                Rectangle {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 4; height: 4; radius: 2
                    color: window.state_ === "error" ? Theme.fault : Theme.glow
                    opacity: window.busy ? 1 : 0.45
                    Behavior on opacity { NumberAnimation { duration: Theme.medium } }
                }

                Column {
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 6

                    // The identity: designed vector geometry, not set text. See
                    // Wordmark.qml for how it was derived and why it is baked.
                    Wordmark {
                        capHeight: Theme.sizeWordmark
                        // The artwork already carries its own metallic tone; opacity is
                        // the only adjustment, so the approved design is not altered.
                        opacity: 0.88
                    }

                    // The designation the name expands to. Small and faint enough to
                    // read as a plate on a chassis rather than as a tagline -- one
                    // step up in size and it becomes marketing.
                    Text {
                        text: "JUST A RATHER VERY INTELLIGENT SYSTEM"
                        color: Theme.textFaint
                        font.family: Theme.font
                        font.pixelSize: 7
                        font.letterSpacing: 0.95
                        opacity: 0.52
                    }
                }
            }

            Row {
                anchors.right: parent.right
                anchors.rightMargin: Theme.gutter - 4
                anchors.verticalCenter: parent.verticalCenter
                spacing: 16

                Column {
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 1

                    Text {
                        anchors.right: parent.right
                        text: vm ? vm.clock : ""
                        color: Theme.text
                        font.family: Theme.font
                        font.pixelSize: Theme.sizeClock
                        font.weight: Font.Light
                    }
                    Text {
                        anchors.right: parent.right
                        text: vm ? vm.date : ""
                        color: Theme.textFaint
                        font.family: Theme.mono
                        font.pixelSize: Theme.sizeMicro
                    }
                }

                Row {
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 0
                    WindowButton { kind: "minimise"; onClicked: window.showMinimized() }
                    WindowButton { kind: "close"; onClicked: window.close() }
                }
            }
        }

        // ---------------------------------------------------------- the core
        // Centred on the window and sized from the shorter dimension, so it stays
        // circular and dominant at any aspect. Everything else is positioned from it.
        ReactorCore {
            id: core
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.verticalCenter: parent.verticalCenter
            // Sits just above centre. The offset was -0.085, which left an obvious band
            // of dead space under the control cluster. The gaps below are tightened to
            // match, because the sensor node is taller than the plate it replaced and
            // was running off the bottom edge at -0.025.
            anchors.verticalCenterOffset: -parent.height * 0.055
            width: Math.min(parent.width * 0.51, parent.height * 0.70)
            height: width
            state_: window.state_
            level: window.speechLevel
        }

        // The status word. Small and quiet -- a system state, not a headline. The core
        // has already said what is happening; this only names it.
        Text {
            id: readout
            anchors.horizontalCenter: core.horizontalCenter
            anchors.top: core.bottom
            anchors.topMargin: 12
            text: vm ? vm.status.toUpperCase() : ""
            color: window.state_ === "error" ? Theme.fault : Theme.textFaint
            font.family: Theme.font
            font.pixelSize: Theme.sizeReadout - 1
            font.letterSpacing: 2.0

            opacity: 1
            onTextChanged: readoutFade.restart()
            SequentialAnimation {
                id: readoutFade
                NumberAnimation { target: readout; property: "opacity"; to: 0.15; duration: 120 }
                NumberAnimation { target: readout; property: "opacity"; to: 1; duration: 340 }
            }
        }

        // The subsystem currently working. Materialises under the readout while a tool
        // runs, and names the faculty rather than the function the model called.
        Text {
            id: subsystemLabel
            anchors.horizontalCenter: core.horizontalCenter
            anchors.top: readout.bottom
            anchors.topMargin: 3
            // One line only: a full error belongs in the EXCHANGE panel, not under the core.
            text: vm ? (vm.subsystem ? vm.subsystem
                                     : vm.activity.split("\n")[0].toUpperCase()) : ""
            maximumLineCount: 1
            wrapMode: Text.NoWrap
            color: vm && !vm.subsystem && window.state_ === "error" ? Theme.fault : Theme.glowMid
            width: Math.min(implicitWidth, core.width * 1.1)
            elide: Text.ElideRight
            font.family: Theme.mono
            font.pixelSize: Theme.sizeMicro
            font.letterSpacing: 1.6
            opacity: text.length > 0 ? 0.9 : 0
            Behavior on opacity { NumberAnimation { duration: Theme.medium } }
        }

        Waveform {
            id: waveform
            anchors.horizontalCenter: core.horizontalCenter
            anchors.top: subsystemLabel.bottom
            anchors.topMargin: 6
            width: Math.min(core.width * 0.62, 260)
            colour: window.state_ === "error" ? Theme.fault : Theme.glowMid
            active: window.speaking || window.state_ === "listening"
            level: window.speaking ? window.speechLevel : 0.4
        }

        MicControl {
            id: micControl
            anchors.horizontalCenter: core.horizontalCenter
            anchors.top: waveform.bottom
            anchors.topMargin: 12
            busy: window.busy
            listening: window.state_ === "listening"
            speaking: window.speaking
            onActivated: { keyboard.forceActiveFocus(); if (vm) vm.startListening() }
            onCancelRequested: if (vm) vm.cancel()
        }

        // ------------------------------------------------------ transient readouts
        // Placed beside the core rather than in a column, and present only while there
        // is something to show. This is the whole "dynamic information" idea: an idle
        // screen has none of it.
        HudPanel {
            id: exchange
            anchors.right: parent.right
            anchors.rightMargin: Theme.gutter
            anchors.verticalCenter: core.verticalCenter
            width: Math.min(parent.width * 0.25, 300)
            height: Math.min(parent.height * 0.42, 300)
            title: "EXCHANGE"
            active: vm ? vm.hasHistory : false

            TranscriptView {
                width: parent.width
                height: exchange.height - 40
                source: vm ? vm.transcript : null
            }
        }

        // Typed requests: the same turn as speaking, without the microphone.
        CommandLine {
            id: commandLine
            anchors.right: exchange.right
            anchors.left: exchange.left
            anchors.top: exchange.bottom
            anchors.topMargin: 14
            busy: window.busy
            onSubmitted: function (text) { if (vm) vm.submitText(text) }
            onCancelRequested: if (vm) vm.cancel()
            onReleaseFocus: keyboard.forceActiveFocus()
        }

        HudPanel {
            id: activity
            anchors.left: parent.left
            anchors.leftMargin: Theme.gutter
            anchors.verticalCenter: core.verticalCenter
            width: Math.min(parent.width * 0.20, 210)
            title: "ACTIVITY"
            // Only while working. An activity log that persists is just a dashboard
            // panel with a slower refresh rate.
            active: window.busy && vm && vm.hasActivity

            FeedList {
                width: parent.width
                source: vm ? vm.feed : null
                limit: 4
            }
        }

        // -------------------------------------------------------- peripheral line
        // Machine vitals, low and small. Nobody asks JARVIS how much RAM is free, so
        // this earns one line at the edge and nothing more.
        TelemetryPanel {
            anchors.left: parent.left
            anchors.leftMargin: Theme.gutter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: Theme.gutter
            source: telemetry
        }

        Column {
            anchors.right: parent.right
            anchors.rightMargin: Theme.gutter
            anchors.bottom: wakeToggle.top
            anchors.bottomMargin: 7
            spacing: 5

            Text {
                anchors.right: parent.right
                text: vm ? vm.modeLabel : ""
                color: vm && vm.simulated ? Theme.fault : Theme.textDim
                font.family: Theme.font
                font.pixelSize: Theme.sizeMicro
                font.letterSpacing: Theme.trackHead
            }
            Text {
                anchors.right: parent.right
                text: vm ? vm.servicesLabel : ""
                color: Theme.textFaint
                font.family: Theme.font
                font.pixelSize: Theme.sizeMicro
                font.letterSpacing: Theme.trackHead
            }
        }

        Text {
            id: wakeToggle
            anchors.right: parent.right
            anchors.rightMargin: Theme.gutter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: Theme.gutter
            text: vm && vm.wakeEnabled ? "WAKE ARMED  ·  SAY \"HEY JARVIS\""
                : (vm && vm.wakeAvailable ? "WAKE OFF  ·  CTRL+W" : "WAKE UNAVAILABLE")
            color: vm && vm.wakeEnabled ? Theme.glowMid : Theme.textFaint
            font.family: Theme.font
            font.pixelSize: Theme.sizeMicro
            font.letterSpacing: Theme.trackHead
            opacity: 0.8

            MouseArea {
                anchors.fill: parent
                anchors.margins: -8
                cursorShape: Qt.PointingHandCursor
                onClicked: if (vm) vm.setWakeEnabled(!vm.wakeEnabled)
            }
        }

        // Resize grip (a drag, for the same reason as the title bar).
        Item {
            anchors { right: parent.right; bottom: parent.bottom }
            width: 16; height: 16
            HoverHandler { cursorShape: Qt.SizeFDiagCursor }
            DragHandler {
                target: null
                onActiveChanged: if (active) window.startSystemResize(Qt.RightEdge | Qt.BottomEdge)
            }
        }
    }

    // ------------------------------------------------------ permission dialog
    // Raised by the broker through GuiApprover. Modal by construction: while it is up
    // nothing else is clickable, because this is the one moment the interface genuinely
    // needs an answer before anything further happens.
    Rectangle {
        anchors.fill: parent
        color: "#000000"
        opacity: approval.open ? 0.76 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.medium } }
        MouseArea { anchors.fill: parent; enabled: approval.open }
    }

    Item {
        id: approval
        property bool open: false
        property string tool: ""
        property string risk: ""
        property string summary: ""

        anchors.centerIn: parent
        width: Math.min(parent.width - 90, 400)
        height: approvalColumn.implicitHeight + 48
        visible: opacity > 0.01
        opacity: open ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.medium } }

        Rectangle {
            anchors.fill: parent
            color: Theme.panel
            border.width: Theme.hairline
            border.color: Theme.panelEdge
        }

        Repeater {
            model: 4
            delegate: Item {
                required property int index
                readonly property bool atRight: index === 1 || index === 2
                readonly property bool atBottom: index >= 2
                width: 10; height: 10
                x: atRight ? approval.width - width : 0
                y: atBottom ? approval.height - height : 0
                Rectangle {
                    width: parent.width; height: Theme.hairline; color: Theme.glowMid
                    y: parent.atBottom ? parent.height - height : 0
                }
                Rectangle {
                    width: Theme.hairline; height: parent.height; color: Theme.glowMid
                    x: parent.atRight ? parent.width - width : 0
                }
            }
        }

        Column {
            id: approvalColumn
            anchors.centerIn: parent
            width: parent.width - 48
            spacing: 13

            Text {
                text: "AUTHORISATION REQUIRED"
                color: Theme.glowMid
                font.family: Theme.font
                font.pixelSize: Theme.sizeHeading
                font.letterSpacing: Theme.trackHead
            }
            Text {
                width: parent.width
                text: approval.summary
                color: Theme.textBright
                font.family: Theme.font
                font.pixelSize: Theme.sizeBody + 1
                font.weight: Font.Light
                wrapMode: Text.WordWrap
                lineHeight: 1.35
            }
            Text {
                text: approval.tool + "   ·   RISK " + approval.risk.toUpperCase()
                color: Theme.textFaint
                font.family: Theme.mono
                font.pixelSize: Theme.sizeMicro
            }
            Row {
                anchors.right: parent.right
                spacing: 9
                DialogButton {
                    label: "DECLINE"
                    onClicked: { approval.open = false; approver.respond(false) }
                }
                DialogButton {
                    label: "ALLOW"
                    primary: true
                    onClicked: { approval.open = false; approver.respond(true) }
                }
            }
        }
    }

    Connections {
        target: approver
        function onApprovalRequested(tool, risk, summary) {
            approval.tool = tool
            approval.risk = risk
            approval.summary = summary
            approval.open = true
        }
        function onApprovalClosed() { approval.open = false }
    }

    // ----------------------------------------------------------- 7C review
    // Prepared-work review. Slides up from the bottom; not modal. "Approve prepared
    // work" records acceptance of local files -- it does not submit or send anything.
    // No anchors: the panel positions itself (y slides between the bottom edge and
    // parent.height - height). `anchors.fill` overrode that, so an empty review sheet
    // covered the whole window from launch and hid the reactor.
    ReviewPanel { objectName: "reviewPanel" }

    // ------------------------------------------------------------- keyboard
    // Space and Esc belong to the window when the command line is not being typed in;
    // the chords are window-wide Shortcuts so they keep working from inside it too.
    Item {
        id: keyboard
        anchors.fill: parent
        focus: true
        Keys.onSpacePressed: if (vm) vm.startListening()
        Keys.onEscapePressed: if (vm) vm.cancel()
        Keys.onPressed: function (event) {
            if (event.key === Qt.Key_Slash) {
                commandLine.focusInput()
                event.accepted = true
                return
            }
            if (event.matches(StandardKey.Paste) && !window.busy) {
                commandLine.pasteIn()
                event.accepted = true
                return
            }
            // Typing anywhere starts a command: the first printable character (other
            // than Space, which speaks) goes into the command line, which keeps focus.
            const plain = !(event.modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier))
            if (plain && event.text.length === 1 && event.text !== " "
                    && event.text.charCodeAt(0) >= 32 && !window.busy) {
                commandLine.typeIn(event.text)
                event.accepted = true
            }
        }
    }
    Shortcut {
        sequence: "Ctrl+W"
        context: Qt.WindowShortcut
        onActivated: if (vm) vm.setWakeEnabled(!vm.wakeEnabled)
    }
    Shortcut {
        sequence: "Ctrl+Space"
        context: Qt.WindowShortcut
        onActivated: { keyboard.forceActiveFocus(); if (vm) vm.startListening() }
    }
    Shortcut {
        sequence: "Ctrl+K"
        context: Qt.WindowShortcut
        onActivated: commandLine.focusInput()
    }
}
