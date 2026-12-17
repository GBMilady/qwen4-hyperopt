"""Mission-Control TUI subsystem specification.

Models the zero-dependency curses SSH monitor streaming live Colab A100 GPU
telemetry, workload scoreboards, token output, and on-demand run history.
"""
import ael
import ael.impl
import ael.ref

# =============================================================================
# STATES
# =============================================================================

ael.State(ref.component("mission_control"), "monitor_state") {
    title = "Shared TUI telemetry state"
    statement = "Mutex-protected in-memory snapshot of GPU/RAM metrics, active and held scoreboards, 4000-line token ring, and view mode."
    form = "model"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    consistency = "Atomic snapshot under MonitorState.lock; retains last non-empty scoreboard across new batch starts."
    phases = ["connecting", "live", "reconnecting", "stopped"]
    transitions = [
        ael.Transition {
            from = "connecting"
            to = "live"
            via = [ref.component("mission_control").operation("start_reader")]
            condition = "Persistent colab ssh process starts and opens bidirectional pipes."
        }
        ael.Transition {
            from = "live"
            to = "reconnecting"
            via = [ref.component("mission_control").operation("start_reader")]
            condition = "SSH stdout reaches EOF or user triggers [r] reconnect."
        }
        ael.Transition {
            from = "reconnecting"
            to = "connecting"
            via = [ref.component("mission_control").operation("start_reader")]
            condition = "stop_evt is unset and reader loop initiates a fresh colab ssh session."
        }
        ael.Transition {
            from = "connecting"
            to = "stopped"
            via = [ref.component("mission_control").operation("ui_loop")]
            condition = "User presses [q] or KeyboardInterrupt sets stop_evt."
        }
        ael.Transition {
            from = "live"
            to = "stopped"
            via = [ref.component("mission_control").operation("ui_loop")]
            condition = "User presses [q] or KeyboardInterrupt sets stop_evt."
        }
        ael.Transition {
            from = "reconnecting"
            to = "stopped"
            via = [ref.component("mission_control").operation("ui_loop")]
            condition = "User presses [q] or KeyboardInterrupt sets stop_evt."
        }
    ]
}

ael.State(ref.component("mission_control"), "detail_cache") {
    title = "Completed run detail cache"
    statement = "In-memory map caching fetched workload metrics and saved token streams for completed runs keyed by run_id."
    form = "cache"
    persistence = "memory"
    access = "owner_only"
    concurrency = "mutex"
    derived_from = ref.component("mission_control").state("monitor_state")
    invalidation = "Entries are cached only after steady-state completion (info.steady is truthy); force=True bypasses cache and re-fetches over live SSH."
}

# =============================================================================
# OPERATIONS
# =============================================================================

ael.Operation(ref.component("mission_control"), "parse_wl_lines") {
    title = "Parse gauntlet workload telemetry lines"
    statement = "Extracts structured workload rows, STEADY/ALL summaries, QSA hit/DMA stats, and prefill progress from raw log lines."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    post = ["Returns parsed workload list and optional summary tuples without mutating global state or throwing on unrecognized lines."]
    satisfies = [ref.requirement("remote_a100_live_monitoring")]
}

ael.Operation(ref.component("mission_control"), "request_run_detail") {
    title = "Fetch run detail over live SSH"
    statement = "Serves completed runs from detail_cache or dispatches a non-blocking FETCH command over the open colab ssh stdin pipe."
    interface = ref.interface("colab_ssh_telemetry_wire")
    effects = ["io"]
    reads = [ref.component("mission_control").state("detail_cache"), ref.component("mission_control").state("monitor_state")]
    writes = [ref.component("mission_control").state("monitor_state")]
    post = ["Populates detail lines immediately on cache hit, or writes FETCH <run_id> and replays pending_fetch_id after reconnect if pipe is unavailable."]
    errors = {
        broken_pipe = "Swallows pipe write exception; pending_fetch_id remains queued for automatic replay upon SSH reconnect."
    }
    satisfies = [ref.requirement("remote_a100_live_monitoring")]
}

ael.Operation(ref.component("mission_control"), "start_reader") {
    title = "Stream remote telemetry in reader thread"
    statement = "Maintains the persistent colab ssh subprocess, parses framed __STAT__/__STAGE__/__TOK__/__DETAIL_* lines, and updates MonitorState."
    interface = ref.interface("colab_ssh_telemetry_wire")
    calls = [ref.component("mission_control").operation("request_run_detail")]
    effects = ["io", "blocking", "allocates"]
    writes = [ref.component("mission_control").state("monitor_state"), ref.component("mission_control").state("detail_cache")]
    post = ["Automatically reconnects after transient SSH drop until stop_evt is set and preserves scroll anchors during token arrival."]
    errors = {
        launch_error = "Records error in MonitorState.status_msg and retries after 2.0s backoff."
        ssh_eof = "Clears connected flag, closes subprocess cleanly, and loops to reconnect unless stop_evt is set."
    }
    satisfies = [ref.requirement("remote_a100_live_monitoring")]
}

ael.Operation(ref.component("mission_control"), "ui_loop") {
    title = "Render curses Mission-Control views"
    statement = "Renders Live, History, and Detail views from mutex-snapshotted MonitorState and dispatches keyboard navigation and FETCH actions."
    calls = [
        ref.component("mission_control").operation("parse_wl_lines")
        ref.component("mission_control").operation("request_run_detail")
    ]
    effects = ["io", "blocking"]
    reads = [ref.component("mission_control").state("monitor_state")]
    writes = [ref.component("mission_control").state("monitor_state")]
    post = ["Sets stop_evt cleanly on [q] or Ctrl-C and never crashes on small terminal resize via safe_add clipping."]
    satisfies = [ref.requirement("remote_a100_live_monitoring")]
}

# =============================================================================
# IMPLEMENTATION BINDINGS
# =============================================================================

impl.Bind(ref.component("mission_control")) {
    owns = [
        impl.glob("scripts/qwen4_monitor_tui.py", purpose = "Zero-dependency curses Mission-Control V4 SSH monitor for Colab A100 runs.")
    ]
}

impl.Bind(ref.component("mission_control").state("monitor_state")) {
    code = [
        impl.symbol("MonitorState", file = "scripts/qwen4_monitor_tui.py", purpose = "Thread-safe container for telemetry, scoreboards, token ring buffer, and view state.")
    ]
}

impl.Bind(ref.component("mission_control").operation("parse_wl_lines")) {
    code = [
        impl.symbol("parse_wl_lines", file = "scripts/qwen4_monitor_tui.py", purpose = "Regex parser extracting [WORKLOAD], STEADY, ALL, [qsa-cold], and prefill progress metrics.")
        impl.symbol("parse_run_label", file = "scripts/qwen4_monitor_tui.py", purpose = "Derives patch number, depth, YaRN scale, and Shared/Lossless mode from log basenames.")
    ]
}

impl.Bind(ref.component("mission_control").operation("request_run_detail")) {
    code = [
        impl.symbol("request_run_detail", file = "scripts/qwen4_monitor_tui.py", purpose = "Cache-checked bidirectional SSH FETCH dispatcher.")
    ]
}

impl.Bind(ref.component("mission_control").operation("start_reader")) {
    code = [
        impl.symbol("start_reader", file = "scripts/qwen4_monitor_tui.py", purpose = "Background daemon thread managing persistent colab ssh lifecycle and framed protocol parsing.")
    ]
}

impl.Bind(ref.component("mission_control").operation("ui_loop")) {
    code = [
        impl.symbol("ui_loop", file = "scripts/qwen4_monitor_tui.py", purpose = "Main curses event and rendering loop for Live, History, and Detail views.")
        impl.symbol("main", file = "scripts/qwen4_monitor_tui.py", purpose = "CLI entrypoint spawning reader thread and wrapping ui_loop in curses.")
    ]
    unverified = [
        impl.Gap {
            reason = "No automated unit tests cover regex parsing of log format changes or bidirectional SSH FETCH framing in qwen4_monitor_tui.py."
        }
    ]
}
