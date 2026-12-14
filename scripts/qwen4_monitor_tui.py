#!/usr/bin/env python3
"""
Cozy live Mission-Control TUI for Qwen4-35B-A3B long-context hyperoptimization runs
on a warm Google Colab A100 node (single persistent `colab ssh` stream, zero pip deps).

Features:
  - Bold Context Window & Torture-Test Pipeline stage tracker (2M -> 4M -> 6M)
  - Real-time ongoing t/s telemetry + live Unicode sparkline
  - Success & hit-rate badges (Needle Recall %, DFlash2 Accept %, QSA GPU Slab Hits, Cold DMA ms/10L)
  - Live A100 HBM2e + Host DDR4 + State-Load RSS progress bars
  - Clean aligned Workload Scoreboard (W1..W5, STEADY, ALL) + cross-depth history
  - Real-time streaming generated tokens pane

Usage:
    python3 "/Volumes/External NVMe/Models/scripts/qwen4_monitor_tui.py"
"""
import argparse
import collections
import curses
import os
import re
import shutil
import subprocess
import threading
import time

REMOTE_LOOP = r'''
STREAM="/content/a100_results/live_stream.txt"
touch "$STREAM"
# Tail live streaming output in background with prefix (chunked by line/flush)
python3 -u -c '
import os, sys, time
path = "/content/a100_results/live_stream.txt"
with open(path, "rb") as f:
    # Seek near end (last 8 KB) so recent output shows immediately
    f.seek(0, os.SEEK_END)
    sz = f.tell()
    f.seek(max(0, sz - 8192))
    buf = b""
    while True:
        chunk = f.read(4096)
        if chunk:
            # Emit raw token chunk length for live ongoing t/s estimation!
            sys.stdout.write(f"__TBYTES__{len(chunk)}\n")
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                sys.stdout.write("__TOK__" + line.decode("utf-8", "replace") + "\n")
            if buf:
                sys.stdout.write("__TOKP__" + buf.decode("utf-8", "replace") + "\n")
            sys.stdout.flush()
        else:
            time.sleep(0.08)
' &
TAIL_PID=$!
trap "kill $TAIL_PID 2>/dev/null || true" EXIT

while true; do
  GPU=$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -n 1)
  MEM=$(free -m 2>/dev/null | awk '/^Mem:/{print $2","$3","$7}')
  PROC=$(ps -eo pid,pcpu,rss,comm,args --no-headers 2>/dev/null | grep -E "bench_longctx|tile_state|llama-" | grep -v grep | head -n 1)
  LOGF=$(ls -t /content/a100_results/p0030_*.log 2>/dev/null | head -n 1)
  echo "__STAT__GPU=$GPU"
  echo "__STAT__MEM=$MEM"
  echo "__STAT__PROC=$PROC"
  echo "__STAT__LOGF=$LOGF"
  # Scan all p0030 stage logs for completed history + active stage
  for f in /content/a100_results/p0030_2m_lossless_n5.log \
           /content/a100_results/p0030_2m_shared_n5.log \
           /content/a100_results/p0030_4m_lossless_n5.log \
           /content/a100_results/p0030_4m_shared_n5.log \
           /content/a100_results/p0030_6m_lossless_n5.log \
           /content/a100_results/p0030_6m_shared_n5.log; do
    if [ -f "$f" ]; then
      bn=$(basename "$f" .log)
      st=$(grep -E "^STEADY" "$f" 2>/dev/null | tail -n 1)
      al=$(grep -E "^ALL " "$f" 2>/dev/null | tail -n 1)
      qc=$(grep -E "^\[qsa-cold\]" "$f" 2>/dev/null | tail -n 1)
      nw=$(grep -c "^\[WORKLOAD\]" "$f" 2>/dev/null || echo 0)
      echo "__STAGE__${bn}|${nw}|${st}|${al}|${qc}"
    fi
  done
  if [ -n "$LOGF" ]; then
    grep -E "^\[WORKLOAD\]|^ALL |^STEADY|^\[qsa-cold\]|Loaded state" "$LOGF" 2>/dev/null | tail -n 12 | awk '{print "__WL__" $0}'
  fi
  echo "__TICK__"
  sleep 0.5
done
'''

STAGES = [
    ("p0030_2m_lossless_n5", "2M Lossless", 2097152, 2, 26.73),
    ("p0030_2m_shared_n5",   "2M Shared",   2097152, 2, 26.73),
    ("p0030_4m_lossless_n5", "4M Lossless", 4194304, 4, 53.39),
    ("p0030_4m_shared_n5",   "4M Shared",   4194304, 4, 53.39),
    ("p0030_6m_lossless_n5", "6M Lossless", 6291456, 6, 80.10),
    ("p0030_6m_shared_n5",   "6M Shared",   6291456, 6, 80.10),
]

WL_RE = re.compile(
    r"\[WORKLOAD\]\s+(\S+)\s+depth=(\d+)\s+query_ms=([\d.]+)\s+tok=(\d+)\s+steps=(\d+)\s+"
    r"dec_s=([\d.]+)\s+tps=([\d.]+)\s+mean_ms=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)\s+"
    r"accept=([\d.]+)%\s+\((\d+)/(\d+)\)\s+hit=(\S+)"
)
ALL_RE = re.compile(
    r"ALL\s+\(W1-W5\):.*depth=(\d+)\.\.(\d+)\s+tok=(\d+)\s+steps=(\d+)\s+dec_s=([\d.]+)\s+"
    r"tps=([\d.]+)\s+mean_ms=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)\s+accept=([\d.]+)%.*W1_NEEDLE=(EXACT HIT|MISS)"
)
STEADY_RE = re.compile(
    r"STEADY\(W2-W5\):\s+tok=(\d+)\s+steps=(\d+)\s+dec_s=([\d.]+)\s+"
    r"tps=([\d.]+)\s+mean_ms=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)\s+accept=([\d.]+)%"
)
QSA_RE = re.compile(
    r"gpu_hits=\d+\s+\(([\d.]+)%\).*avg=([\d.]+)\s+us/L\s+\(([\d.]+)\s+ms/10L\)"
)
LOAD_RE = re.compile(r"Loaded state .*depth=(\d+) tokens .* in ([\d.]+) s")
STREAM_WL_RE = re.compile(r">>> \[(\S+) \| depth=(\d+) \| prefill=([\d.]+) ms\] <<<")
STREAM_DONE_RE = re.compile(r"--- \[(\S+) DONE: ([\d.]+) t/s \| p50=([\d.]+) ms/step \| accept=([\d.]+)% \| hit=(\S+)\] ---")

SPARK = "▁▂▃▄▅▆▇█"


class MonitorState:
    def __init__(self):
        self.lock = threading.Lock()
        self.connected = False
        self.status_msg = "connecting to qwen4-a100..."
        self.gpu_name = "NVIDIA A100-SXM4-40GB"
        self.gpu_util = 0.0
        self.vram_used = 0.0
        self.vram_tot = 40960.0
        self.gpu_temp = 0.0
        self.gpu_pwr = 0.0
        self.gpu_pwr_lim = 400.0
        self.gpu_clk = 0
        self.ram_tot = 85000.0
        self.ram_used = 0.0
        self.ram_avail = 85000.0
        self.proc_phase = "STANDBY"
        self.proc_desc = "idle (warm node ready)"
        self.proc_rss_gb = 0.0
        self.proc_cpu = 0.0
        self.active_log = ""
        self.active_ctx_tok = 0
        self.active_yarn = 0
        self.active_mode = "LOSSLESS"
        self.active_wl_name = ""
        self.active_state_gb = 0.0
        self.load_done_str = ""
        self.workloads_raw = []
        self.pending_wl = []
        self.stages_info = {}
        self.pending_stages = {}
        self.tokens = collections.deque(maxlen=400)
        self.partial_line = ""
        self.paused = False
        self.byte_window = collections.deque(maxlen=120)  # (timestamp, bytes)
        self.tps_history = collections.deque(maxlen=36)
        self.live_est_tps = 0.0
        self.last_done_tps = 0.0
        self.last_done_p50 = 0.0
        self.last_done_acc = 0.0
        self.last_tick = 0.0


def parse_ctx_meta(log_name: str, proc_args: str):
    ctx_tok, yarn, mode, st_gb = 0, 0, "LOSSLESS", 0.0
    if "shared" in log_name:
        mode = "SHARED-IDX"
    for key, _lbl, ctok, y, gb in STAGES:
        if key in log_name:
            ctx_tok, yarn, st_gb = ctok, y, gb
            break
    m_c = re.search(r"-c\s+(\d+)", proc_args)
    if m_c:
        ctx_tok = int(m_c.group(1))
    m_y = re.search(r"--rope-scale\s+(\d+)", proc_args)
    if m_y:
        yarn = int(m_y.group(1))
    if st_gb == 0.0 and ctx_tok > 0:
        st_gb = (ctx_tok / 2097152.0) * 26.73
    return ctx_tok, yarn, mode, st_gb


def start_reader(colab_bin: str, session: str, state: MonitorState, stop_evt: threading.Event, reconnect_evt: threading.Event):
    while not stop_evt.is_set():
        reconnect_evt.clear()
        with state.lock:
            state.connected = False
            state.status_msg = f"connecting ({session})..."
        try:
            proc = subprocess.Popen(
                [colab_bin, "ssh", "-s", session, "--", "bash", "-c", REMOTE_LOOP],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as e:
            with state.lock:
                state.status_msg = f"launch error: {e}"
            time.sleep(2.0)
            continue

        with state.lock:
            state.connected = True
            state.status_msg = f"live ({session})"

        try:
            for raw in proc.stdout:
                if stop_evt.is_set() or reconnect_evt.is_set():
                    break
                line = raw.rstrip("\r\n")
                now = time.time()
                if line.startswith("__TBYTES__"):
                    try:
                        nb = int(line[10:])
                    except ValueError:
                        nb = 0
                    with state.lock:
                        state.byte_window.append((now, nb))
                elif line.startswith("__TOK__"):
                    txt = line[7:]
                    with state.lock:
                        if not state.paused:
                            state.tokens.append(txt)
                            state.partial_line = ""
                        m_w = STREAM_WL_RE.search(txt)
                        if m_w:
                            state.active_wl_name = m_w.group(1)
                            state.active_ctx_tok = int(m_w.group(2))
                            state.proc_phase = f"DECODING {m_w.group(1)}"
                        m_d = STREAM_DONE_RE.search(txt)
                        if m_d:
                            state.last_done_tps = float(m_d.group(2))
                            state.last_done_p50 = float(m_d.group(3))
                            state.last_done_acc = float(m_d.group(4))
                            state.tps_history.append(state.last_done_tps)
                elif line.startswith("__TOKP__"):
                    txt = line[8:]
                    with state.lock:
                        if not state.paused:
                            state.partial_line = txt
                elif line.startswith("__STAT__GPU="):
                    parts = [p.strip() for p in line[12:].split(",")]
                    if len(parts) >= 8:
                        with state.lock:
                            state.gpu_name = parts[0]
                            try:
                                state.gpu_util = float(parts[1])
                                state.vram_used = float(parts[2])
                                state.vram_tot = max(1.0, float(parts[3]))
                                state.gpu_temp = float(parts[4])
                                state.gpu_pwr = float(parts[5])
                                state.gpu_pwr_lim = max(1.0, float(parts[6]))
                                state.gpu_clk = int(float(parts[7]))
                            except ValueError:
                                pass
                elif line.startswith("__STAT__MEM="):
                    parts = [p.strip() for p in line[12:].split(",")]
                    if len(parts) >= 3:
                        with state.lock:
                            try:
                                state.ram_tot = max(1.0, float(parts[0]))
                                state.ram_used = float(parts[1])
                                state.ram_avail = float(parts[2])
                            except ValueError:
                                pass
                elif line.startswith("__STAT__PROC="):
                    pstr = line[13:].strip()
                    with state.lock:
                        if not pstr:
                            state.proc_desc = "idle (warm node ready)"
                            state.proc_phase = "IDLE · WARM"
                            state.proc_rss_gb = 0.0
                            state.proc_cpu = 0.0
                        else:
                            cols = pstr.split(None, 4)
                            if len(cols) >= 4:
                                try:
                                    state.proc_cpu = float(cols[1])
                                    state.proc_rss_gb = float(cols[2]) / (1024.0 * 1024.0)
                                except ValueError:
                                    pass
                                cmd = cols[3]
                                args_s = cols[4] if len(cols) > 4 else ""
                                if "tile_state" in args_s:
                                    m = re.search(r"--target\s+(\d+)", args_s)
                                    tgt = int(m.group(1)) if m else 0
                                    state.proc_phase = "TILING .STATE"
                                    state.proc_desc = f"tile_state.py ({tgt/1e6:.2f}M tok)"
                                    if tgt:
                                        state.active_ctx_tok = tgt
                                elif "bench_longctx" in cmd or "bench_longctx" in args_s:
                                    c, y, md, gb = parse_ctx_meta(state.active_log, args_s)
                                    if c:
                                        state.active_ctx_tok = c
                                    if y:
                                        state.active_yarn = y
                                    state.active_mode = md
                                    state.active_state_gb = gb
                                    state.proc_desc = f"bench_longctx_dflash2 ({md})"
                                    if state.gpu_util >= 15.0:
                                        state.proc_phase = f"DECODING LIVE"
                                    elif state.proc_rss_gb > 1.0:
                                        state.proc_phase = "LOADING STATE / MODEL"
                                    else:
                                        state.proc_phase = "INITIALIZING"
                                else:
                                    state.proc_desc = cmd
                elif line.startswith("__STAT__LOGF="):
                    lf = line[13:].strip()
                    with state.lock:
                        bn = os.path.basename(lf) if lf else ""
                        state.active_log = bn
                        c, y, md, gb = parse_ctx_meta(bn, "")
                        if c and state.active_ctx_tok == 0:
                            state.active_ctx_tok = c
                        if y:
                            state.active_yarn = y
                        if bn:
                            state.active_mode = md
                            state.active_state_gb = gb
                        state.pending_wl = []
                        state.pending_stages = {}
                elif line.startswith("__STAGE__"):
                    parts = line[9:].split("|", 4)
                    if len(parts) == 5:
                        bn, nw, st, al, qc = parts
                        with state.lock:
                            state.pending_stages[bn] = {
                                "nw": int(nw) if nw.isdigit() else 0,
                                "steady": st,
                                "all": al,
                                "qsa": qc,
                            }
                elif line.startswith("__WL__"):
                    with state.lock:
                        state.pending_wl.append(line[6:])
                elif line == "__TICK__":
                    with state.lock:
                        state.workloads_raw = list(state.pending_wl)
                        state.stages_info = dict(state.pending_stages)
                        # Compute rolling ~2.5s ongoing tok/s estimate (~4.1 bytes/token for English/code)
                        cutoff = now - 2.5
                        while state.byte_window and state.byte_window[0][0] < cutoff:
                            state.byte_window.popleft()
                        if len(state.byte_window) >= 2:
                            dt = max(0.35, now - state.byte_window[0][0])
                            tot_b = sum(b for _, b in state.byte_window)
                            est = (tot_b / 4.1) / dt
                            state.live_est_tps = est
                            if est > 3.0:
                                state.tps_history.append(est)
                        else:
                            state.live_est_tps = 0.0
                        # Extract loaded state info + latest workload metrics
                        state.load_done_str = ""
                        for wl in state.workloads_raw:
                            ml = LOAD_RE.search(wl)
                            if ml:
                                state.active_ctx_tok = int(ml.group(1))
                                state.load_done_str = f"loaded in {ml.group(2)}s"
                        state.last_tick = now
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if not stop_evt.is_set():
            with state.lock:
                state.connected = False
                state.status_msg = "reconnecting in 2s..."
            time.sleep(2.0)


def make_bar(frac: float, width: int) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


def make_sparkline(vals, width: int) -> str:
    if not vals:
        return "·" * width
    v = list(vals)[-width:]
    hi = max(max(v), 10.0)
    out = []
    for x in v:
        idx = int(round((max(0.0, x) / hi) * (len(SPARK) - 1)))
        idx = max(0, min(len(SPARK) - 1, idx))
        out.append(SPARK[idx])
    return "".join(out).rjust(width, "·")


def safe_add(win, y: int, x: int, s: str, attr=0):
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    avail = w - x - 1
    if avail <= 0:
        return
    try:
        win.addstr(y, x, s[:avail], attr)
    except curses.error:
        pass


def draw_box(win, y: int, x: int, h: int, w: int, title: str, border_attr, title_attr):
    if h < 3 or w < 6:
        return
    safe_add(win, y, x, "╭" + "─" * (w - 2) + "╮", border_attr)
    for r in range(y + 1, y + h - 1):
        safe_add(win, r, x, "│", border_attr)
        safe_add(win, r, x + w - 1, "│", border_attr)
    safe_add(win, y + h - 1, x, "╰" + "─" * (w - 2) + "╯", border_attr)
    if title:
        t = f" {title} "
        safe_add(win, y, x + 2, t[: max(0, w - 4)], title_attr)


def ui_loop(stdscr, state: MonitorState, stop_evt: threading.Event, reconnect_evt: threading.Event):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(120)

    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_MAGENTA, -1)
    curses.init_pair(2, curses.COLOR_CYAN, -1)
    curses.init_pair(3, curses.COLOR_GREEN, -1)
    curses.init_pair(4, curses.COLOR_YELLOW, -1)
    curses.init_pair(5, curses.COLOR_RED, -1)
    curses.init_pair(6, curses.COLOR_WHITE, -1)
    # High-contrast bold pill badges (black text on vibrant background)
    curses.init_pair(7, curses.COLOR_BLACK, curses.COLOR_CYAN)
    curses.init_pair(8, curses.COLOR_BLACK, curses.COLOR_GREEN)
    curses.init_pair(9, curses.COLOR_BLACK, curses.COLOR_MAGENTA)
    curses.init_pair(10, curses.COLOR_BLACK, curses.COLOR_YELLOW)

    c_mag = curses.color_pair(1) | curses.A_BOLD
    c_cyn = curses.color_pair(2) | curses.A_BOLD
    c_grn = curses.color_pair(3) | curses.A_BOLD
    c_yel = curses.color_pair(4) | curses.A_BOLD
    c_red = curses.color_pair(5) | curses.A_BOLD
    c_dim = curses.A_DIM
    c_txt = curses.color_pair(6)
    p_cyn = curses.color_pair(7) | curses.A_BOLD
    p_grn = curses.color_pair(8) | curses.A_BOLD
    p_mag = curses.color_pair(9) | curses.A_BOLD
    p_yel = curses.color_pair(10) | curses.A_BOLD

    spin = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    frame = 0

    while not stop_evt.is_set():
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            stop_evt.set()
            break
        elif ch in (ord("p"), ord("P")):
            with state.lock:
                state.paused = not state.paused
        elif ch in (ord("c"), ord("C")):
            with state.lock:
                state.tokens.clear()
                state.partial_line = ""
        elif ch in (ord("r"), ord("R")):
            reconnect_evt.set()

        frame = (frame + 1) % len(spin)
        stdscr.erase()
        H, W = stdscr.getmaxyx()

        with state.lock:
            connected = state.connected
            status_msg = state.status_msg
            gpu_name = state.gpu_name
            gpu_util = state.gpu_util
            vram_used = state.vram_used / 1024.0
            vram_tot = state.vram_tot / 1024.0
            gpu_temp = state.gpu_temp
            gpu_pwr = state.gpu_pwr
            gpu_pwr_lim = state.gpu_pwr_lim
            gpu_clk = state.gpu_clk
            ram_tot = state.ram_tot / 1024.0
            ram_used = (state.ram_tot - state.ram_avail) / 1024.0
            proc_phase = state.proc_phase
            proc_desc = state.proc_desc
            proc_rss = state.proc_rss_gb
            proc_cpu = state.proc_cpu
            active_log = state.active_log
            active_ctx_tok = state.active_ctx_tok
            active_yarn = state.active_yarn
            active_mode = state.active_mode
            active_wl_name = state.active_wl_name
            active_state_gb = state.active_state_gb
            load_done_str = state.load_done_str
            workloads_raw = list(state.workloads_raw)
            stages_info = dict(state.stages_info)
            tokens = list(state.tokens)
            partial_line = state.partial_line
            paused = state.paused
            live_est_tps = state.live_est_tps
            last_done_tps = state.last_done_tps
            last_done_p50 = state.last_done_p50
            last_done_acc = state.last_done_acc
            tps_hist = list(state.tps_history)

        # Parse active run workloads + stats
        parsed_wls = []
        all_row = None
        steady_row = None
        qsa_hits, qsa_dma = None, None
        for wl in workloads_raw:
            m = WL_RE.search(wl)
            if m:
                parsed_wls.append({
                    "name": m.group(1), "depth": int(m.group(2)), "qms": float(m.group(3)),
                    "tok": int(m.group(4)), "steps": int(m.group(5)), "dec_s": float(m.group(6)),
                    "tps": float(m.group(7)), "mean": float(m.group(8)), "p50": float(m.group(9)),
                    "p95": float(m.group(10)), "acc": float(m.group(11)), "hit": m.group(14) == "YES",
                })
                continue
            ma = ALL_RE.search(wl)
            if ma:
                all_row = {
                    "tok": int(ma.group(3)), "steps": int(ma.group(4)),
                    "tps": float(ma.group(6)), "mean": float(ma.group(7)),
                    "p50": float(ma.group(8)), "p95": float(ma.group(9)),
                    "acc": float(ma.group(10)), "needle": ma.group(11),
                }
                continue
            ms = STEADY_RE.search(wl)
            if ms:
                steady_row = {
                    "tok": int(ms.group(1)), "steps": int(ms.group(2)),
                    "tps": float(ms.group(4)), "mean": float(ms.group(5)),
                    "p50": float(ms.group(6)), "p95": float(ms.group(7)),
                    "acc": float(ms.group(8)),
                }
                continue
            mq = QSA_RE.search(wl)
            if mq:
                qsa_hits = float(mq.group(1))
                qsa_dma = float(mq.group(3))

        # Compute aggregate live success / recall / accept metrics from current run
        n_wl_done = len(parsed_wls)
        hit_cnt = sum(1 for r in parsed_wls if r["hit"])
        hit_denom = sum(1 for r in parsed_wls if r["name"] != "W5_SUSTAINED_REPORT") or n_wl_done
        avg_acc = (sum(r["acc"] for r in parsed_wls) / n_wl_done) if n_wl_done else last_done_acc
        cur_p50 = (steady_row["p50"] if steady_row else (parsed_wls[-1]["p50"] if parsed_wls else last_done_p50))
        cur_tps = (live_est_tps if live_est_tps >= 3.0 else (steady_row["tps"] if steady_row else (parsed_wls[-1]["tps"] if parsed_wls else last_done_tps)))
        tps_src = "LIVE ROLLING" if live_est_tps >= 3.0 else ("STEADY W2-W5" if steady_row else ("LAST WORKLOAD" if parsed_wls else "WARMING UP"))

        # =====================================================================
        # ROW 0: TOP TITLE + LIVE CONNECTION PILL
        # =====================================================================
        safe_add(stdscr, 0, 1, "✦ QWEN4-35B-A3B HYPEROPT · MISSION CONTROL ✦", c_mag)
        pill = f" ● LIVE {spin[frame]} " if connected else f" ◌ {status_msg} "
        safe_add(stdscr, 0, max(46, W - len(pill) - 11), pill, p_grn if connected else p_yel)
        safe_add(stdscr, 0, max(58, W - 10), time.strftime("%H:%M:%S"), c_dim)

        # =====================================================================
        # ROWS 1..4: BOLD CONTEXT WINDOW & TORTURE-TEST STAGE BANNER
        # =====================================================================
        draw_box(stdscr, 1, 1, 4, W - 2, "ACTIVE CONTEXT WINDOW & TORTURE-TEST PIPELINE", c_mag, c_mag)

        ctx_m = active_ctx_tok / 1e6 if active_ctx_tok > 0 else 0.0
        ctx_badge = f"  CTX: {active_ctx_tok:,} TOK ({ctx_m:.2f}M · {active_yarn}x YaRN)  " if active_ctx_tok > 0 else "  CTX: DETECTING...  "
        mode_badge = f" {active_mode} "
        phase_badge = f" {proc_phase} "

        x_cur = 3
        safe_add(stdscr, 2, x_cur, ctx_badge, p_cyn)
        x_cur += len(ctx_badge) + 1
        safe_add(stdscr, 2, x_cur, mode_badge, p_mag if active_mode == "LOSSLESS" else p_yel)
        x_cur += len(mode_badge) + 1
        phase_attr = p_grn if "DECOD" in proc_phase else (p_yel if "LOAD" in proc_phase or "TIL" in proc_phase else c_dim)
        safe_add(stdscr, 2, x_cur, phase_badge, phase_attr)
        if active_wl_name:
            safe_add(stdscr, 2, x_cur + len(phase_badge) + 2, f"Stage: {active_wl_name} ({min(5, n_wl_done + 1)}/5)", c_cyn)
        elif load_done_str:
            safe_add(stdscr, 2, x_cur + len(phase_badge) + 2, f"State {load_done_str}", c_grn)

        # Row 3: Full 6-stage torture pipeline tracker (2M -> 4M -> 6M)
        px = 3
        for idx, (skey, slbl, _ct, _y, _gb) in enumerate(STAGES):
            info = stages_info.get(skey)
            is_active = (skey in active_log)
            if info and info.get("steady"):
                ms = STEADY_RE.search(info["steady"])
                tps_s = f" {float(ms.group(4)):.0f}t/s" if ms else " OK"
                seg = f"✓ {slbl}{tps_s}"
                attr = c_grn
            elif is_active:
                nw = info["nw"] if info else n_wl_done
                seg = f"▶ {slbl} [{nw}/5]"
                attr = c_yel
            elif info and info.get("nw", 0) > 0:
                seg = f"◐ {slbl} [{info['nw']}/5]"
                attr = c_cyn
            else:
                seg = f"○ {slbl}"
                attr = c_dim
            if px + len(seg) + 4 < W - 2:
                safe_add(stdscr, 3, px, seg, attr)
                px += len(seg)
                if idx + 1 < len(STAGES):
                    safe_add(stdscr, 3, px, " → ", c_dim)
                    px += 3

        # =====================================================================
        # ROWS 5..10: 3-COLUMN HERO TELEMETRY CARDS (TPS | SUCCESS | HARDWARE)
        # =====================================================================
        y_cards = 5
        card_h = 6
        col_w = max(24, (W - 4) // 3)
        c1_x = 1
        c2_x = c1_x + col_w + 1
        c3_x = c2_x + col_w + 1
        c3_w = max(24, W - c3_x - 1)

        # Card 1: ONGOING TPS & LATENCY
        draw_box(stdscr, y_cards, c1_x, card_h, col_w, "ONGOING t/s TELEMETRY", c_grn, c_grn)
        tps_big = f" {cur_tps:6.2f} tok/s " if cur_tps > 0 else "  --.-- tok/s "
        safe_add(stdscr, y_cards + 1, c1_x + 2, tps_big, p_grn if cur_tps >= 60 else (p_cyn if cur_tps > 0 else c_dim))
        safe_add(stdscr, y_cards + 1, c1_x + 2 + len(tps_big) + 1, tps_src, c_dim)
        sp_w = max(8, col_w - 12)
        safe_add(stdscr, y_cards + 2, c1_x + 2, f"Trend  {make_sparkline(tps_hist, sp_w)}", c_grn)
        safe_add(stdscr, y_cards + 3, c1_x + 2, f"p50/st {cur_p50:5.2f} ms/step", c_cyn if cur_p50 > 0 else c_dim)
        pk_tps = max([r["tps"] for r in parsed_wls] + [cur_tps, 0.0])
        safe_add(stdscr, y_cards + 4, c1_x + 2, f"Peak   {pk_tps:6.2f} t/s (this run)", c_txt)

        # Card 2: SUCCESS & HIT RATES
        draw_box(stdscr, y_cards, c2_x, card_h, col_w, "SUCCESS & HIT RATES", c_cyn, c_cyn)
        bw2 = max(6, min(14, col_w - 24))
        if hit_denom > 0:
            rec_pct = 100.0 * hit_cnt / hit_denom
            rec_str = f"Needle {hit_cnt}/{hit_denom} ({rec_pct:3.0f}%) ★ EXACT" if hit_cnt == hit_denom else f"Needle {hit_cnt}/{hit_denom} ({rec_pct:3.0f}%)"
            safe_add(stdscr, y_cards + 1, c2_x + 2, rec_str, c_grn if hit_cnt == hit_denom else c_yel)
        else:
            safe_add(stdscr, y_cards + 1, c2_x + 2, "Needle awaiting W1...", c_dim)
        safe_add(stdscr, y_cards + 2, c2_x + 2, f"Accept [{make_bar(avg_acc/100.0, bw2)}] {avg_acc:4.1f}%", c_cyn)
        if qsa_hits is not None:
            safe_add(stdscr, y_cards + 3, c2_x + 2, f"Slab   [{make_bar(qsa_hits/100.0, bw2)}] {qsa_hits:4.1f}%", c_grn)
            safe_add(stdscr, y_cards + 4, c2_x + 2, f"DMA    {qsa_dma:5.2f} ms/10L · 0 B SSD", c_yel)
        else:
            safe_add(stdscr, y_cards + 3, c2_x + 2, f"Slab   512K HBM2e + Host DDR4", c_txt)
            safe_add(stdscr, y_cards + 4, c2_x + 2, f"Wear   0 B SSD (100% RAM cold)", c_grn)

        # Card 3: A100 + HOST DDR4 + STATE LOAD
        draw_box(stdscr, y_cards, c3_x, card_h, c3_w, "A100 & HOST DDR4", c_cyn, c_mag)
        bw3 = max(6, min(14, c3_w - 26))
        u_attr = c_grn if gpu_util >= 70 else (c_yel if gpu_util >= 15 else c_dim)
        safe_add(stdscr, y_cards + 1, c3_x + 2, f"GPU    [{make_bar(gpu_util/100.0, bw3)}] {gpu_util:4.0f}% {gpu_temp:2.0f}°C", u_attr)
        v_frac = vram_used / max(0.1, vram_tot)
        safe_add(stdscr, y_cards + 2, c3_x + 2, f"HBM2e  [{make_bar(v_frac, bw3)}] {vram_used:4.1f}/{vram_tot:2.0f}G", c_cyn if v_frac < 0.93 else c_red)
        r_frac = ram_used / max(0.1, ram_tot)
        safe_add(stdscr, y_cards + 3, c3_x + 2, f"DDR4   [{make_bar(r_frac, bw3)}] {ram_used:4.1f}/{ram_tot:2.0f}G", c_grn if r_frac < 0.85 else c_yel)
        if active_state_gb > 0 and "LOAD" in proc_phase:
            ld_est = min(1.0, max(0.0, (proc_rss - 3.0) / max(1.0, active_state_gb * 0.82)))
            safe_add(stdscr, y_cards + 4, c3_x + 2, f"Load   [{make_bar(ld_est, bw3)}] {proc_rss:4.1f}G RSS", c_mag)
        else:
            safe_add(stdscr, y_cards + 4, c3_x + 2, f"Power  {gpu_pwr:3.0f}/{gpu_pwr_lim:3.0f}W · RSS {proc_rss:4.1f}G", c_txt)

        # =====================================================================
        # MIDDLE PANE: CLEAN ALIGNED WORKLOAD SCOREBOARD
        # =====================================================================
        wl_y = y_cards + card_h
        wl_h = min(11, max(5, len(parsed_wls) + (2 if steady_row else 0) + 3))
        if wl_y + wl_h < H - 4:
            draw_box(stdscr, wl_y, 1, wl_h, W - 2, f"WORKLOAD SCOREBOARD · {active_log or 'standby'}", c_cyn, c_mag)
            hdr = f"{'WORKLOAD':<20} {'DEPTH':>10} {'TOK':>5} {'t/s':>8} {'p50 ms':>8} {'p95 ms':>8} {'ACCEPT':>8}  {'RECALL':<10}"
            safe_add(stdscr, wl_y + 1, 3, hdr, c_dim | curses.A_BOLD)
            row_y = wl_y + 2
            if not parsed_wls:
                safe_add(stdscr, row_y, 3, f"{spin[frame]} Loading state into Host DDR4 / prefilling W1... (RSS: {proc_rss:.2f} GiB · GPU: {gpu_util:.0f}%)", c_yel)
            else:
                for r in parsed_wls[-(wl_h - 4):]:
                    if row_y >= wl_y + wl_h - 1:
                        break
                    rec_txt = "★ EXACT HIT" if r["hit"] else ("—" if r["name"] == "W5_SUSTAINED_REPORT" else "MISS")
                    t_attr = c_grn if r["tps"] >= 80 else (c_cyn if r["tps"] >= 50 else c_yel)
                    line_left = f"{r['name']:<20} {r['depth']:>10,} {r['tok']:>5d} "
                    safe_add(stdscr, row_y, 3, line_left, c_txt)
                    safe_add(stdscr, row_y, 3 + len(line_left), f"{r['tps']:>7.2f} ", t_attr)
                    rest = f"{r['p50']:>8.2f} {r['p95']:>8.2f} {r['acc']:>7.1f}%  "
                    safe_add(stdscr, row_y, 3 + len(line_left) + 8, rest, c_txt)
                    safe_add(stdscr, row_y, 3 + len(line_left) + 8 + len(rest), rec_txt, c_grn if r["hit"] else c_dim)
                    row_y += 1
                if steady_row and row_y < wl_y + wl_h - 1:
                    s_line = f"{'STEADY (W2-W5)':<20} {'WARM SLAB':>10} {steady_row['tok']:>5d} {steady_row['tps']:>7.2f} {steady_row['p50']:>8.2f} {steady_row['p95']:>8.2f} {steady_row['acc']:>7.1f}%  {hit_cnt}/{hit_denom} HIT"
                    safe_add(stdscr, row_y, 3, s_line, c_grn)
                    row_y += 1
                if all_row and row_y < wl_y + wl_h - 1:
                    a_line = f"{'ALL    (W1-W5)':<20} {'TOTAL':>10} {all_row['tok']:>5d} {all_row['tps']:>7.2f} {all_row['p50']:>8.2f} {all_row['p95']:>8.2f} {all_row['acc']:>7.1f}%  W1 {all_row['needle']}"
                    safe_add(stdscr, row_y, 3, a_line, c_mag)

        # =====================================================================
        # BOTTOM PANE: LIVE STREAMING TOKENS
        # =====================================================================
        tok_y = wl_y + wl_h
        tok_h = H - tok_y - 1
        if tok_h >= 4:
            t_title = "LIVE STREAMING TOKENS (PAUSED)" if paused else f"LIVE STREAMING TOKENS · {cur_tps:5.1f} t/s"
            draw_box(stdscr, tok_y, 1, tok_h, W - 2, t_title, c_mag if not paused else c_yel, c_mag)
            inner_w = max(10, W - 6)
            inner_h = tok_h - 2
            all_lines = list(tokens[-(inner_h * 2):])
            if partial_line:
                all_lines.append(partial_line + "▌")
            wrapped = []
            for ln in all_lines:
                if not ln:
                    wrapped.append("")
                    continue
                while len(ln) > inner_w:
                    wrapped.append(ln[:inner_w])
                    ln = ln[inner_w:]
                wrapped.append(ln)
            for idx, ln in enumerate(wrapped[-inner_h:]):
                attr = c_txt
                if ln.startswith(">>> [") or ln.startswith("===="):
                    attr = c_mag
                elif ln.startswith("--- ["):
                    attr = c_grn
                elif "FALCON-9314-OMEGA" in ln or "MEMO-0001" in ln:
                    attr = c_yel
                safe_add(stdscr, tok_y + 1 + idx, 3, ln, attr)

        # Cozy Footer
        footer = " [q] quit   [p] pause scroll   [c] clear stream   [r] reconnect   ♡ qwen4-hyperopt Patch 0030 "
        safe_add(stdscr, H - 1, 1, footer, c_dim)
        stdscr.refresh()


def main():
    ap = argparse.ArgumentParser(description="Cozy Mission-Control TUI for Qwen4-35B-A3B Colab A100 runs")
    ap.add_argument("--session", "-s", default="qwen4-a100", help="Colab CLI session name")
    ap.add_argument("--colab", default=shutil.which("colab") or os.path.expanduser("~/.local/bin/colab"),
                    help="Path to colab CLI binary")
    args = ap.parse_args()

    state = MonitorState()
    stop_evt = threading.Event()
    reconnect_evt = threading.Event()

    t = threading.Thread(
        target=start_reader,
        args=(args.colab, args.session, state, stop_evt, reconnect_evt),
        daemon=True,
    )
    t.start()
    try:
        curses.wrapper(ui_loop, state, stop_evt, reconnect_evt)
    except KeyboardInterrupt:
        stop_evt.set()
    finally:
        stop_evt.set()
        t.join(timeout=2.0)


if __name__ == "__main__":
    main()
