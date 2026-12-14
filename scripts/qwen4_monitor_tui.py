#!/usr/bin/env python3
"""
Mission-Control V4 TUI for Qwen4-35B-A3B long-context hyperoptimization runs
on a warm Google Colab A100 node (single persistent `colab ssh` stream, zero pip deps).

V4 Features:
  - Calm 256-color Tokyo-Night / Slate palette (no garish neon)
  - Never wipes previous telemetry when a new batch starts
  - Fully scrollable Live Stream (Up/Down, j/k, PgUp/PgDn, g/G, auto-follow at bottom)
  - Selectable Previous Runs in History ([h]/Tab -> Up/Down -> Enter) showing full
    workload breakdown, qsa-cold metrics, AND scrollable saved inference output!
  - Truncation-safe stream tailer (never stalls on `> live_stream.txt`)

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
exec 3<&0
STREAM="/content/a100_results/live_stream.txt"
touch "$STREAM"

# Truncation-safe live stream tailer (detached from fd 0/3)
python3 -u -c '
import os, sys, time
path = "/content/a100_results/live_stream.txt"
f = open(path, "rb")
st = os.fstat(f.fileno())
f.seek(max(0, st.st_size - 16384))
ino = st.st_ino
buf = b""
while True:
    try:
        cur_st = os.stat(path)
        pos = f.tell()
        if cur_st.st_ino != ino or cur_st.st_size < pos:
            f.close()
            f = open(path, "rb")
            ino = cur_st.st_ino
            buf = b""
            sys.stdout.write("__TOK__─── next batch stream started ───\n")
            sys.stdout.flush()
    except FileNotFoundError:
        time.sleep(0.2)
        continue
    chunk = f.read(4096)
    if chunk:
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
' </dev/null 3<&- &
TAIL_PID=$!
trap "kill $TAIL_PID 2>/dev/null || true" EXIT

handle_fetch() {
  SAFE_BN=$(printf '%s' "$1" | tr -cd 'A-Za-z0-9_.-')
  [ -z "$SAFE_BN" ] && return
  python3 -u - "$SAFE_BN" </dev/null 3<&- <<'PYEOF'
import os, sys
bn = sys.argv[1]
logp = f"/content/a100_results/{bn}.log"
strp = f"/content/a100_results/{bn}.stream.txt"
sys.stdout.write(f"__DETAIL_BEGIN__{bn}\n")
if os.path.exists(logp):
    with open(logp, "r", errors="replace") as f:
        for l in f:
            if any(k in l for k in ("[WORKLOAD]", "ALL   (", "STEADY(", "[qsa-cold]", "Loaded state", "Prefilled real", "W1_OUTPUT_SNIPPET")):
                sys.stdout.write("__DWL__" + l.rstrip("\r\n") + "\n")
if os.path.exists(strp) and os.path.getsize(strp) > 0:
    with open(strp, "r", errors="replace") as f:
        data = f.read(200000)
    for l in data.splitlines():
        sys.stdout.write("__DOUT__" + l + "\n")
elif os.path.exists(logp):
    with open(logp, "r", errors="replace") as f:
        txt = f.read()
    idx = txt.find("W1_OUTPUT_SNIPPET")
    body = txt[idx:] if idx >= 0 else txt[-8000:]
    for l in body.splitlines():
        sys.stdout.write("__DOUT__" + l + "\n")
else:
    sys.stdout.write("__DOUT__(no saved stream or log found for this run)\n")
sys.stdout.write(f"__DETAIL_END__{bn}\n")
sys.stdout.flush()
PYEOF
}

while true; do
  # Drain any instant FETCH commands before emitting telemetry
  while IFS=' ' read -r -t 0.01 -u 3 CMD ARG; do
    [ "$CMD" = "FETCH" ] && handle_fetch "$ARG"
  done

  GPU=$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -n 1)
  MEM=$(free -m 2>/dev/null | awk '/^Mem:/{print $2","$3","$7}')
  PROC=$(ps -eo pid,pcpu,rss,comm,args --no-headers 2>/dev/null | grep -E "bench_longctx|tile_state|llama-" | grep -v grep | head -n 1)
  LOGF=$(ls -t /content/a100_results/p00*.log /content/a100_results/real_*.log 2>/dev/null | head -n 1)
  echo "__STAT__GPU=$GPU"
  echo "__STAT__MEM=$MEM"
  echo "__STAT__PROC=$PROC"
  echo "__STAT__LOGF=$LOGF"

  # Emit compact summary of ALL patch/real gauntlet logs (most recent 24)
  for f in $(ls -t /content/a100_results/p003[0-9]_*.log /content/a100_results/real_*.log 2>/dev/null | head -n 24); do
    if [ -f "$f" ]; then
      bn=$(basename "$f" .log)
      st=$(grep -E "^STEADY" "$f" 2>/dev/null | tail -n 1)
      al=$(grep -E "^ALL " "$f" 2>/dev/null | tail -n 1)
      qc=$(grep -E "^\[qsa-cold\]" "$f" 2>/dev/null | tail -n 1)
      nw=$(grep -c "^\[WORKLOAD\]" "$f" 2>/dev/null || echo 0)
      pk=$(grep -E "^\[WORKLOAD\]" "$f" 2>/dev/null | sed -n 's/.*tps=\([0-9.]*\).*/\1/p' | sort -nr | head -n 1)
      nh=$(grep -E "^\[WORKLOAD\]" "$f" 2>/dev/null | grep -c "hit=YES" || echo 0)
      hs=$( [ -s "/content/a100_results/${bn}.stream.txt" ] && echo 1 || echo 0 )
      echo "__STAGE__${bn}|${nw}|${nh}|${pk}|${hs}|${st}|${al}|${qc}"
    fi
  done

  if [ -n "$LOGF" ]; then
    grep -E "^\[WORKLOAD\]|^ALL |^STEADY|^\[qsa-cold\]|Loaded state|Prefilled real|prefill progress:" "$LOGF" 2>/dev/null | tail -n 18 | awk '{print "__WL__" $0}'
  fi
  echo "__TICK__"

  # Wait up to 0.45s, waking IMMEDIATELY on any FETCH command over stdin!
  if IFS=' ' read -r -t 0.45 -u 3 CMD ARG; then
    [ "$CMD" = "FETCH" ] && handle_fetch "$ARG"
  fi
done
'''

WL_RE = re.compile(
    r"\[WORKLOAD\]\s+(\S+)\s+depth=(\d+)\s+query_ms=([\d.]+)\s+tok=(\d+)\s+steps=(\d+)\s+"
    r"dec_s=([\d.]+)\s+tps=([\d.]+)\s+mean_ms=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)\s+"
    r"accept=([\d.]+)%\s+\((\d+)/(\d+)\)\s+hit=(\S+)"
)
ALL_RE = re.compile(
    r"ALL\s+\(W1-W\d+\):.*depth=(\d+)\.\.(\d+)\s+tok=(\d+)\s+steps=(\d+)\s+dec_s=([\d.]+)\s+"
    r"tps=([\d.]+)\s+mean_ms=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)\s+accept=([\d.]+)%.*W1_NEEDLE=(EXACT HIT|MISS)"
)
STEADY_RE = re.compile(
    r"STEADY\(W2-W\d+\):\s+tok=(\d+)\s+steps=(\d+)\s+dec_s=([\d.]+)\s+"
    r"tps=([\d.]+)\s+mean_ms=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)\s+accept=([\d.]+)%"
)
QSA_RE = re.compile(
    r"gpu_hits=\d+\s+\(([\d.]+)%\).*avg=([\d.]+)\s+us/L\s+\(([\d.]+)\s+ms/10L\)"
)
LOAD_RE = re.compile(r"(?:Loaded state|Prefilled real corpus).*depth=(\d+) tokens.*in ([\d.]+) s")
PF_PROG_RE = re.compile(r"prefill progress:\s+(\d+)\s+/\s+(\d+)\s+tok\s+\(([\d.]+)\s+t/s\)")
STREAM_WL_RE = re.compile(r">>> \[(\S+) \| depth=(\d+) \| prefill=([\d.]+) ms\] <<<")
STREAM_DONE_RE = re.compile(r"--- \[(\S+) DONE: ([\d.]+) t/s \| p50=([\d.]+) ms/step \| accept=([\d.]+)% \| hit=(\S+)\] ---")

SPARK = "▁▂▃▄▅▆▇█"


def parse_run_label(bn: str):
    if bn.startswith("real_"):
        return "REAL", "REAL 1M Code", 1048576, 1, "LOSSLESS", 14.0
    m_p = re.match(r"p0*(\d+)_(.+)", bn)
    patch = f"P{int(m_p.group(1)):04d}" if m_p else "RUN"
    rest = m_p.group(2) if m_p else bn
    mode = "SHARED" if "shared" in rest else "LOSSLESS"
    m_d = re.search(r"(\d+)m", rest)
    depth_m = int(m_d.group(1)) if m_d else 0
    ctx_tok = depth_m * 1048576 if depth_m else 0
    yarn = depth_m if depth_m >= 2 else 1
    st_gb = depth_m * 13.36 if depth_m else 0.0
    short = f"{patch} {depth_m}M {'S' if mode == 'SHARED' else 'L'}" if depth_m else bn[:14]
    return patch, short, ctx_tok, yarn, mode, st_gb


def parse_ctx_meta(log_name: str, proc_args: str):
    _patch, _short, ctx_tok, yarn, mode, st_gb = parse_run_label(log_name.replace(".log", ""))
    m_c = re.search(r"-c\s+(\d+)", proc_args)
    if m_c:
        ctx_tok = int(m_c.group(1))
    m_y = re.search(r"--rope-scale\s+(\d+)", proc_args)
    if m_y:
        yarn = int(m_y.group(1))
    if st_gb == 0.0 and ctx_tok > 0:
        st_gb = (ctx_tok / 2097152.0) * 26.73
    return ctx_tok, yarn, mode, st_gb


def parse_wl_lines(lines):
    parsed_wls = []
    all_row = None
    steady_row = None
    qsa_hits, qsa_dma = None, None
    load_str = ""
    depth_loaded = 0
    pf_prog = None
    for wl in lines:
        mp = PF_PROG_RE.search(wl)
        if mp:
            pf_prog = (int(mp.group(1)), int(mp.group(2)), float(mp.group(3)))
            continue
        ml = LOAD_RE.search(wl)
        if ml:
            depth_loaded = int(ml.group(1))
            load_str = f"ready in {ml.group(2)}s"
            continue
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
    return parsed_wls, all_row, steady_row, qsa_hits, qsa_dma, load_str, depth_loaded, pf_prog


def wrap_lines(lines, width: int):
    out = []
    width = max(10, width)
    for ln in lines:
        if not ln:
            out.append("")
            continue
        while len(ln) > width:
            out.append(ln[:width])
            ln = ln[width:]
        out.append(ln)
    return out


class MonitorState:
    def __init__(self):
        self.lock = threading.Lock()
        self.connected = False
        self.status_msg = "connecting to qwen4-a100..."
        self.gpu_util = 0.0
        self.vram_used = 0.0
        self.vram_tot = 40960.0
        self.gpu_temp = 0.0
        self.gpu_pwr = 0.0
        self.gpu_pwr_lim = 400.0
        self.ram_tot = 85000.0
        self.ram_used = 0.0
        self.ram_avail = 85000.0
        self.proc_phase = "STANDBY"
        self.proc_rss_gb = 0.0
        self.active_log = ""
        self.active_ctx_tok = 0
        self.active_yarn = 0
        self.active_mode = "LOSSLESS"
        self.active_wl_name = ""
        self.active_state_gb = 0.0
        self.load_done_str = ""

        # Active & preserved telemetry
        self.workloads_raw = []
        self.pending_wl = []
        self.last_nonempty_log = ""
        self.last_nonempty_raw = []

        # Cross-run history
        self.stages_order = []
        self.stages_info = {}
        self.pending_stages_order = []
        self.pending_stages = {}

        # Live stream buffer (large for full scrollback!)
        self.tokens = collections.deque(maxlen=4000)
        self.partial_line = ""
        self.live_scroll_off = 0  # 0 = pinned to bottom (auto-follow), >0 = lines scrolled up

        # View state: "live" | "history" | "detail"
        self.view_mode = "live"
        self.hist_sel = 0
        self.detail_run_id = ""
        self.detail_loading = False
        self.detail_wl_lines = []
        self.detail_out_lines = []
        self.detail_scroll = 0
        self.detail_cache = {}  # run_id -> (wl_lines, out_lines)
        self.stdin_lock = threading.Lock()
        self.ssh_stdin = None
        self.pending_fetch_id = ""

        self.byte_window = collections.deque(maxlen=120)
        self.tps_history = collections.deque(maxlen=40)
        self.live_est_tps = 0.0
        self.last_done_tps = 0.0
        self.last_done_p50 = 0.0
        self.last_done_acc = 0.0


def request_run_detail(state: MonitorState, run_id: str, force: bool = False):
    """Fetch full log + saved inference stream over the ALREADY-OPEN bidirectional SSH pipe (<50ms, never blocks on Jupyter!)."""
    with state.lock:
        info = state.stages_info.get(run_id, {})
        is_complete = bool(info.get("steady"))
        if not force and is_complete and run_id in state.detail_cache:
            wl_l, out_l = state.detail_cache[run_id]
            state.detail_wl_lines = wl_l
            state.detail_out_lines = out_l
            state.detail_loading = False
            return
        state.detail_loading = True
        if force or state.detail_run_id != run_id:
            state.detail_wl_lines = []
            state.detail_out_lines = [f"Fetching telemetry & inference output for {run_id} over live SSH..."]
        state.pending_fetch_id = run_id

    with state.stdin_lock:
        pipe = state.ssh_stdin
        if pipe is not None:
            try:
                pipe.write(f"FETCH {run_id}\n")
                pipe.flush()
                with state.lock:
                    if state.pending_fetch_id == run_id:
                        state.pending_fetch_id = ""
            except Exception:
                pass


def start_reader(colab_bin: str, session: str, state: MonitorState, stop_evt: threading.Event, reconnect_evt: threading.Event):
    while not stop_evt.is_set():
        reconnect_evt.clear()
        with state.lock:
            state.connected = False
            state.status_msg = f"connecting ({session})..."
        try:
            proc = subprocess.Popen(
                [colab_bin, "ssh", "-s", session, "--", "bash", "-c", REMOTE_LOOP],
                stdin=subprocess.PIPE,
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

        with state.stdin_lock:
            state.ssh_stdin = proc.stdin

        with state.lock:
            state.connected = True
            state.status_msg = f"live ({session})"
            pend = state.pending_fetch_id

        if pend:
            request_run_detail(state, pend, force=True)

        cur_fetch_bn = ""
        cur_fetch_wl = []
        cur_fetch_out = []

        try:
            for raw in proc.stdout:
                if stop_evt.is_set() or reconnect_evt.is_set():
                    break
                line = raw.rstrip("\r\n")
                now = time.time()
                if line.startswith("__DETAIL_BEGIN__"):
                    cur_fetch_bn = line[16:].strip()
                    cur_fetch_wl = []
                    cur_fetch_out = []
                elif line.startswith("__DWL__"):
                    cur_fetch_wl.append(line[7:])
                elif line.startswith("__DOUT__"):
                    cur_fetch_out.append(line[8:])
                elif line.startswith("__DETAIL_END__"):
                    bn_done = line[14:].strip() or cur_fetch_bn
                    wl_copy = list(cur_fetch_wl)
                    out_copy = list(cur_fetch_out) if cur_fetch_out else ["(no saved token output yet for this run)"]
                    with state.lock:
                        info = state.stages_info.get(bn_done, {})
                        if info.get("steady") and wl_copy:
                            state.detail_cache[bn_done] = (wl_copy, out_copy)
                        if state.detail_run_id == bn_done:
                            state.detail_wl_lines = wl_copy
                            state.detail_out_lines = out_copy
                            state.detail_loading = False
                    cur_fetch_bn = ""
                elif line.startswith("__TBYTES__"):
                    try:
                        nb = int(line[10:])
                    except ValueError:
                        nb = 0
                    with state.lock:
                        state.byte_window.append((now, nb))
                elif line.startswith("__TOK__"):
                    txt = line[7:]
                    with state.lock:
                        state.tokens.append(txt)
                        state.partial_line = ""
                        if state.live_scroll_off > 0:
                            # Keep viewport anchored while scrolled up!
                            state.live_scroll_off += 1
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
                    with state.lock:
                        state.partial_line = line[8:]
                elif line.startswith("__STAT__GPU="):
                    parts = [p.strip() for p in line[12:].split(",")]
                    if len(parts) >= 8:
                        with state.lock:
                            try:
                                state.gpu_util = float(parts[1])
                                state.vram_used = float(parts[2])
                                state.vram_tot = max(1.0, float(parts[3]))
                                state.gpu_temp = float(parts[4])
                                state.gpu_pwr = float(parts[5])
                                state.gpu_pwr_lim = max(1.0, float(parts[6]))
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
                            state.proc_phase = "IDLE · WARM"
                            state.proc_rss_gb = 0.0
                            state.active_wl_name = ""
                        else:
                            cols = pstr.split(None, 4)
                            if len(cols) >= 4:
                                try:
                                    state.proc_rss_gb = float(cols[2]) / (1024.0 * 1024.0)
                                except ValueError:
                                    pass
                                cmd = cols[3]
                                args_s = cols[4] if len(cols) > 4 else ""
                                if "tile_state" in args_s:
                                    m = re.search(r"--target\s+(\d+)", args_s)
                                    tgt = int(m.group(1)) if m else 0
                                    state.proc_phase = "TILING .STATE"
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
                                    if state.gpu_util >= 15.0:
                                        state.proc_phase = "PREFILL / DECODE" if "real_" in state.active_log and not state.active_wl_name else "DECODING LIVE"
                                    elif state.proc_rss_gb > 1.0:
                                        state.proc_phase = "LOADING STATE"
                                    else:
                                        state.proc_phase = "INITIALIZING"
                elif line.startswith("__STAT__LOGF="):
                    lf = line[13:].strip()
                    with state.lock:
                        bn = os.path.basename(lf) if lf else ""
                        if bn != state.active_log and any("[WORKLOAD]" in x for x in state.workloads_raw):
                            state.last_nonempty_log = state.active_log
                            state.last_nonempty_raw = list(state.workloads_raw)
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
                        state.pending_stages_order = []
                elif line.startswith("__STAGE__"):
                    parts = line[9:].split("|", 7)
                    if len(parts) == 8:
                        bn, nw, nh, pk, hs, st, al, qc = parts
                        with state.lock:
                            state.pending_stages_order.append(bn)
                            state.pending_stages[bn] = {
                                "nw": int(nw) if nw.isdigit() else 0,
                                "nh": int(nh) if nh.isdigit() else 0,
                                "pk": float(pk) if pk else 0.0,
                                "has_stream": hs == "1",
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
                        if any("[WORKLOAD]" in x for x in state.workloads_raw):
                            state.last_nonempty_log = state.active_log
                            state.last_nonempty_raw = list(state.workloads_raw)
                        state.stages_order = list(state.pending_stages_order)
                        state.stages_info = dict(state.pending_stages)
                        if state.stages_order:
                            state.hist_sel = min(state.hist_sel, len(state.stages_order) - 1)

                        cutoff = now - 2.0
                        while state.byte_window and state.byte_window[0][0] < cutoff:
                            state.byte_window.popleft()
                        if len(state.byte_window) >= 2:
                            dt = max(0.30, now - state.byte_window[0][0])
                            tot_b = sum(b for _, b in state.byte_window)
                            est = (tot_b / 4.1) / dt
                            state.live_est_tps = est
                            if est > 3.0:
                                state.tps_history.append(est)
                        else:
                            state.live_est_tps = 0.0

                        state.load_done_str = ""
                        for wl in state.workloads_raw:
                            ml = LOAD_RE.search(wl)
                            if ml:
                                state.active_ctx_tok = int(ml.group(1))
                                state.load_done_str = f"ready {ml.group(2)}s"
        finally:
            with state.stdin_lock:
                state.ssh_stdin = None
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
    return "━" * filled + "─" * (width - filled)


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


def init_palette():
    curses.start_color()
    curses.use_default_colors()
    use_256 = curses.COLORS >= 256
    if use_256:
        curses.init_pair(1, 240, -1)   # slate border
        curses.init_pair(2, 147, -1)   # soft lavender title
        curses.init_pair(3, 117, -1)   # sky blue
        curses.init_pair(4, 114, -1)   # sage mint green
        curses.init_pair(5, 216, -1)   # warm amber
        curses.init_pair(6, 203, -1)   # soft coral
        curses.init_pair(7, 252, -1)   # clean off-white
        curses.init_pair(8, 244, -1)   # muted gray
        curses.init_pair(9,  117, 236) # sky on charcoal pill
        curses.init_pair(10, 114, 236) # mint on charcoal pill
        curses.init_pair(11, 216, 236) # amber on charcoal pill
        curses.init_pair(12, 147, 236) # lavender on charcoal pill
        curses.init_pair(13, 255, 238) # selected row highlight
    else:
        curses.init_pair(1, curses.COLOR_WHITE, -1)
        curses.init_pair(2, curses.COLOR_CYAN, -1)
        curses.init_pair(3, curses.COLOR_CYAN, -1)
        curses.init_pair(4, curses.COLOR_GREEN, -1)
        curses.init_pair(5, curses.COLOR_YELLOW, -1)
        curses.init_pair(6, curses.COLOR_RED, -1)
        curses.init_pair(7, curses.COLOR_WHITE, -1)
        curses.init_pair(8, curses.COLOR_WHITE, -1)
        curses.init_pair(9,  curses.COLOR_BLACK, curses.COLOR_CYAN)
        curses.init_pair(10, curses.COLOR_BLACK, curses.COLOR_GREEN)
        curses.init_pair(11, curses.COLOR_BLACK, curses.COLOR_YELLOW)
        curses.init_pair(12, curses.COLOR_BLACK, curses.COLOR_WHITE)
        curses.init_pair(13, curses.COLOR_BLACK, curses.COLOR_CYAN)

    return {
        "bdr":   curses.color_pair(1),
        "title": curses.color_pair(2) | curses.A_BOLD,
        "sky":   curses.color_pair(3) | curses.A_BOLD,
        "sky_n": curses.color_pair(3),
        "mint":  curses.color_pair(4) | curses.A_BOLD,
        "amber": curses.color_pair(5) | curses.A_BOLD,
        "coral": curses.color_pair(6) | curses.A_BOLD,
        "txt":   curses.color_pair(7),
        "bold":  curses.color_pair(7) | curses.A_BOLD,
        "muted": curses.color_pair(8) | (0 if use_256 else curses.A_DIM),
        "p_sky": curses.color_pair(9)  | curses.A_BOLD,
        "p_mnt": curses.color_pair(10) | curses.A_BOLD,
        "p_amb": curses.color_pair(11) | curses.A_BOLD,
        "p_lav": curses.color_pair(12) | curses.A_BOLD,
        "sel":   curses.color_pair(13) | curses.A_BOLD,
    }


def ui_loop(stdscr, colab_bin: str, session: str, state: MonitorState, stop_evt: threading.Event, reconnect_evt: threading.Event):
    curses.curs_set(0)
    stdscr.keypad(True)
    stdscr.nodelay(True)
    stdscr.timeout(120)

    pal = init_palette()
    spin = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    frame = 0

    while not stop_evt.is_set():
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            stop_evt.set()
            break
        elif ch in (ord("r"), ord("R")):
            ref_id = None
            with state.lock:
                if state.view_mode == "detail" and state.detail_run_id:
                    ref_id = state.detail_run_id
            if ref_id:
                request_run_detail(state, ref_id, force=True)
            else:
                reconnect_evt.set()
        elif ch in (ord("l"), ord("L")):
            with state.lock:
                state.view_mode = "live"
        elif ch in (ord("c"), ord("C")):
            with state.lock:
                state.tokens.clear()
                state.partial_line = ""
                state.live_scroll_off = 0
                state.tps_history.clear()
        elif ch in (ord("h"), ord("H"), 9):  # h or Tab
            with state.lock:
                state.view_mode = "history" if state.view_mode != "history" else "live"
        elif ch in (27, ord("b"), ord("B")):  # Esc or b
            with state.lock:
                if state.view_mode == "detail":
                    state.view_mode = "history"
                elif state.view_mode == "history":
                    state.view_mode = "live"
                else:
                    state.live_scroll_off = 0  # jump back to follow
        elif ch in (curses.KEY_UP, ord("k")):
            with state.lock:
                if state.view_mode == "history":
                    state.hist_sel = max(0, state.hist_sel - 1)
                elif state.view_mode == "detail":
                    state.detail_scroll = max(0, state.detail_scroll - 1)
                else:
                    state.live_scroll_off += 1
        elif ch in (curses.KEY_DOWN, ord("j")):
            with state.lock:
                if state.view_mode == "history":
                    state.hist_sel = min(max(0, len(state.stages_order) - 1), state.hist_sel + 1)
                elif state.view_mode == "detail":
                    state.detail_scroll += 1
                else:
                    state.live_scroll_off = max(0, state.live_scroll_off - 1)
        elif ch == curses.KEY_PPAGE:
            with state.lock:
                if state.view_mode == "history":
                    state.hist_sel = max(0, state.hist_sel - 8)
                elif state.view_mode == "detail":
                    state.detail_scroll = max(0, state.detail_scroll - 12)
                else:
                    state.live_scroll_off += 12
        elif ch == curses.KEY_NPAGE:
            with state.lock:
                if state.view_mode == "history":
                    state.hist_sel = min(max(0, len(state.stages_order) - 1), state.hist_sel + 8)
                elif state.view_mode == "detail":
                    state.detail_scroll += 12
                else:
                    state.live_scroll_off = max(0, state.live_scroll_off - 12)
        elif ch in (ord("g"), curses.KEY_HOME):
            with state.lock:
                if state.view_mode == "detail":
                    state.detail_scroll = 0
                elif state.view_mode == "live":
                    state.live_scroll_off = 999999
        elif ch in (ord("G"), curses.KEY_END):
            with state.lock:
                if state.view_mode == "detail":
                    state.detail_scroll = 999999
                elif state.view_mode == "live":
                    state.live_scroll_off = 0  # re-engage auto-follow
        elif ch in (10, 13, curses.KEY_ENTER):
            sel_id = None
            with state.lock:
                if state.view_mode == "history" and state.stages_order:
                    sel_id = state.stages_order[state.hist_sel]
                    state.detail_run_id = sel_id
                    state.detail_scroll = 0
                    state.view_mode = "detail"
            if sel_id:
                request_run_detail(state, sel_id)

        frame = (frame + 1) % len(spin)
        stdscr.erase()
        H, W = stdscr.getmaxyx()

        with state.lock:
            connected = state.connected
            status_msg = state.status_msg
            gpu_util = state.gpu_util
            vram_used = state.vram_used / 1024.0
            vram_tot = state.vram_tot / 1024.0
            gpu_temp = state.gpu_temp
            gpu_pwr = state.gpu_pwr
            gpu_pwr_lim = state.gpu_pwr_lim
            ram_tot = state.ram_tot / 1024.0
            ram_used = (state.ram_tot - state.ram_avail) / 1024.0
            proc_phase = state.proc_phase
            proc_rss = state.proc_rss_gb
            active_log = state.active_log
            active_ctx_tok = state.active_ctx_tok
            active_yarn = state.active_yarn
            active_mode = state.active_mode
            active_wl_name = state.active_wl_name
            active_state_gb = state.active_state_gb
            load_done_str = state.load_done_str
            workloads_raw = list(state.workloads_raw)
            last_nonempty_log = state.last_nonempty_log
            last_nonempty_raw = list(state.last_nonempty_raw)
            stages_order = list(state.stages_order)
            stages_info = dict(state.stages_info)
            tokens = list(state.tokens)
            partial_line = state.partial_line
            live_scroll_off = state.live_scroll_off
            view_mode = state.view_mode
            hist_sel = state.hist_sel
            detail_run_id = state.detail_run_id
            detail_loading = state.detail_loading
            detail_wl_lines = list(state.detail_wl_lines)
            detail_out_lines = list(state.detail_out_lines)
            detail_scroll = state.detail_scroll
            live_est_tps = state.live_est_tps
            last_done_tps = state.last_done_tps
            last_done_p50 = state.last_done_p50
            last_done_acc = state.last_done_acc
            tps_hist = list(state.tps_history)

        # =====================================================================
        # ROW 0: TOP HEADER BAR
        # =====================================================================
        safe_add(stdscr, 0, 1, "QWEN4-35B-A3B", pal["title"])
        mode_tag = {"live": "LIVE", "history": "HISTORY", "detail": f"INSPECT: {detail_run_id}"}[view_mode]
        safe_add(stdscr, 0, 15, f"·  Mission Control v4  [{mode_tag}]", pal["muted"])
        pill = f" ● LIVE {spin[frame]} " if connected else f" ◌ {status_msg} "
        safe_add(stdscr, 0, max(50, W - len(pill) - 11), pill, pal["p_mnt"] if connected else pal["p_amb"])
        safe_add(stdscr, 0, max(62, W - 10), time.strftime("%H:%M:%S"), pal["muted"])

        # =====================================================================
        # VIEW 3: FULL RUN DETAIL & SCROLLABLE INFERENCE OUTPUT INSPECTOR
        # =====================================================================
        if view_mode == "detail":
            d_wls, d_all, d_steady, d_hits, d_dma, d_ld, _dl, _pf = parse_wl_lines(detail_wl_lines)
            top_h = min(13, max(6, len(d_wls) + (2 if d_steady else 0) + 4))
            info = stages_info.get(detail_run_id, {})
            sub_hdr = f"RUN DETAILS · {detail_run_id}"
            if d_hits is not None:
                sub_hdr += f"  |  Slab {d_hits:.1f}% · DMA {d_dma:.2f} ms/10L"
            draw_box(stdscr, 1, 1, top_h, W - 2, sub_hdr, pal["bdr"], pal["title"])
            hdr = f"{'WORKLOAD':<20} {'DEPTH':>10} {'TOK':>5} {'t/s':>8} {'p50 ms':>8} {'p95 ms':>8} {'ACCEPT':>8}  {'RECALL':<10}"
            safe_add(stdscr, 2, 3, hdr, pal["muted"] | curses.A_BOLD)
            ry = 3
            if detail_loading:
                safe_add(stdscr, ry, 3, f"{spin[frame]} Fetching telemetry & inference output from qwen4-a100...", pal["amber"])
            elif not d_wls:
                safe_add(stdscr, ry, 3, "No completed [WORKLOAD] rows yet in this log.", pal["muted"])
            else:
                for r in d_wls[: top_h - 4]:
                    if ry >= 1 + top_h - 1:
                        break
                    rec_txt = "✓ HIT" if r["hit"] else "·"
                    t_attr = pal["mint"] if r["tps"] >= 85 else (pal["sky"] if r["tps"] >= 55 else pal["amber"])
                    ll = f"{r['name']:<20} {r['depth']:>10,} {r['tok']:>5d} "
                    safe_add(stdscr, ry, 3, ll, pal["txt"])
                    safe_add(stdscr, ry, 3 + len(ll), f"{r['tps']:>7.2f} ", t_attr)
                    rest = f"{r['p50']:>8.2f} {r['p95']:>8.2f} {r['acc']:>7.1f}%  "
                    safe_add(stdscr, ry, 3 + len(ll) + 8, rest, pal["txt"])
                    safe_add(stdscr, ry, 3 + len(ll) + 8 + len(rest), rec_txt, pal["mint"] if r["hit"] else pal["muted"])
                    ry += 1
                if d_steady and ry < 1 + top_h - 1:
                    s_lbl = "STEADY (W2-W6)" if detail_run_id.startswith("real_") else "STEADY (W2-W5)"
                    s_line = f"{s_lbl:<20} {'WARM SLAB':>10} {d_steady['tok']:>5d} {d_steady['tps']:>7.2f} {d_steady['p50']:>8.2f} {d_steady['p95']:>8.2f} {d_steady['acc']:>7.1f}%  {info.get('nh',0)}/{info.get('nw',0)} HIT"
                    safe_add(stdscr, ry, 3, s_line, pal["mint"])
                    ry += 1
                if d_all and ry < 1 + top_h - 1:
                    a_line = f"{'ALL    (TOTAL)':<20} {'SUMMARY':>10} {d_all['tok']:>5d} {d_all['tps']:>7.2f} {d_all['p50']:>8.2f} {d_all['p95']:>8.2f} {d_all['acc']:>7.1f}%  W1 {d_all['needle']}"
                    safe_add(stdscr, ry, 3, a_line, pal["sky"])

            out_y = 1 + top_h
            out_h = H - out_y - 1
            if out_h >= 4:
                inner_w = max(10, W - 6)
                inner_h = out_h - 2
                wrapped = wrap_lines(detail_out_lines, inner_w)
                max_scr = max(0, len(wrapped) - inner_h)
                scr = min(max_scr, max(0, detail_scroll))
                with state.lock:
                    state.detail_scroll = scr
                pct = int(round(100.0 * scr / max(1, max_scr))) if max_scr > 0 else 100
                o_title = f"INFERENCE OUTPUT · lines {scr + 1}-{min(len(wrapped), scr + inner_h)}/{len(wrapped)} ({pct}%)"
                draw_box(stdscr, out_y, 1, out_h, W - 2, o_title, pal["bdr"], pal["sky"])
                for idx, ln in enumerate(wrapped[scr : scr + inner_h]):
                    attr = pal["txt"]
                    if ln.startswith(">>> [") or ln.startswith("───"):
                        attr = pal["sky"]
                    elif ln.startswith("--- ["):
                        attr = pal["mint"]
                    elif any(k in ln for k in ("FALCON-9314-OMEGA", "ORION-4821-SIGMA", "KESTREL-7392-DELTA", "VALKYRIE-6105-THETA", "HYPERION-2948-KAPPA", "ZENITH-8517-LAMBDA")):
                        attr = pal["amber"]
                    safe_add(stdscr, out_y + 1 + idx, 3, ln, attr)

            footer = " [Esc/b] back to history   [r] refresh   [↑/↓ j/k PgUp/PgDn g/G] scroll output   [l] live   [q] quit "
            safe_add(stdscr, H - 1, 1, footer, pal["muted"])
            stdscr.refresh()
            continue

        # =====================================================================
        # SHARED TOP BANNER + 3 TELEMETRY CARDS (LIVE & HISTORY VIEWS)
        # =====================================================================
        parsed_wls, all_row, steady_row, qsa_hits, qsa_dma, _ld, _dl, pf_prog = parse_wl_lines(workloads_raw)
        showing_prev = False
        board_log = active_log
        # Preserve live prefill progress even if showing_prev holds previous scoreboard
        live_pf_prog = pf_prog
        if not parsed_wls and last_nonempty_raw:
            parsed_wls, all_row, steady_row, qsa_hits, qsa_dma, _ld, _dl, _pf2 = parse_wl_lines(last_nonempty_raw)
            showing_prev = True
            board_log = last_nonempty_log
        pf_prog = live_pf_prog

        n_wl_done = len(parsed_wls)
        hit_cnt = sum(1 for r in parsed_wls if r["hit"])
        hit_denom = n_wl_done
        avg_acc = (sum(r["acc"] for r in parsed_wls) / n_wl_done) if n_wl_done else last_done_acc
        cur_p50 = (steady_row["p50"] if steady_row else (parsed_wls[-1]["p50"] if parsed_wls else last_done_p50))
        cur_tps = (live_est_tps if live_est_tps >= 3.0 else (steady_row["tps"] if steady_row else (parsed_wls[-1]["tps"] if parsed_wls else last_done_tps)))
        tps_src = "live" if live_est_tps >= 3.0 else ("prev steady" if showing_prev else ("steady" if steady_row else ("last wl" if parsed_wls else "standby")))

        draw_box(stdscr, 1, 1, 4, W - 2, "CONTEXT & RUN PIPELINE", pal["bdr"], pal["title"])
        ctx_m = active_ctx_tok / 1e6 if active_ctx_tok > 0 else 0.0
        ctx_badge = f" CTX {active_ctx_tok:,} ({ctx_m:.2f}M · {active_yarn}× YaRN) " if active_ctx_tok > 0 else " CTX detecting... "
        mode_badge = f" {active_mode} "
        phase_badge = f" {proc_phase} "

        x_cur = 3
        safe_add(stdscr, 2, x_cur, ctx_badge, pal["p_sky"])
        x_cur += len(ctx_badge) + 1
        safe_add(stdscr, 2, x_cur, mode_badge, pal["p_lav"] if active_mode == "LOSSLESS" else pal["p_amb"])
        x_cur += len(mode_badge) + 1
        phase_attr = pal["p_mnt"] if "DECOD" in proc_phase else (pal["p_amb"] if ("LOAD" in proc_phase or "TIL" in proc_phase or "PREFILL" in proc_phase) else pal["muted"])
        safe_add(stdscr, 2, x_cur, phase_badge, phase_attr)
        x_cur += len(phase_badge) + 2
        if pf_prog and not active_wl_name:
            pct_pf = 100.0 * pf_prog[0] / max(1, pf_prog[1])
            eta_s = (pf_prog[1] - pf_prog[0]) / max(1.0, pf_prog[2])
            safe_add(stdscr, 2, x_cur, f"Prefill {pf_prog[0]:,}/{pf_prog[1]:,} ({pct_pf:.1f}% · {pf_prog[2]:,.0f} t/s · ETA {eta_s:.0f}s)", pal["amber"])
        elif active_wl_name:
            safe_add(stdscr, 2, x_cur, f"Active: {active_wl_name}", pal["sky"])
        elif active_log:
            extra = f" ({load_done_str})" if load_done_str else ""
            safe_add(stdscr, 2, x_cur, f"Log: {active_log}{extra}", pal["muted"])

        px = 3
        recent_keys = list(reversed(stages_order[:6]))
        for idx, skey in enumerate(recent_keys):
            info = stages_info.get(skey, {})
            _p, slbl, _ct, _y, _m, _gb = parse_run_label(skey)
            is_act = (skey + ".log" == active_log)
            tot_w = 6 if skey.startswith("real_") else 5
            if info.get("steady"):
                ms = STEADY_RE.search(info["steady"])
                tps_s = f" {float(ms.group(4)):.0f}t/s" if ms else " ok"
                seg = f"✓ {slbl}{tps_s}"
                attr = pal["mint"] if not is_act else pal["sky"]
            elif is_act:
                seg = f"▶ {slbl} [{info.get('nw', 0)}/{tot_w}]"
                attr = pal["amber"]
            else:
                seg = f"◐ {slbl} [{info.get('nw', 0)}/{tot_w}]"
                attr = pal["muted"]
            if px + len(seg) + 3 < W - 2:
                safe_add(stdscr, 3, px, seg, attr)
                px += len(seg)
                if idx + 1 < len(recent_keys):
                    safe_add(stdscr, 3, px, " · ", pal["muted"])
                    px += 3

        # 3-Column Cards
        y_cards = 5
        card_h = 6
        col_w = max(24, (W - 4) // 3)
        c1_x, c2_x, c3_x = 1, 1 + col_w + 1, 1 + 2 * (col_w + 1)
        c3_w = max(24, W - c3_x - 1)

        draw_box(stdscr, y_cards, c1_x, card_h, col_w, "THROUGHPUT", pal["bdr"], pal["title"])
        tps_big = f" {cur_tps:6.2f} t/s " if cur_tps > 0 else "  --.-- t/s "
        safe_add(stdscr, y_cards + 1, c1_x + 2, tps_big, pal["p_mnt"] if cur_tps >= 60 else (pal["p_sky"] if cur_tps > 0 else pal["muted"]))
        safe_add(stdscr, y_cards + 1, c1_x + 2 + len(tps_big) + 1, tps_src, pal["muted"])
        safe_add(stdscr, y_cards + 2, c1_x + 2, "Trend ", pal["muted"])
        safe_add(stdscr, y_cards + 2, c1_x + 8, make_sparkline(tps_hist, max(8, col_w - 11)), pal["sky_n"])
        safe_add(stdscr, y_cards + 3, c1_x + 2, "p50   ", pal["muted"])
        safe_add(stdscr, y_cards + 3, c1_x + 8, f"{cur_p50:5.2f} ms/step", pal["sky"] if cur_p50 > 0 else pal["muted"])
        pk_tps = max([r["tps"] for r in parsed_wls] + [cur_tps, 0.0])
        safe_add(stdscr, y_cards + 4, c1_x + 2, "Peak  ", pal["muted"])
        safe_add(stdscr, y_cards + 4, c1_x + 8, f"{pk_tps:6.2f} t/s", pal["bold"])

        draw_box(stdscr, y_cards, c2_x, card_h, col_w, "ACCURACY & QSA CACHE", pal["bdr"], pal["title"])
        bw2 = max(6, min(14, col_w - 23))
        safe_add(stdscr, y_cards + 1, c2_x + 2, "Recall ", pal["muted"])
        if hit_denom > 0:
            rec_pct = 100.0 * hit_cnt / hit_denom
            safe_add(stdscr, y_cards + 1, c2_x + 9, f"{hit_cnt}/{hit_denom} ({rec_pct:3.0f}%)", pal["mint"] if hit_cnt == hit_denom else pal["amber"])
        else:
            safe_add(stdscr, y_cards + 1, c2_x + 9, "awaiting W1...", pal["muted"])
        safe_add(stdscr, y_cards + 2, c2_x + 2, "Accept ", pal["muted"])
        safe_add(stdscr, y_cards + 2, c2_x + 9, f"{make_bar(avg_acc/100.0, bw2)} {avg_acc:4.1f}%", pal["sky_n"])
        safe_add(stdscr, y_cards + 3, c2_x + 2, "Slab   ", pal["muted"])
        if qsa_hits is not None:
            safe_add(stdscr, y_cards + 3, c2_x + 9, f"{make_bar(qsa_hits/100.0, bw2)} {qsa_hits:4.1f}%", pal["mint"])
            safe_add(stdscr, y_cards + 4, c2_x + 2, "DMA    ", pal["muted"])
            safe_add(stdscr, y_cards + 4, c2_x + 9, f"{qsa_dma:5.2f} ms/10L · 0 B SSD", pal["txt"])
        else:
            safe_add(stdscr, y_cards + 3, c2_x + 9, "512K HBM2e + Host DDR4", pal["txt"])
            safe_add(stdscr, y_cards + 4, c2_x + 2, "Wear   ", pal["muted"])
            safe_add(stdscr, y_cards + 4, c2_x + 9, "0 B SSD (100% RAM)", pal["mint"])

        draw_box(stdscr, y_cards, c3_x, card_h, c3_w, "A100 & HOST DDR4", pal["bdr"], pal["title"])
        bw3 = max(6, min(14, c3_w - 25))
        u_attr = pal["mint"] if gpu_util >= 70 else (pal["amber"] if gpu_util >= 15 else pal["muted"])
        safe_add(stdscr, y_cards + 1, c3_x + 2, "GPU   ", pal["muted"])
        safe_add(stdscr, y_cards + 1, c3_x + 8, f"{make_bar(gpu_util/100.0, bw3)} {gpu_util:3.0f}% {gpu_temp:2.0f}°C", u_attr)
        v_frac = vram_used / max(0.1, vram_tot)
        safe_add(stdscr, y_cards + 2, c3_x + 2, "HBM2e ", pal["muted"])
        safe_add(stdscr, y_cards + 2, c3_x + 8, f"{make_bar(v_frac, bw3)} {vram_used:4.1f}/{vram_tot:2.0f}G", pal["sky_n"] if v_frac < 0.93 else pal["coral"])
        r_frac = ram_used / max(0.1, ram_tot)
        safe_add(stdscr, y_cards + 3, c3_x + 2, "DDR4  ", pal["muted"])
        safe_add(stdscr, y_cards + 3, c3_x + 8, f"{make_bar(r_frac, bw3)} {ram_used:4.1f}/{ram_tot:2.0f}G", pal["txt"] if r_frac < 0.88 else pal["amber"])
        if active_state_gb > 0 and "LOAD" in proc_phase:
            ld_est = min(1.0, max(0.0, (proc_rss - 3.0) / max(1.0, active_state_gb * 0.82)))
            safe_add(stdscr, y_cards + 4, c3_x + 2, "Load  ", pal["muted"])
            safe_add(stdscr, y_cards + 4, c3_x + 8, f"{make_bar(ld_est, bw3)} {proc_rss:4.1f}G RSS", pal["amber"])
        else:
            safe_add(stdscr, y_cards + 4, c3_x + 2, "Power ", pal["muted"])
            safe_add(stdscr, y_cards + 4, c3_x + 8, f"{gpu_pwr:3.0f}/{gpu_pwr_lim:3.0f}W · RSS {proc_rss:4.1f}G", pal["txt"])

        # =====================================================================
        # VIEW 2: SELECTABLE CROSS-PATCH RUN HISTORY
        # =====================================================================
        wl_y = y_cards + card_h
        if view_mode == "history":
            hist_h = max(6, H - wl_y - 1)
            draw_box(stdscr, wl_y, 1, hist_h, W - 2, "SELECT A RUN (↑/↓ + Enter for full details & inference output · [Esc] live)", pal["bdr"], pal["sky"])
            hdr = f"  {'RUN':<30} {'STEADY':>9} {'PEAK':>9} {'p50 ms':>8} {'ACCEPT':>8} {'SLAB':>7} {'DMA/10L':>8} {'HITS':>5} {'OUT':>4}"
            safe_add(stdscr, wl_y + 1, 2, hdr, pal["muted"] | curses.A_BOLD)
            vis_rows = max(1, hist_h - 3)
            top_idx = max(0, min(hist_sel - vis_rows // 2, max(0, len(stages_order) - vis_rows)))
            ry = wl_y + 2
            for idx in range(top_idx, min(len(stages_order), top_idx + vis_rows)):
                skey = stages_order[idx]
                info = stages_info.get(skey, {})
                ms = STEADY_RE.search(info.get("steady", ""))
                mq = QSA_RE.search(info.get("qsa", ""))
                st_tps = float(ms.group(4)) if ms else 0.0
                st_p50 = float(ms.group(6)) if ms else 0.0
                st_acc = float(ms.group(8)) if ms else 0.0
                pk = info.get("pk", 0.0)
                slb = f"{float(mq.group(1)):5.1f}%" if mq else "    —"
                dma = f"{float(mq.group(3)):5.2f}m" if mq else "     —"
                hits = f"{info.get('nh', 0)}/{info.get('nw', 0)}"
                out_tag = "TXT" if info.get("has_stream") else "log"
                is_sel = (idx == hist_sel)
                prefix = "▶ " if is_sel else "  "
                is_new = skey.startswith("p0031") or skey.startswith("real_")
                row_attr = pal["sel"] if is_sel else (pal["mint"] if (is_new and ms) else (pal["amber"] if not ms else pal["txt"]))
                tot_w = 6 if skey.startswith("real_") else 5
                st_s = f"{st_tps:6.2f}t/s" if ms else f"  [{info.get('nw',0)}/{tot_w}]"
                pk_s = f"{pk:6.2f}t/s" if pk > 0 else "      —"
                p50_s = f"{st_p50:7.2f}" if ms else "      —"
                acc_s = f"{st_acc:6.1f}%" if ms else "      —"
                line_s = f"{prefix}{skey:<30} {st_s:>9} {pk_s:>9} {p50_s:>8} {acc_s:>8} {slb:>7} {dma:>8} {hits:>5} {out_tag:>4}"
                if is_sel:
                    line_s = line_s.ljust(max(len(line_s), W - 4))
                safe_add(stdscr, ry, 2, line_s, row_attr)
                ry += 1

            footer = " [↑/↓ j/k] select run   [Enter] inspect details & output   [h/Esc] live view   [q] quit "
            safe_add(stdscr, H - 1, 1, footer, pal["muted"])
            stdscr.refresh()
            continue

        # =====================================================================
        # VIEW 1: LIVE SCOREBOARD + FULLY SCROLLABLE STREAM
        # =====================================================================
        extra_rows = (1 if showing_prev else 0) + (2 if steady_row else 0)
        wl_h = min(12, max(5, len(parsed_wls) + extra_rows + 3))
        if wl_y + wl_h < H - 4:
            if showing_prev:
                sb_title = f"HOLDING LAST: {board_log} · NEXT ({active_log}) {proc_phase}"
            else:
                sb_title = f"WORKLOAD SCOREBOARD · {board_log or 'standby'}"
            draw_box(stdscr, wl_y, 1, wl_h, W - 2, sb_title, pal["bdr"], pal["amber"] if showing_prev else pal["title"])
            hdr = f"{'WORKLOAD':<20} {'DEPTH':>10} {'TOK':>5} {'t/s':>8} {'p50 ms':>8} {'p95 ms':>8} {'ACCEPT':>8}  {'RECALL':<10}"
            safe_add(stdscr, wl_y + 1, 3, hdr, pal["muted"] | curses.A_BOLD)
            row_y = wl_y + 2
            if showing_prev and row_y < wl_y + wl_h - 1:
                if pf_prog:
                    pct_pf = pf_prog[0] / max(1, pf_prog[1])
                    eta_s = (pf_prog[1] - pf_prog[0]) / max(1.0, pf_prog[2])
                    safe_add(stdscr, row_y, 3, f"{spin[frame]} Prefilling 1M codebase {make_bar(pct_pf, 16)} {pf_prog[0]:,}/{pf_prog[1]:,} ({pct_pf*100:.1f}% · {pf_prog[2]:,.0f} t/s · ETA {eta_s:.0f}s)", pal["amber"])
                else:
                    safe_add(stdscr, row_y, 3, f"{spin[frame]} Next batch ({active_log}) loading state... RSS {proc_rss:.1f} GiB · GPU {gpu_util:.0f}%", pal["amber"])
                row_y += 1
            if not parsed_wls:
                if pf_prog:
                    pct_pf = pf_prog[0] / max(1, pf_prog[1])
                    eta_s = (pf_prog[1] - pf_prog[0]) / max(1.0, pf_prog[2])
                    safe_add(stdscr, row_y, 3, f"{spin[frame]} Prefilling 1M codebase {make_bar(pct_pf, 18)} {pf_prog[0]:,}/{pf_prog[1]:,} ({pct_pf*100:.1f}% · {pf_prog[2]:,.0f} t/s · ETA {eta_s:.0f}s)", pal["amber"])
                else:
                    safe_add(stdscr, row_y, 3, f"{spin[frame]} Loading state / prefilling W1... (RSS: {proc_rss:.2f} GiB · GPU: {gpu_util:.0f}%)", pal["amber"])
            else:
                base_attr = pal["muted"] if showing_prev else pal["txt"]
                for r in parsed_wls[-(wl_h - 4):]:
                    if row_y >= wl_y + wl_h - 1:
                        break
                    rec_txt = "✓ HIT" if r["hit"] else "·"
                    t_attr = pal["muted"] if showing_prev else (pal["mint"] if r["tps"] >= 85 else (pal["sky"] if r["tps"] >= 55 else pal["amber"]))
                    ll = f"{r['name']:<20} {r['depth']:>10,} {r['tok']:>5d} "
                    safe_add(stdscr, row_y, 3, ll, base_attr)
                    safe_add(stdscr, row_y, 3 + len(ll), f"{r['tps']:>7.2f} ", t_attr)
                    rest = f"{r['p50']:>8.2f} {r['p95']:>8.2f} {r['acc']:>7.1f}%  "
                    safe_add(stdscr, row_y, 3 + len(ll) + 8, rest, base_attr)
                    safe_add(stdscr, row_y, 3 + len(ll) + 8 + len(rest), rec_txt, (pal["mint"] if not showing_prev else pal["muted"]) if r["hit"] else pal["muted"])
                    row_y += 1
                if steady_row and row_y < wl_y + wl_h - 1:
                    s_lbl = "STEADY (W2-W6)" if board_log.startswith("real_") else "STEADY (W2-W5)"
                    s_line = f"{s_lbl:<20} {'WARM SLAB':>10} {steady_row['tok']:>5d} {steady_row['tps']:>7.2f} {steady_row['p50']:>8.2f} {steady_row['p95']:>8.2f} {steady_row['acc']:>7.1f}%  {hit_cnt}/{hit_denom} HIT"
                    safe_add(stdscr, row_y, 3, s_line, pal["muted"] if showing_prev else pal["mint"])
                    row_y += 1
                if all_row and row_y < wl_y + wl_h - 1:
                    a_line = f"{'ALL    (TOTAL)':<20} {'SUMMARY':>10} {all_row['tok']:>5d} {all_row['tps']:>7.2f} {all_row['p50']:>8.2f} {all_row['p95']:>8.2f} {all_row['acc']:>7.1f}%  W1 {all_row['needle']}"
                    safe_add(stdscr, row_y, 3, a_line, pal["muted"] if showing_prev else pal["sky"])

        # Scrollable Live Stream Pane
        tok_y = wl_y + wl_h
        tok_h = H - tok_y - 1
        if tok_h >= 4:
            inner_w = max(10, W - 6)
            inner_h = tok_h - 2
            raw_stream = list(tokens)
            if partial_line:
                raw_stream.append(partial_line + "▌")
            wrapped = wrap_lines(raw_stream, inner_w)
            max_off = max(0, len(wrapped) - inner_h)
            off = min(max_off, max(0, live_scroll_off))
            with state.lock:
                state.live_scroll_off = off
            end_i = len(wrapped) - off
            beg_i = max(0, end_i - inner_h)
            if off == 0:
                t_title = f"LIVE STREAM · FOLLOW · {cur_tps:5.1f} t/s  ({len(wrapped)} lines)"
            else:
                t_title = f"LIVE STREAM · SCROLLED +{off} (press [G] to follow) · lines {beg_i + 1}-{end_i}/{len(wrapped)}"
            draw_box(stdscr, tok_y, 1, tok_h, W - 2, t_title, pal["bdr"], pal["amber"] if off > 0 else pal["title"])
            for idx, ln in enumerate(wrapped[beg_i:end_i]):
                attr = pal["txt"]
                if ln.startswith(">>> [") or ln.startswith("───"):
                    attr = pal["sky"]
                elif ln.startswith("--- ["):
                    attr = pal["mint"]
                elif any(k in ln for k in ("FALCON-9314-OMEGA", "ORION-4821-SIGMA", "KESTREL-7392-DELTA", "VALKYRIE-6105-THETA", "HYPERION-2948-KAPPA", "ZENITH-8517-LAMBDA")):
                    attr = pal["amber"]
                safe_add(stdscr, tok_y + 1 + idx, 3, ln, attr)

        footer = " [↑/↓ PgUp/PgDn g/G] scroll stream   [h] browse & inspect runs   [c] clear   [r] reconnect   [q] quit "
        safe_add(stdscr, H - 1, 1, footer, pal["muted"])
        stdscr.refresh()


def main():
    ap = argparse.ArgumentParser(description="Mission-Control V4 TUI for Qwen4-35B-A3B Colab A100 runs")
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
        curses.wrapper(ui_loop, args.colab, args.session, state, stop_evt, reconnect_evt)
    except KeyboardInterrupt:
        stop_evt.set()
    finally:
        stop_evt.set()
        t.join(timeout=2.0)


if __name__ == "__main__":
    main()
