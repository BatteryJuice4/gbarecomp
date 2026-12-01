#!/usr/bin/env python3
"""coverage_scan.py — run a gbarecomp game, capture every self-heal dispatch
miss and any crash, and emit a human-reviewed TOML proposal.

This automates the manual workflow described in the project's DEBUG.md /
PRINCIPLES.md: play (or headlessly step) the game with
GBARECOMP_SELFHEAL_VERBOSE=1 and GBARECOMP_MISS_RAM_DUMP_DIR set, then:

  * parse the log for every distinct "SELF-HEAL dispatch miss" PC, its ARM/
    THUMB mode, whether it healed to native, and whether it was reached via
    a "top level" (no reliable return address — often a coroutine/task
    switch, see game.toml's notes on that pattern) or ordinary call flow;
  * for every RAM-domain (IWRAM 0x03xxxxxx / EWRAM 0x02xxxxxx) miss, byte-
    diff the live memory snapshot captured at the moment of the miss against
    the ROM to tell a genuine code_copy candidate (the region matches ROM
    bytes) apart from truly dynamic content (no match anywhere in the ROM —
    decompressed or generated at runtime, not safe to hardcode);
  * flag when several different RAM destinations matched the SAME ROM
    source — a strong sign of a template the game copies per task/instance,
    which is also not safe to hardcode a single fixed code_copy for;
  * cross-reference an existing game.toml (if given) so already-declared
    addresses are not re-proposed;
  * separately report anything that looks like a crash or a hang, with the
    surrounding log context, so those don't get lost in the miss-list noise.

The proposal file is written CONTINUOUSLY while the game runs (every
--write-interval seconds, atomically, plus once more right after the
process exits) — not just once at the end. If the terminal running this
script gets closed at the same moment as the game window (or the script
itself is killed), the proposal file on disk still reflects everything
seen up to the last write, rather than being lost entirely.

It NEVER writes game.toml directly (PRINCIPLES.md "Never auto-write
game.toml") — output is a separate proposal file for a human to review and
merge by hand, same as the runtime's own recomp_master_misses.toml.frag.

Usage:
    python3 tools/coverage_scan.py \\
        --exe path/to/GameRecomp \\
        --bios bios/gba_bios.bin \\
        --rom path/to/game.gba \\
        [--config path/to/game.toml] \\
        [--frames N]            # headless: run exactly N frames and exit
        [--dump-dir DIR]        # default: a temp dir, kept for inspection
        [--out proposals.toml]  # default: coverage_scan_proposals.toml
        [--write-interval SECONDS]  # default: 5
        [--ignore-ranges 0x0811B000-0x0811E000,0x08083500-0x08083600]
        [--timeout SECONDS]     # kill the process after this long (windowed runs)

With no --frames, the game launches in its normal windowed mode so you can
play it by hand; quit normally (or let it crash, or just close the
terminal) and --out already has everything seen up to the last periodic
write. With --frames N it runs headless for exactly N frames, useful for
quick unattended regression checks.
"""

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

BIOS_END = 0x0000_4000
EWRAM_BASE, EWRAM_SIZE = 0x0200_0000, 256 * 1024
IWRAM_BASE, IWRAM_SIZE = 0x0300_0000, 32 * 1024
CART_BASE = 0x0800_0000

# ── Log line patterns ────────────────────────────────────────────────────
RE_MISS = re.compile(
    r"SELF-HEAL dispatch miss for pc=(0x[0-9A-Fa-f]+)(?:\s*<near[^>]*>)?\s*"
    r"\((thumb|arm)\)"
)
RE_TOPLEVEL = re.compile(
    r"SELF-HEAL bridge entered at top level \(empty call-return stack\) "
    r"for pc=(0x[0-9A-Fa-f]+)"
)
RE_HEALED = re.compile(
    r"self_heal: HEALED (0x[0-9A-Fa-f]+) \((thumb|arm)\) -> native"
)
RE_HANG = re.compile(r"\[hang-watchdog\]")
RE_IRQ_ABANDON = re.compile(r"runtime_irq: handler at depth .* did not iret")

# Recovery messages that mention "abort" in passing but are NOT a crash —
# checked before the generic "abort" fallback below.
SAFE_SUBSTRINGS = (
    "instead of aborting",  # call-return shadow-stack eviction (this project's fix)
    "healing to static at pc=",  # nested-bridge stuck-threshold escape
)

# Known hard-abort signatures (std::abort() call sites in
# src/runtime/runtime_arm_default_aborts.cpp and src/armv4t/runtime_arm.cpp).
CRASH_SUBSTRINGS = (
    "STRICT_STATIC dispatch miss",
    "SELF-HEAL bridge hit interpreter",
    "exceeded",  # "...exceeded 200000000 instructions...Aborting"
    "unimplemented op",
    "with no active bus",
    "generated call-return stack overflow",  # pre-fix message; watch for regressions
    "runtime_trace: branch",
)


@dataclass
class MissInfo:
    addr: int
    mode: str = ""
    top_level: bool = False
    healed: bool = False


class ScanResult:
    """Incrementally-updated, thread-safe scan state. One writer (the log
    feeder, called from the subprocess-reading thread), one reader (the
    periodic proposal writer, called from a background thread) — the lock
    just needs to keep a snapshot() from racing a feed_line()."""

    def __init__(self):
        self._lock = threading.Lock()
        self.misses = {}          # addr -> MissInfo
        self.crash_lines = []     # (lineno, context_text)
        self.hang_lines = []      # (lineno, line)
        self.warning_lines = []   # (lineno, line)
        self.exit_code = None
        self.killed_by_signal = 0
        self._recent = []         # small ring for crash context lookback

    def feed_line(self, lineno, line):
        m = RE_MISS.search(line)
        if m:
            addr = int(m.group(1), 16)
            with self._lock:
                info = self.misses.setdefault(addr, MissInfo(addr=addr))
                info.mode = m.group(2)
            return
        m = RE_TOPLEVEL.search(line)
        if m:
            addr = int(m.group(1), 16)
            with self._lock:
                self.misses.setdefault(addr, MissInfo(addr=addr)).top_level = True
            return
        m = RE_HEALED.search(line)
        if m:
            addr = int(m.group(1), 16)
            with self._lock:
                self.misses.setdefault(addr, MissInfo(addr=addr)).healed = True
            return
        if RE_HANG.search(line):
            with self._lock:
                self.hang_lines.append((lineno, line.rstrip()))
            return
        if RE_IRQ_ABANDON.search(line):
            with self._lock:
                self.warning_lines.append((lineno, line.rstrip()))
            return
        if any(s in line for s in SAFE_SUBSTRINGS):
            return
        if any(s in line for s in CRASH_SUBSTRINGS) or " abort" in line.lower():
            with self._lock:
                # A few lines of lookback context, same shape as offline parsing.
                context = "".join(self._recent[-2:] + [line])
                self.crash_lines.append((lineno, context))
        # Keep a short rolling window for crash context regardless of match,
        # so the "before" lines are available if the *next* line is a crash.
        self._recent.append(line)
        if len(self._recent) > 8:
            self._recent.pop(0)

    def snapshot(self):
        """A shallow copy safe to format from without holding the lock."""
        with self._lock:
            snap = ScanResult()
            snap.misses = dict(self.misses)
            snap.crash_lines = list(self.crash_lines)
            snap.hang_lines = list(self.hang_lines)
            snap.warning_lines = list(self.warning_lines)
            snap.exit_code = self.exit_code
            snap.killed_by_signal = self.killed_by_signal
            return snap


def parse_log(path):
    """Offline entry point: feed a whole existing log file through the same
    incremental parser used during a live run."""
    result = ScanResult()
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            result.feed_line(i + 1, line)
    return result


def parse_ignore_ranges(spec):
    ranges = []
    if not spec:
        return ranges
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, hi = part.split("-")
        ranges.append((int(lo, 16), int(hi, 16)))
    return ranges


def in_ranges(addr, ranges):
    return any(lo <= addr < hi for lo, hi in ranges)


def parse_existing_config(path):
    """Extract already-declared extra_func addrs and code_copy runtime
    ranges from an existing game.toml so they are not re-proposed. A tiny
    hand-rolled parser (no TOML dependency) — good enough for this file's
    flat [[extra_func]] / [[code_copy]] block shape."""
    extra_funcs = set()
    code_copy_ranges = []
    if not path or not os.path.exists(path):
        return extra_funcs, code_copy_ranges
    text = open(path, "r", errors="replace").read()
    for block_kind, block in re.findall(
        r"\[\[(extra_func|code_copy)\]\]([^\[]*)", text
    ):
        if block_kind == "extra_func":
            m = re.search(r"addr\s*=\s*(0x[0-9A-Fa-f]+)", block)
            if m:
                extra_funcs.add(int(m.group(1), 16))
        else:
            rs = re.search(r"runtime_start\s*=\s*(0x[0-9A-Fa-f]+)", block)
            sz = re.search(r"size\s*=\s*(0x[0-9A-Fa-f]+)", block)
            if rs and sz:
                start = int(rs.group(1), 16)
                code_copy_ranges.append((start, start + int(sz.group(1), 16)))
    return extra_funcs, code_copy_ranges


def load_rom(rom_path):
    with open(rom_path, "rb") as f:
        return f.read()


def rom_bytes_at(rom, addr, length):
    off = addr - CART_BASE
    if off < 0:
        return b""
    return rom[off: off + length]


def analyze_ram_miss(addr, dump_dir, rom):
    """Return (verdict, detail_dict) for one RAM-domain miss address, using
    the live-memory snapshot captured at the moment of that miss."""
    if addr >= EWRAM_BASE and addr < EWRAM_BASE + EWRAM_SIZE:
        base, size, kind = EWRAM_BASE, EWRAM_SIZE, "ewram"
    else:
        base, size, kind = IWRAM_BASE, IWRAM_SIZE, "iwram"
    dump_path = os.path.join(dump_dir, f"{kind}_miss_{addr:08X}.bin")
    if not os.path.exists(dump_path):
        return "no_snapshot", {}
    dump = open(dump_path, "rb").read()
    off_in_region = addr - base
    live = dump[off_in_region:]
    if not live:
        return "no_snapshot", {}
    needle_len = min(32, len(live))
    needle = live[:needle_len]
    if needle == b"\x00" * needle_len:
        # An all-zero prologue can't be searched usefully; try a longer window.
        needle_len = min(256, len(live))
        needle = live[:needle_len]
        if needle == b"\x00" * needle_len:
            return "no_match", {}
    idx = rom.find(needle)
    if idx < 0:
        return "no_match", {}
    matches = []
    start = 0
    while True:
        i = rom.find(needle, start)
        if i < 0 or len(matches) >= 8:
            break
        matches.append(CART_BASE + i)
        start = i + 1
    src = matches[0]
    rom_bytes = rom_bytes_at(rom, src, len(live))
    mismatch = None
    for i in range(min(len(live), len(rom_bytes))):
        if live[i] != rom_bytes[i]:
            mismatch = i
            break
    prefix_len = mismatch if mismatch is not None else min(len(live), len(rom_bytes))
    return "match", {
        "source": src,
        "prefix_len": prefix_len,
        "other_matches": matches[1:],
        "region_base": base,
        "region_size": size,
    }


def format_status_header(result, still_running):
    """The human-readable report, as '#' comment lines so it can live at the
    top of the same TOML proposal file — the one file you need if the
    terminal is gone."""
    lines = []
    lines.append("# " + "=" * 70)
    lines.append("# coverage_scan.py — live status (updated periodically while")
    lines.append("# the game runs; this is not necessarily the final state)")
    lines.append("# " + "=" * 70)

    if still_running:
        lines.append("# Game status: still running.")
    elif result.killed_by_signal:
        sig_name = (signal.Signals(result.killed_by_signal).name
                    if hasattr(signal, "Signals") else str(result.killed_by_signal))
        lines.append(f"# *** GAME PROCESS KILLED BY SIGNAL "
                      f"{result.killed_by_signal} ({sig_name}) ***")
    elif result.exit_code not in (0, None):
        lines.append(f"# *** GAME PROCESS EXITED WITH NONZERO CODE "
                      f"{result.exit_code} ***")
    else:
        lines.append("# Game status: exited normally.")

    if result.crash_lines:
        lines.append(f"#")
        lines.append(f"# {len(result.crash_lines)} CRASH-LOOKING LOG EVENT(S) "
                      "— most recent first:")
        for lineno, ctx in result.crash_lines[-3:][::-1]:
            lines.append(f"#   --- log line {lineno} ---")
            for cl in ctx.rstrip().splitlines():
                lines.append(f"#   {cl}")
        if len(result.crash_lines) > 3:
            lines.append(f"#   ... and {len(result.crash_lines) - 3} more; "
                          "see the full log.")

    if result.hang_lines:
        lines.append(f"#")
        lines.append(f"# {len(result.hang_lines)} HANG-WATCHDOG EVENT(S) (game kept "
                      "running but stopped progressing for several seconds —")
        lines.append(f"# not a crash, but likely a real bug). Most recent: "
                      f"line {result.hang_lines[-1][0]}: {result.hang_lines[-1][1]}")

    if result.warning_lines:
        lines.append(f"#")
        lines.append(f"# {len(result.warning_lines)} other warning(s) (e.g. an IRQ "
                      "handler abandoned after its dispatch budget) — see the log.")

    total = len(result.misses)
    healed = sum(1 for m in result.misses.values() if m.healed)
    lines.append(f"#")
    lines.append(f"# {total} distinct self-heal dispatch miss(es) so far "
                  f"({healed} healed to native).")
    lines.append("")
    return lines


def format_proposal(result, rom, dump_dir, existing_extra_funcs,
                     existing_code_copy, ignore_ranges, still_running=False):
    lines = format_status_header(result, still_running)
    lines.append("# coverage_scan.py proposal — AUTO-GENERATED, HUMAN REVIEW")
    lines.append("# REQUIRED before merging into game.toml.")
    lines.append("# Never auto-write game.toml (PRINCIPLES.md).")
    lines.append("#")
    lines.append("# BIOS PCs (< 0x4000) belong in bios/gba_bios.toml, not here.")
    lines.append("")

    bios_addrs = sorted(a for a in result.misses if a < BIOS_END)
    cart_addrs = sorted(a for a in result.misses
                         if a >= CART_BASE and a not in existing_extra_funcs
                         and not in_ranges(a, ignore_ranges))
    ram_addrs = sorted(a for a in result.misses
                        if EWRAM_BASE <= a < EWRAM_BASE + EWRAM_SIZE
                        or IWRAM_BASE <= a < IWRAM_BASE + IWRAM_SIZE)
    ram_addrs = [a for a in ram_addrs
                 if not in_ranges(a, ignore_ranges)
                 and a not in existing_extra_funcs
                 and not in_ranges(a, existing_code_copy)]

    if bios_addrs:
        lines.append(f"# {len(bios_addrs)} BIOS-domain miss(es) seen — "
                      "add these to bios/gba_bios.toml instead, not here:")
        for a in bios_addrs:
            info = result.misses[a]
            lines.append(f"#   0x{a:08X} ({info.mode or '?'})"
                          f"{' healed' if info.healed else ''}")
        lines.append("")

    if cart_addrs:
        lines.append(f"# {len(cart_addrs)} new cart-domain (ROM) miss(es), "
                      "not already declared in the given game.toml.")
        lines.append("# ROM content is immutable, so these are always safe to")
        lines.append("# seed regardless of top_level status — but a tight, dense")
        lines.append("# cluster of top_level addresses close together is the")
        lines.append("# signature of a coroutine/task-resume trampoline (see")
        lines.append("# game.toml's existing notes on that pattern): those are")
        lines.append("# individually correct to add, but unenumerable in full —")
        lines.append("# use --ignore-ranges once you recognize the pattern rather")
        lines.append("# than chasing every address by hand each run.")
        lines.append("")
        for a in cart_addrs:
            info = result.misses[a]
            flags = []
            if info.top_level:
                flags.append("top_level")
            if info.healed:
                flags.append("healed_native")
            flag_str = ", ".join(flags) if flags else "ordinary call flow"
            lines.append("[[extra_func]]")
            lines.append(f"addr = 0x{a:08X}")
            lines.append(f'mode = "{info.mode or "thumb"}"')
            lines.append(f'note = "proposed by coverage_scan.py; {flag_str}"')
            lines.append("")

    if ram_addrs:
        lines.append(f"# {len(ram_addrs)} RAM-domain (IWRAM/EWRAM) miss(es) — "
                      "each byte-diffed against the ROM using the live")
        lines.append("# snapshot captured at the moment of the miss "
                      f"(see {dump_dir}).")
        lines.append("")
        source_groups = {}
        for a in ram_addrs:
            verdict, detail = analyze_ram_miss(a, dump_dir, rom)
            info = result.misses[a]
            if verdict == "no_snapshot":
                lines.append(f"# 0x{a:08X} ({info.mode or '?'}): no snapshot "
                              "captured yet — it will appear once this address "
                              "has been reached and GBARECOMP_MISS_RAM_DUMP_DIR")
                lines.append("# has dumped it (or rerun if the session already ended).")
                lines.append("")
                continue
            if verdict == "no_match":
                lines.append(f"# 0x{a:08X} ({info.mode or '?'}): NO ROM match — "
                              "not statically determinable (likely runtime-"
                              "generated/decompressed content, same category as")
                lines.append("# an EWRAM overlay). Leave dynamic; do NOT add a "
                              "code_copy for this address.")
                lines.append("")
                continue
            src = detail["source"]
            source_groups.setdefault(src, []).append((a, detail))
            is_ewram = EWRAM_BASE <= a < EWRAM_BASE + EWRAM_SIZE
            if is_ewram:
                lines.append("# CAUTION: this is an EWRAM match, not IWRAM. IWRAM")
                lines.append("# code_copy regions are usually populated ONCE at boot")
                lines.append("# (crt0-style) and stay fixed for the whole session.")
                lines.append("# EWRAM is far more often reused for DIFFERENT content")
                lines.append("# across game states (a different overlay/level/room),")
                lines.append("# so a byte match observed in THIS run is not strong")
                lines.append("# evidence it holds in every state. Confirm this address")
                lines.append("# is populated the same way regardless of game state")
                lines.append("# before trusting this as a fixed code_copy — when in")
                lines.append("# doubt, leave it dynamic (self-healing handles it fine).")
            lines.append(f"[[code_copy]]")
            lines.append(f"runtime_start = 0x{a:08X}")
            lines.append(f"source_start  = 0x{src:08X}")
            lines.append(f"size          = 0x{detail['prefix_len']:08X}")
            lines.append(f'note          = "proposed by coverage_scan.py; '
                          f'byte-matched ROM prefix of 0x{detail["prefix_len"]:X} '
                          f'bytes"')
            if detail["other_matches"]:
                lines.append(f'# NOTE: this needle ALSO matches ROM at: '
                              + ", ".join(f"0x{m:08X}" for m in detail["other_matches"])
                              + " — verify this is really the intended source "
                                "before merging.")
            lines.append("")
            lines.append("[[extra_func]]")
            lines.append(f"addr = 0x{a:08X}")
            lines.append(f'mode = "{info.mode or "thumb"}"')
            lines.append(f'note = "proposed by coverage_scan.py; entry point into '
                          f'the code_copy above"')
            lines.append("")

        for src, entries in source_groups.items():
            if len(entries) > 1:
                dests = ", ".join(f"0x{a:08X}" for a, _ in entries)
                lines.append(f"# WARNING: {len(entries)} different destinations "
                              f"({dests}) all matched the SAME ROM source "
                              f"(0x{src:08X}). This is the signature of a")
                lines.append("# per-instance template copy (e.g. the task "
                              "scheduler handing each task its own stub) — more")
                lines.append("# destinations can appear at yet other addresses "
                              "later. Consider leaving these dynamic rather than")
                lines.append("# hardcoding a fixed set of code_copy entries.")
                lines.append("")

    if not (cart_addrs or ram_addrs or bios_addrs):
        lines.append("# No new misses to propose — either the run hit nothing "
                      "outside game.toml's existing coverage, or nothing new")
        lines.append("# was reached this session (yet).")

    return "\n".join(lines) + "\n"


def atomic_write(path, text):
    """Write-then-rename so a reader never sees a half-written file."""
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".coverage_scan_", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


class ProposalWriter:
    """Owns the periodic 'write proposals.toml to disk' job. Runs on a
    background thread while the game is up; call write_now() for an
    immediate write (used for the final write after the process exits, and
    from the periodic loop itself)."""

    def __init__(self, args, result, rom, dump_dir, existing_extra_funcs,
                 existing_code_copy, ignore_ranges):
        self.args = args
        self.result = result
        self.rom = rom
        self.dump_dir = dump_dir
        self.existing_extra_funcs = existing_extra_funcs
        self.existing_code_copy = existing_code_copy
        self.ignore_ranges = ignore_ranges
        self._stop = threading.Event()
        self._thread = None

    def write_now(self, still_running):
        snap = self.result.snapshot()
        proposal = format_proposal(
            snap, self.rom, self.dump_dir, self.existing_extra_funcs,
            self.existing_code_copy, self.ignore_ranges,
            still_running=still_running,
        )
        atomic_write(self.args.out, proposal)

    def _loop(self):
        while not self._stop.wait(self.args.write_interval):
            try:
                self.write_now(still_running=True)
            except Exception as e:
                # Never let a formatting hiccup kill the periodic writer —
                # the next tick (or the final write) will try again.
                print(f"[coverage_scan] periodic write failed: {e}", file=sys.stderr)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.args.write_interval + 2)


def run_game(args, dump_dir, log_path, result, writer):
    env = dict(os.environ)
    env["GBARECOMP_SELFHEAL_VERBOSE"] = "1"
    env["GBARECOMP_MISS_RAM_DUMP_DIR"] = dump_dir

    cmd = [args.exe, "--bios", args.bios, "--rom", args.rom]
    if args.config:
        cmd += ["--config", args.config]
    if args.frames is not None:
        cmd += ["--no-window", "--frames", str(args.frames),
                "--dump-bmp", os.path.join(dump_dir, "last_frame.bmp")]
        print(f"Running headless for {args.frames} frames...")
    else:
        print("Launching windowed — play the game, then quit normally "
              "(or let it crash, or just close everything) to get the "
              f"report. {args.out} is updated every "
              f"{args.write_interval:.0f}s while it runs.")

    writer.start()
    proc_holder = {}

    # If THIS script gets killed directly (not via a terminal hangup that
    # signals the whole foreground process group, which the game subprocess
    # normally shares membership in and so already dies from) rather than
    # the terminal closing around both of us, the game subprocess would
    # otherwise be reparented and keep running orphaned in the background.
    # Make sure it always gets a termination signal too.
    def _cleanup_and_reraise(signum, frame):
        p = proc_holder.get("proc")
        if p and p.poll() is None:
            p.terminate()
        raise SystemExit(128 + signum)

    old_handlers = {}
    for sig_name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            old_handlers[sig] = signal.signal(sig, _cleanup_and_reraise)

    try:
        with open(log_path, "w") as log_f:
            proc = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            proc_holder["proc"] = proc
            lineno = 0
            try:
                for line in proc.stdout:
                    lineno += 1
                    sys.stdout.write(line)
                    log_f.write(line)
                    result.feed_line(lineno, line)
            except KeyboardInterrupt:
                proc.terminate()
            deadline = time.time() + args.timeout if args.timeout else None
            while proc.poll() is None:
                if deadline and time.time() > deadline:
                    print(f"\n[coverage_scan] timeout ({args.timeout}s) — "
                          f"terminating the game.")
                    proc.terminate()
                    break
                time.sleep(0.05)
            proc.wait()
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        writer.stop()

    exit_code = proc.returncode
    killed_by_signal = -exit_code if exit_code is not None and exit_code < 0 else 0
    result.exit_code = exit_code
    result.killed_by_signal = killed_by_signal
    return exit_code, killed_by_signal


def print_console_summary(result, exit_code, killed_by_signal, out_path):
    print("\n" + "=" * 72)
    print("coverage_scan.py — final summary")
    print("=" * 72)
    if killed_by_signal:
        sig_name = signal.Signals(killed_by_signal).name if hasattr(signal, "Signals") else str(killed_by_signal)
        print(f"\n*** PROCESS KILLED BY SIGNAL {killed_by_signal} ({sig_name}) ***")
    elif exit_code not in (0, None):
        print(f"\n*** PROCESS EXITED WITH NONZERO CODE {exit_code} ***")
    else:
        print("\nProcess exited normally.")
    total = len(result.misses)
    healed = sum(1 for m in result.misses.values() if m.healed)
    print(f"{total} distinct self-heal dispatch miss(es) "
          f"({healed} healed to native).")
    if result.crash_lines:
        print(f"{len(result.crash_lines)} crash-looking log event(s) — "
              f"see {out_path} or the full log for details.")
    print(f"\nFull report + proposal: {out_path} (kept up to date throughout "
          "the run, not just at exit).")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True, help="game executable")
    ap.add_argument("--bios", required=True)
    ap.add_argument("--rom", required=True)
    ap.add_argument("--config", help="existing game.toml, to skip already-declared addresses")
    ap.add_argument("--frames", type=int, help="headless: run exactly N frames and exit")
    ap.add_argument("--dump-dir", help="dir for per-address RAM snapshots (default: temp dir, kept)")
    ap.add_argument("--out", default="coverage_scan_proposals.toml")
    ap.add_argument("--log", default="coverage_scan.log")
    ap.add_argument("--write-interval", type=float, default=5.0,
                     help="seconds between proposal-file rewrites while the game runs (default: 5)")
    ap.add_argument("--ignore-ranges", default="",
                     help="0xSTART-0xEND,0xSTART-0xEND,... cart-domain ranges to "
                          "exclude from the proposal (e.g. a known coroutine-"
                          "resume neighborhood)")
    ap.add_argument("--timeout", type=float, default=0,
                     help="seconds before force-terminating a windowed run (0 = no timeout)")
    args = ap.parse_args()

    dump_dir = args.dump_dir or tempfile.mkdtemp(prefix="coverage_scan_ram_")
    os.makedirs(dump_dir, exist_ok=True)

    rom = load_rom(args.rom)
    existing_extra_funcs, existing_code_copy = parse_existing_config(args.config)
    ignore_ranges = parse_ignore_ranges(args.ignore_ranges)

    result = ScanResult()
    writer = ProposalWriter(args, result, rom, dump_dir, existing_extra_funcs,
                             existing_code_copy, ignore_ranges)
    # An immediate first write so --out exists right away, even if the game
    # is slow to produce its first miss (or never does).
    writer.write_now(still_running=True)

    exit_code, killed_by_signal = run_game(args, dump_dir, args.log, result, writer)

    # Final write reflects the true end state (exit code / signal included).
    writer.write_now(still_running=False)

    print_console_summary(result, exit_code, killed_by_signal, args.out)
    print(f"RAM snapshots kept in {dump_dir}")
    print(f"Full log kept in {args.log}")


if __name__ == "__main__":
    main()
