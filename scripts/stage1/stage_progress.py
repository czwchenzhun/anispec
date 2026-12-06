# -*- coding: utf-8 -*-
"""Console progress output for the §3.1-§3.5 experiment scripts: keeping hour-scale fitting visible while it runs.

Corresponding manuscript sections
  Produces no paper numbers; it serves the observability of the reproduction chain described in docs/REPRODUCE_GUIDE.md,
  accompanying the §3.1-§3.5 fitting scripts and the unified entry point run_experiments.py.

Supporting arguments
  Long optimizations should not appear as a silent console; the runner must be able to distinguish "still computing" from "process unresponsive".

Data sources
  None. Reads only the environment variables STAGE1_QUIET (disable console progress), STAGE1_HEARTBEAT
  (seconds of silence before a notice, default 30), and STAGE1_RUNNER (set by the unified entry point to indicate that
  heartbeats are handled by the outer layer and child processes should not start their own). Output is written to no data file.

Usage
  Imported by the fitting scripts under scripts/stage1/ and by run_experiments.py; not executed standalone.

Prerequisites and cost
  Depends only on the standard library; every line is written to stdout and flushed immediately, so overhead is negligible.
"""
from __future__ import annotations

import os
import sys
import threading
import time

QUIET = os.environ.get('STAGE1_QUIET') == '1'
HEARTBEAT_IDLE = max(5.0, float(os.environ.get('STAGE1_HEARTBEAT', '30')))
CHECK_EVERY = 5.0

_lock = threading.Lock()
_last_output = time.time()
_context = 'experiment'
_started_at = time.time()
_stop_event = threading.Event()
_thread = None


def stamp():
    """Current clock time for a unified log prefix across scripts."""
    return time.strftime('%H:%M:%S')


def duration(seconds):
    """Format seconds as a human-readable duration so logs do not show numbers like 4231.7s."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return '%.1fs' % seconds
    if seconds < 3600:
        return '%dm%02ds' % (int(seconds) // 60, int(seconds) % 60)
    return '%dh%02dm' % (int(seconds) // 3600, (int(seconds) % 3600) // 60)


# When the console is redirected to a non-UTF-8 pipe, replace typographic symbols with equivalent ASCII to avoid question marks.
_ASCII_FALLBACK = str.maketrans({
    '§': 'S', '′': "'", '→': '->', '←': '<-', '≤': '<=', '≥': '>=',
    '×': 'x', '–': '-', '—': '-', '·': '.', '…': '...',
})


def _write(text):
    """Write one line to the console, compatible with non-UTF-8 Windows console encodings."""
    try:
        sys.stdout.write(text + '\n')
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
        safe = text.translate(_ASCII_FALLBACK)
        sys.stdout.write(safe.encode(encoding, 'replace').decode(encoding,
                                                                 'replace')
                         + '\n')
    sys.stdout.flush()


def touch():
    """Record that output just occurred, so the heartbeat can detect silence."""
    global _last_output
    with _lock:
        _last_output = time.time()


def set_context(text):
    """Set the current action shown in the heartbeat, e.g. "§3.1 fitting · S3_cross · Mats PSO"."""
    global _context
    with _lock:
        _context = str(text)


def reset_timer():
    """Start a new overall timer."""
    global _started_at
    with _lock:
        _started_at = time.time()
    touch()


def elapsed():
    with _lock:
        return time.time() - _started_at


def emit(text, prefix=''):
    """Emit one timestamped progress line; multi-line text is aligned line by line."""
    touch()
    if QUIET:
        return
    lines = str(text).splitlines() or ['']
    for i, line in enumerate(lines):
        head = '[%s] ' % stamp() if i == 0 else ' ' * 11
        _write(head + prefix + line.rstrip())


def relay(line):
    """Relay one line of child-process output: keep its own timestamp, do not add another."""
    touch()
    if QUIET:
        return
    text = str(line).rstrip('\r\n')
    if text.startswith('[') and len(text) > 9 and text[9] == ']':
        _write('  ' + text)
    else:
        _write('  | ' + text)


def _heartbeat_loop():
    while not _stop_event.wait(CHECK_EVERY):
        with _lock:
            silent = time.time() - _last_output
            context = _context
        if silent < HEARTBEAT_IDLE:
            continue
        emit('Still running: %s (elapsed %s, silent for %s). Ctrl+C can interrupt.'
             % (context, duration(elapsed()), duration(silent)))


def start_heartbeat(context='experiment'):
    """Emit a notice automatically after a silence threshold. When run by the unified entry point, this is delegated to the outer layer to avoid duplicate heartbeats."""
    global _thread
    set_context(context)
    reset_timer()
    if QUIET or os.environ.get('STAGE1_RUNNER') == '1' or _thread is not None:
        return
    _stop_event.clear()
    _thread = threading.Thread(target=_heartbeat_loop, name='stage-heartbeat',
                               daemon=True)
    _thread.start()


def stop_heartbeat():
    """Stop the heartbeat thread without blocking the main flow."""
    global _thread
    _stop_event.set()
    if _thread is not None:
        _thread.join(timeout=CHECK_EVERY + 1)
        _thread = None


def task_label(index, total):
    """Step-count prefix, e.g. [ 3/14]."""
    width = len(str(total))
    return '[%*d/%d]' % (width, index, total)


def eta_line(done, total, seconds):
    """Estimate remaining time from the average elapsed time of completed tasks."""
    if done <= 0 or done >= total:
        return ''
    remain = seconds / done * (total - done)
    return ', estimated time remaining %s' % duration(remain)
