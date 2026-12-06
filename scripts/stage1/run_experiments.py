# -*- coding: utf-8 -*-
"""Unified entry point for the six stage1 experiment groups: one command performs "fit -> report -> derive".

Corresponding manuscript sections
  synth        §3.1 structural expression, predictive accuracy, and discriminative structures (Table tab:A:synth, Figure fig:synth_results)
  alpha        §3.2 selection of the joint calibration target (Table tab:A:alpha)
  synth_hole   §3.1 discriminative structures (Figure fig:B:hole)
  dem_windows  §3.3 spatialized interpolation with sparse and dense conditioning points (Table tab:sparse_map, Figure fig:spatial)
  dem_size     §3.4 joint determination of sample size and comparison model capacity (Table tab:sparse_n, all values for nine levels)
  dem_morph    §3.5 supplementary comparison under morphological and short-range roughness conditions (Table tab:dem_morph)

Supporting arguments
  All printed numbers for the eight models and two calibration targets come from the same experiment chain; each group needs
  only one command, with no manual sequencing of "fit script -> report script -> derive script".

Data sources
  Input: data/dem_native_windows.npz and the nine synthetic structures from paperlib/synth.py.
  Output: six semantically named directories under STAGE1_OUT (default outputs/stage1),
          with per-field CSV/JSON files and summary tables written directly to the corresponding group; this is the sole source of truth for the printed numbers.
          The run log is STAGE1_OUT/_run_experiments_log.txt, written in real time.

Usage
  python scripts/stage1/run_experiments.py --list
  python scripts/stage1/run_experiments.py --group dem_windows --stage fit
  python scripts/stage1/run_experiments.py --all --stage report

Prerequisites and cost
  --stage fit requires JAX and the DEM data, takes hours for the full run, and is non-idempotent; routine number verification uses
  --stage report (reads only the group CSVs, completing in seconds) or `python reproduce.py` directly.
  The output directory can be set with the STAGE1_OUT environment variable and defaults to outputs/stage1.
  Model-level progress from each step is relayed to the console in real time; if output is silent for more than STAGE1_HEARTBEAT seconds
  (default 30), a notice is emitted automatically. STAGE1_QUIET=1 turns off progress output.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import stage_progress as progress

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


@dataclass(frozen=True)
class Step:
    """One step in the experiment chain: which stage it belongs to, which script it runs, and which long-form table it produces."""
    stage: str          # fit | report | derive
    script: str         # file name under scripts/stage1/
    args: tuple         # command-line arguments
    product: str        # main product of this step (for --list and log reading)


# One complete experiment chain per group. Summaries for synth_hole / dem_morph are produced by the derive script:
# it filters the long-form tables from synth / dem_windows, repeats no fitting, and writes no separate same-named summary
# (to avoid overwriting report_rest's output).
PLAN = {
    'synth': (
        Step('fit', 'fit_rest.py', ('--group', 'synth'), 'raw_all.csv'),
        Step('report', 'report_rest.py', ('--group', 'synth'), 'stage1_summary.md'),
    ),
    'alpha': (
        Step('fit', 'fit_rest.py', ('--group', 'alpha'), 'raw_alpha.csv'),
        Step('report', 'report_rest.py', ('--group', 'alpha'), 'stage1_summary.md'),
    ),
    'synth_hole': (
        Step('fit', 'fit_rest.py', ('--group', 'synth_hole'), 'per-field raw_*.csv'),
        Step('derive', 'derive_tables.py', (), 'raw_hole.csv / stage1_summary.md'),
    ),
    'dem_windows': (
        Step('fit', 'fit_rest.py', ('--group', 'dem_windows'), 'raw_all.csv'),
        Step('report', 'report_rest.py', ('--group', 'dem_windows'),
             'stage1_summary.md'),
    ),
    'dem_size': (
        Step('fit', 'fit_dem_size.py', (), 'raw_<site>_n<n>.csv'),
        Step('report', 'report_dem_size.py', (), 'raw_size.csv / stage1_summary.md'),
    ),
    'dem_morph': (
        Step('fit', 'fit_rest.py', ('--group', 'dem_morph'), 'per-field raw_*.csv'),
        Step('derive', 'derive_tables.py', (), 'raw_morph.csv / stage1_summary.md'),
    ),
}
ORDER = tuple(PLAN)
STAGE_LABEL = {'fit': 'fit', 'report': 'report', 'derive': 'derive'}


def select_steps(groups, stage):
    steps = []
    for group in groups:
        for step in PLAN[group]:
            if stage not in ('all', step.stage):
                continue
            steps.append((group, step))
    # The derive script generates both synth_hole and dem_morph tables in one run; when multiple groups are requested, keep only the last one.
    if len(groups) > 1:
        derived = [i for i, (_, st) in enumerate(steps) if st.stage == 'derive']
        for i in reversed(derived[:-1]):
            del steps[i]
    return steps


def stream_process(cmd, env, log):
    """Relay subprocess output line by line while writing to the overall log in real time.

    Child processes use -u to disable stdout buffering and emit UTF-8; therefore every start and every model completion
    appears immediately in the console rather than being flushed all at once when the step ends.
    """
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace',
                            bufsize=1)
    n_lines = 0
    interrupted = False
    try:
        for line in proc.stdout:
            n_lines += 1
            progress.relay(line)
            log.write(line if line.endswith('\n') else line + '\n')
            log.flush()
    except KeyboardInterrupt:
        interrupted = True
        progress.emit('Received Ctrl+C; terminating the current sub-step ...')
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    if proc.stdout is not None:
        proc.stdout.close()
    return proc.wait(), time.time() - t0, n_lines, interrupted


def run(steps):
    env = dict(os.environ)
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    # Child scripts no longer start their own heartbeats; this entry point handles them uniformly to avoid duplicate notices.
    env['STAGE1_RUNNER'] = '1'
    out = env.get('STAGE1_OUT', os.path.join(ROOT, 'outputs', 'stage1'))
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, '_run_experiments_log.txt')
    # Indexing step: each script writes directly into the six group subdirectories; here we only rebuild the hash index.
    # It is rebuilt regardless of which group is run, so the bundled index stays up to date.
    archive_step = Step('derive', 'stage1_archive.py', (),
                        'INDEX.json/md (generated from the six groups of source-of-truth data)')
    all_steps = list(steps) + [('archive', archive_step)]
    total = len(all_steps)
    counts = {name: sum(1 for _, st in all_steps if st.stage == name)
              for name in ('fit', 'report', 'derive')}
    records = []

    progress.start_heartbeat('Preparing experiment chain')
    progress.emit('%d steps to run: fit %d / report %d / derive %d (including the final index step)'
                  % (total, counts['fit'], counts['report'], counts['derive']))
    progress.emit('Output directory STAGE1_OUT = %s' % out)
    progress.emit('Live log = %s' % log_path)
    progress.emit('The fit stage takes hours; each start/model completion prints a line, '
                  'and a notice is emitted automatically after %g seconds of silence. Ctrl+C can interrupt.'
                  % progress.HEARTBEAT_IDLE)

    with open(log_path, 'w', encoding='utf-8') as log:
        for i, (group, step) in enumerate(all_steps, 1):
            cmd = [sys.executable, '-u',
                   os.path.join(HERE, step.script)] + list(step.args)
            tag = progress.task_label(i, total)
            sec_label = group
            head = '%s %s %s  %s %s' % (
                tag, sec_label, STAGE_LABEL[step.stage], step.script,
                ' '.join(step.args))
            progress.set_context('%s %s %s · %s'
                                 % (tag, sec_label, STAGE_LABEL[step.stage],
                                    step.script))
            progress.emit(head)
            log.write(head + '\n')
            log.flush()
            rc, elapsed, n_lines, interrupted = stream_process(cmd, env, log)
            records.append((group, step, rc, elapsed))
            progress.emit('%s complete: rc=%d, elapsed %s, %d output lines -> %s%s'
                          % (tag, rc, progress.duration(elapsed), n_lines,
                             step.product,
                             progress.eta_line(i, total,
                                               sum(r[3] for r in records))))
            log.write('step %d done: rc=%d elapsed=%.1fs lines=%d\n'
                      % (i, rc, elapsed, n_lines))
            log.flush()
            if interrupted or rc != 0:
                progress.emit('Aborted: %d subsequent steps were not run. Log: %s'
                              % (total - i, log_path))
                break
        log.write('done: %d steps, %d failed\n'
                  % (len(records), sum(1 for r in records if r[2] != 0)))
    progress.stop_heartbeat()
    return records, log_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--group', choices=ORDER, help='run only one group')
    ap.add_argument('--all', action='store_true', help='run all groups in GROUP order')
    ap.add_argument('--stage', choices=('fit', 'report', 'derive', 'all'),
                    default='all', help='run only one stage (default: full chain)')
    ap.add_argument('--list', action='store_true', help='print the plan and exit')
    a = ap.parse_args()
    groups = ORDER if a.all or not a.group else (a.group,)
    steps = select_steps(groups, a.stage)
    if a.list:
        print('Output directory STAGE1_OUT = %s' %
              os.environ.get('STAGE1_OUT', '(default: outputs/stage1)'))
        print('After each group, stage1_archive.py runs automatically to rebuild INDEX from the six groups of source-of-truth data.')
        print('| group | stage | command | main product |')
        print('|---|---|---|---|')
        for group, step in steps:
            print('| %s | %s | `python scripts/stage1/%s %s` | %s |' %
                  (group, STAGE_LABEL[step.stage], step.script,
                   ' '.join(step.args), step.product))
        return 0
    if not steps:
        print('No matching stage: %s' % a.stage)
        return 2
    records, log_path = run(steps)
    failed = sum(1 for r in records if r[2] != 0)
    complete = (failed == 0 and len(records) == len(steps))
    progress.emit('%s: %d steps, %d succeeded, %d failed, total elapsed %s; log %s'
                  % ('All complete' if complete else 'Run finished',
                     len(records), len(records) - failed, failed,
                     progress.duration(sum(r[3] for r in records)), log_path))
    for group, step, rc, elapsed in records:
        progress.emit('  %-12s %-4s %-24s %6s  rc=%d'
                      % (group, STAGE_LABEL[step.stage], step.script,
                         progress.duration(elapsed), rc))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
