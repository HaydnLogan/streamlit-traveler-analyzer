#!/usr/bin/env python3
"""
run_session.py — run the Unified Traveler Pipeline, then the Recommendations, in one step.

Each step can still be run on its own with its usual command; this script only chains them.

  Both steps:
    python run_session.py -dt "2026-11-15 18:00"

  Pipeline only / Recommendations only:
    python run_session.py -dt "2026-11-15 18:00" --pipeline-only
    python run_session.py -dt "2026-11-12 18:00" --recs-only --bars "my_1m_pipe_MA.csv"

  Anything after "--" is passed to the pipeline unchanged:
    python run_session.py -dt "2026-11-15 18:00" -- --signal-matrix "550_Signal_Matrix.xlsx"
    python run_session.py -dt "2026-11-15 18:00" -- --no-narratives

The pipeline (6.2.10) also writes Narratives_{CID}_{TS}.xlsx (STEP 8d, now before the Signal
Matrix so its NARR_TRIGGER rows read this run's Trigger Watch): 550 Matrix Traveler
Lists + Gasser guests (1-minute pipe MA file, Gasser_IDs.xlsx in CSVs), and adds to
reports/_narratives/narrative_catalog_{ASSET}.json. Keep traveler_narratives.py,
gasser_guests.py and gasser_ids.py next to the pipeline.
To fill that catalog from older Matched reports once:  python backfill_narratives.py --since 2026-10-01

Last step: gasser_id_labeler.py puts the short IDs in front of the Gasser names (e_2_16* Sentra
Stan Netti) on the visible sheets of the Reporter, the Recommendations and the Signal Matrix
workbooks. --no-ids skips it. With --recs-only the Reporter's IDs are taken off first, so
reporter_views reads plain names, then put back.

Defaults match your usual command:
  -m "Meas 4_8 all.xlsx" --lookback 27 --assets NQ --reports matched sequence --reporter-frames --no-verify

Folders (Nov 2026): feeds, the measurement file and the matrix workbooks are read from
2026 app/CSVs; reports go to 2026 app/reports — when those folders exist, otherwise the
current folder. --dir / --output-dir change them.
"""
import argparse
import glob
import os
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
APP = r"C:\Users\Haydn\Documents\550\2026 app"


def app_folder(sub):
    p = os.path.join(APP, sub)
    return p if os.path.isdir(p) else "."


def find_measurement(name, csv_dir):
    """As typed (absolute or relative to here / the current folder), else in the CSVs folder.
    Not found → passed on as typed; the pipeline (6.2.7) also matches .xlsm / .xls and
    different case, and lists every folder it searched."""
    for p in (name, os.path.join(os.getcwd(), name), os.path.join(HERE, name), os.path.join(csv_dir, name),
              os.path.join(csv_dir, os.path.basename(name))):
        if os.path.exists(p):
            return os.path.abspath(p)
    return name


def label_ids(a, ts, extra=()):
    """Short Gasser IDs on the visible sheets of this run's workbooks (gasser_id_labeler.py)."""
    if a.no_ids:
        return
    tool = os.path.join(HERE, "gasser_id_labeler.py")
    if not os.path.exists(tool):
        print("  ⚠️  gasser_id_labeler.py not next to run_session.py — names left without IDs")
        return
    files = set(extra)
    for pat in (f"Reporter_{a.asset}*_{ts}.xlsx", f"{a.asset}*_Recommendations_{ts}.xlsx", f"{a.asset}*_Signal_Matrix.xlsx"):
        files.update(glob.glob(os.path.join(a.output_dir, pat)))
    files = sorted(f for f in files if f and os.path.exists(f))
    if files:
        ids = os.path.join(a.dir, "Gasser_IDs.xlsx")
        cmd = [sys.executable, tool] + (["--ids", ids] if os.path.exists(ids) else []) + files
        print("\n▶ short Gasser IDs: " + ", ".join(os.path.basename(f) for f in files), flush=True)
        subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser(description="Pipeline + Recommendations for one report time.")
    ap.add_argument("-dt", "--dt", required=True, help='Report time, "YYYY-MM-DD HH:MM"')
    ap.add_argument("-m", "--measurement", default="Meas 4_8 all.xlsx")
    ap.add_argument("--lookback", default="27")
    ap.add_argument("--asset", "--assets", dest="asset", default="NQ",
                    help="NQ, ES or RTY — the only symbol the pipeline runs and checks files for")
    ap.add_argument("--pipeline", default="unified_traveler_pipeline_6_2_11.py")
    ap.add_argument("--dir", "-d", default=app_folder("CSVs"), help="CSVs folder (feeds, measurement, matrices)")
    ap.add_argument("--output-dir", "-o", default=app_folder("reports"),
                    help="Where the pipeline writes and Recommendations reads")
    ap.add_argument("--daily-goal", default="60")
    ap.add_argument("--bars", default=None, help="1-minute Gasser CSV → outcome columns (past sessions only)")
    ap.add_argument("--reporter", default=None, help="Use this Reporter file instead of finding it by date")
    ap.add_argument("--no-ids", action="store_true", help="leave the Gasser names without their short IDs")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--pipeline-only", action="store_true")
    g.add_argument("--recs-only", action="store_true")
    a, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    ts = datetime.strptime(a.dt.strip(), "%Y-%m-%d %H:%M").strftime("%Y%m%d_%H%M")
    print(f"run_session 6.2.11 · {a.asset} only · pipeline {a.pipeline} · CSVs {os.path.abspath(a.dir)}")
    py = sys.executable

    # ---- step 1: pipeline (Matched → Reporter → Signal Matrix with the Recommendations tab)
    if not a.recs_only:
        # the Signal Matrix workbook is rewritten each run: hand the engine plain names
        old = glob.glob(os.path.join(a.output_dir, f"{a.asset}*_Signal_Matrix.xlsx"))
        if old and not a.no_ids and os.path.exists(os.path.join(HERE, "gasser_id_labeler.py")):
            subprocess.call([py, os.path.join(HERE, "gasser_id_labeler.py"), "--undo"] + old)
        meas = find_measurement(a.measurement, a.dir)
        os.makedirs(a.output_dir, exist_ok=True)
        cmd = [py, os.path.join(HERE, a.pipeline), "-m", meas, "-dt", a.dt,
               "--lookback", a.lookback, "--assets", a.asset, "--reports", "matched", "sequence",
               "--reporter-frames", "--dir", a.dir, "--output-dir", a.output_dir, "--no-verify"] + extra
        print("\n▶ " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            sys.exit(f"Pipeline stopped with code {rc}; Recommendations not run.")
        if a.pipeline_only:
            label_ids(a, ts)
            return

    # ---- step 2: Recommendations workbook
    rep = a.reporter
    if not rep:
        hits = sorted(glob.glob(os.path.join(a.output_dir, f"Reporter_{a.asset}*_{ts}.xlsx")), key=os.path.getmtime)
        if not hits:
            sys.exit(f"No Reporter_{a.asset}*_{ts}.xlsx in {os.path.abspath(a.output_dir)} — "
                     "run the pipeline first or pass --reporter.")
        rep = hits[-1]
    cid = os.path.basename(rep).split("_")[1]           # e.g. NQZ (changes to NQH after the roll)
    out = os.path.join(a.output_dir, f"{cid}_Recommendations_{ts}.xlsx")
    if a.recs_only and not a.no_ids:         # reporter_views reads plain names
        subprocess.call([py, os.path.join(HERE, "gasser_id_labeler.py"), "--undo", rep])
    cmd = [py, os.path.join(HERE, "reporter_views.py"), "--reporter", rep, "--out", out, "--daily-goal", a.daily_goal]
    if a.bars:
        cmd += ["--bars", a.bars]
    print("\n▶ " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(f"Recommendations stopped with code {rc}.")
    label_ids(a, ts, extra=[rep, out])
    print(f"\n✅ Done: {out}")


if __name__ == "__main__":
    main()
