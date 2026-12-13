#!/usr/bin/env python3
"""The back-end delay diagnostic (S0, D6): what the runs at SFM_BACKEND_FRAMES = 2, 4, 6 did
to the map's scale and level, from their SFM_VIO_DEBUG=1 logs.

    python3 -I host/scripts/s0_delaytable.py LOG_D2 LOG_D4 LOG_D6 [--labels 2,4,6]

Per run: the alignment that made the Metric claim, every map transform (time, reason, its scale
and rotation, the cumulative scaleTotal), and every refinement with its verdict, all timed from
the Metric claim (times are those of the replay's once-a-second status line before each event,
so good to about a second; a map transform is placed by its frame). Then a side-by-side summary: the scale at the claim, the product of
the accepted refinements, and the final scaleTotal, which separates "the runs differ already at
alignment" from "they differ in the refinements they accepted".
"""
import re
import sys

TIME = re.compile(r"^\s+t\s+([0-9.]+) inertial")
INIT = re.compile(r"vio: init kf (\d+)-(\d+) \(([0-9.]+) s\): scale ([0-9.]+) sigma ([0-9.]+)%.*?: (.*?) \[")
REFINE = re.compile(r"vio: refine kf (\d+)-(\d+) \(([0-9.]+) s\): scale ([0-9.]+) sigma ([0-9.]+)% \(halves ([-0-9.]+)%\), "
                    r"gravity moved ([0-9.]+) deg \(sigma ([0-9.]+), halves ([-0-9.]+)\), chi2 ([0-9.]+): (.*) \[")
TRANSFORM = re.compile(r"vio: map transform at kf (\d+) frame (\d+) \(t ([0-9.]+)\): (\w+), s ([0-9.]+), rotation ([0-9.]+) deg, "
                       r"scaleTotal ([0-9.]+)")
WITHDRAW = re.compile(r"vio: Metric withdrawn")
FRAME = re.compile(r"^frame\s+(\d+)\s+t\s+([0-9.]+)\s")


def parse(path):
    t = 0.0
    ev = []
    frames = []  # (frame, replay time) from the per-100-frame lines
    for line in open(path, errors="replace"):
        m = FRAME.match(line)
        if m:
            frames.append((int(m.group(1)), float(m.group(2))))
            continue
        m = TIME.match(line)
        if m:
            t = float(m.group(1))
            continue
        m = INIT.search(line)
        if m and "ACCEPTED" in m.group(6):
            ev.append(dict(kind="init", t=t, kf=(int(m.group(1)), int(m.group(2))), scale=float(m.group(4)),
                           sigma=float(m.group(5))))
            continue
        m = REFINE.search(line)
        if m:
            ev.append(dict(kind="refine", t=t, kf=(int(m.group(1)), int(m.group(2))), scale=float(m.group(4)),
                           sigma=float(m.group(5)), halves=float(m.group(6)), grav=float(m.group(7)),
                           verdict=m.group(11)))
            continue
        m = TRANSFORM.search(line)
        if m:
            ev.append(dict(kind="transform", frame=int(m.group(2)), kf=int(m.group(1)), reason=m.group(4),
                           s=float(m.group(5)), rot=float(m.group(6)), total=float(m.group(7))))
            continue
        if WITHDRAW.search(line):
            ev.append(dict(kind="withdraw", t=t))
    # A transform's own t is on the recording's clock; put it on the replay's by its frame.
    for e in ev:
        if e["kind"] == "transform":
            e["t"] = frameTime(frames, e["frame"])
    return ev


def frameTime(frames, f):
    if len(frames) < 2:
        return 0.0
    for (f0, t0), (f1, t1) in zip(frames, frames[1:]):
        if f <= f1:
            return t0 + (t1 - t0) * (f - f0) / (f1 - f0)
    (f0, t0), (f1, t1) = frames[-2], frames[-1]
    return t1 + (t1 - t0) * (f - f1) / (f1 - f0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    labels = None
    if "--labels" in sys.argv:
        labels = sys.argv[sys.argv.index("--labels") + 1].split(",")
        args = [a for a in args if a != sys.argv[sys.argv.index("--labels") + 1]]
    labels = labels or ["run%d" % i for i in range(len(args))]
    summary = []
    for lab, path in zip(labels, args):
        ev = parse(path)
        tr = [e for e in ev if e["kind"] == "transform"]
        t0 = next((e["t"] for e in tr if e["reason"] == "alignment"), None)
        print("== delay %s (%s): Metric claimed at %s" % (lab, path, "t %.2f s" % t0 if t0 is not None else "never"))
        print("  %7s  %-9s %-12s %8s %7s %8s %8s  %s" % ("t-claim", "event", "keyframes", "scale", "sigma%", "rot deg",
                                                        "total", "verdict"))
        refAcc = 1.0
        nRef = nUsed = 0
        for e in ev:
            rel = e["t"] - t0 if t0 is not None else e["t"]
            if e["kind"] == "transform":
                print("  %7.1f  %-9s kf %-9d %8.4f %7s %8.3f %8.4f  %s" % (rel, "transform", e["kf"], e["s"], "", e["rot"],
                                                                         e["total"], e["reason"]))
                if e["reason"] == "refinement":
                    refAcc *= e["s"]
                    nUsed += 1
            elif e["kind"] == "refine":
                nRef += 1
                print("  %7.1f  %-9s kf %4d-%-4d %8.4f %7.2f %8.2f %8s  %s" % (rel, "refine", e["kf"][0], e["kf"][1],
                                                                             e["scale"], e["sigma"], e["grav"], "",
                                                                             e["verdict"]))
            elif e["kind"] == "init":
                print("  %7.1f  %-9s kf %4d-%-4d %8.4f %7.2f %8s %8s  ACCEPTED" % (rel, "align", e["kf"][0], e["kf"][1],
                                                                                 e["scale"], e["sigma"], "", ""))
            else:
                print("  %7.1f  WITHDRAWN" % rel)
        align = next((e for e in tr if e["reason"] == "alignment"), None)
        summary.append((lab, align["s"] if align else None, refAcc, nRef, nUsed, tr[-1]["total"] if tr else None))
    print("\nsummary: delay | alignment scale (map units -> m) | product of applied refinement scales (n applied of n "
          "solved) | final scaleTotal")
    for lab, a, r, n, u, tot in summary:
        print("  %-4s | %s | %.4f (%d of %d) | %s" % (lab, "%.4f" % a if a else "-", r, u, n, "%.4f" % tot if tot else "-"))


if __name__ == "__main__":
    main()
