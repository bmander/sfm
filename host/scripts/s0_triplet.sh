#!/bin/bash
# The triplet gate (streaming whole-scene design, follow-up f2): EuRoC V1_01 full and the taped
# desk (phone2 174437 with its tape picks) at SFM_BACKEND_FRAMES = 2, 4 and 6, then the median
# and worst of each figure over the three. A stage passes if, for RMSE, |scale error| and gravity
# (and the desk's |scale error|), its median is within 10% of the baseline median and its worst
# within 10% of the baseline worst, with 0 lost frames in every V1_01 run.
#
#   host/scripts/s0_triplet.sh BIN OUTDIR [JOBS]
#     BIN     an sfm_host binary
#     OUTDIR  logs, outputs and triplet.txt (the summary) go here
#     JOBS    runs at a time (default 1; the six runs are independent)
#   host/scripts/s0_triplet.sh --summary OUTDIR    re-print the summary from existing logs
#
# Datasets: SFM_DATASETS (default: .deps/datasets of this checkout, or of the main checkout when
# this is a worktree without one), picks from the host's
# measurements directory next to this script.
set -u
here=$(cd "$(dirname "$0")" && pwd)
picks=$here/../measurements/phone2-174437.txt
data=${SFM_DATASETS:-$here/../../.deps/datasets}
if [ -z "${SFM_DATASETS:-}" ] && [ ! -d "$data" ]; then  # a worktree: the main checkout's
  common=$(git -C "$here" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)
  [ -n "$common" ] && data=$(dirname "$common")/.deps/datasets
fi

summary() {
  python3 -I - "$1" <<'EOF'
import os, re, statistics, sys
out = sys.argv[1]
def grab(path, pat, conv=float, last=True):
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None
    m = re.findall(pat, txt)
    if not m:
        return None
    v = m[-1] if last else m[0]
    return conv(v) if not isinstance(v, tuple) else tuple(conv(x) for x in v)
rows = []
lines = []
for d in (2, 4, 6):
    e = os.path.join(out, "v101_d%d.log" % d)
    sim = grab(e, r"after similarity alignment .*?trajectory RMSE ([0-9.]+) mm")
    met = grab(e, r"metric: scale error ([-+0-9.]+)%, gravity error ([0-9.]+) deg, rigid-only trajectory RMSE ([0-9.]+) mm")
    lost = grab(e, r"lost frames (\d+) of \d+", int)
    k = os.path.join(out, "desk_d%d.log" % d)
    desk = grab(k, r"scale error of this map, weighted over its .*? lengths: ([-+0-9.]+)%")
    dlost = grab(k, r"lost frames (\d+) of \d+", int)
    worst = grab(k, r"MEASURE (?:PASS|FAIL)[^\n]*", str)
    try:
        passes = re.findall(r"SCALE ERROR ([-+0-9.]+)%", open(k, errors="replace").read())
    except OSError:
        passes = []
    for path in (e, k):
        try:
            t = open(path, errors="replace").read()
            if "terminating" in t or "Abort" in t:
                lines.append("CRASH in %s: %s" % (os.path.basename(path),
                             re.findall(r"terminating[^\n]*", t)[-1][:200] if "terminating" in t else "abort"))
        except OSError:
            pass
    rows.append(dict(d=d, rigid=met[2] if met else None, sim=sim, scale=met[0] if met else None,
                     grav=met[1] if met else None, lost=lost, desk=desk, dlost=dlost))
    lines.append("delay %d: V1_01 rigid RMSE %s mm (similarity %s), scale %s%%, gravity %s deg, lost %s | desk 174437 "
                 "scale %s%% (per pass %s), lost %s" % (d, rows[-1]["rigid"], sim, rows[-1]["scale"], rows[-1]["grav"], lost,
                                                       desk, "/".join(passes) or "-", dlost))
def stat(key, f=lambda x: x):
    v = [f(r[key]) for r in rows if r[key] is not None]
    if len(v) < 3:
        return "incomplete (%d of 3)" % len(v)
    return "median %.2f, worst %.2f" % (statistics.median(v), max(v))
lines.append("V1_01 rigid-only RMSE mm: " + stat("rigid"))
lines.append("V1_01 similarity RMSE mm: " + stat("sim"))
lines.append("V1_01 |scale error| %: " + stat("scale", abs))
lines.append("V1_01 gravity deg: " + stat("grav"))
lines.append("V1_01 lost frames: " + ", ".join(str(r["lost"]) for r in rows))
lines.append("desk 174437 |scale error| %: " + stat("desk", abs))
lines.append("desk lost frames: " + ", ".join(str(r["dlost"]) for r in rows))
text = "\n".join(lines)
print(text)
open(os.path.join(out, "triplet.txt"), "w").write(text + "\n")
EOF
}

if [ "${1:-}" = "--summary" ]; then
  summary "$2"
  exit 0
fi
bin=$1
out=$2
jobs=${3:-1}
for d in "$data/V1_01_easy" "$data/phone2/174437"; do
  [ -d "$d" ] || { echo "no dataset at $d (set SFM_DATASETS)" >&2; exit 2; }
done
mkdir -p "$out"
cmds=()
for d in 2 4 6; do
  cmds+=("cd '$out' && SFM_BACKEND_FRAMES=$d '$bin' euroc '$data/V1_01_easy' --out v101_d$d > v101_d$d.log 2>&1")
  cmds+=("cd '$out' && SFM_BACKEND_FRAMES=$d '$bin' measure '$data/phone2/174437' '$picks' --max-err 3 > desk_d$d.log 2>&1")
done
printf '%s\0' "${cmds[@]}" | xargs -0 -n 1 -P "$jobs" bash -c
{ echo "binary $bin"; echo "script at commit $(git -C "$here" rev-parse --short HEAD 2>/dev/null) (the binary may be another build)"; date; uptime; } > "$out/triplet_meta.txt"
summary "$out"
