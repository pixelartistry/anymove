#!/bin/bash
# One command per move: prompt, clip, joints, fit, GLB, verdict.
#   source anymove_env.sh
#   tools/new_move.sh golem roar "the golem roars and spreads both arms wide, then returns to its standing pose."
#   tools/new_move.sh golem walk "the golem walks on the spot ..." seedance 2      another model, another seed
#   tools/new_move.sh golem roar --clip my_clip.mp4                                use a clip you already have (no cost)
# Shows the price and asks before it spends. The fit runs on the processor (faster than the GPU in our test) and the
# preview renders are skipped. YES=1 answers the price question; PREVIEW=1 also makes anymove's showcase video.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
[ $# -ge 3 ] || { sed -n '2,8p' "$0"; exit 1; }
need_creature "$1"
c=$1; move=$2
[[ $move =~ ^[A-Za-z0-9_]+$ ]] || { echo "the move name may only use letters, numbers and _" >&2; exit 1; }
[ -f "runs/$c/reader.pt" ] || { echo "$c has no trained reader (runs/$c/reader.pt): download it, or train one first" >&2; exit 1; }
if [ ! -f "assets/$c/rigged/rigged.blend" ] || [ ! -f "runs/$c/ref/ref.png" ]; then
  echo "first use of $c: building the rig and the reference picture"; tools/prep.sh "$c"; tools/rig.sh "$c"
fi
if [ "$3" = "--clip" ]; then
  clip=${4:?path to the clip}; take=${move}_own_$(date +%H%M%S)
  [ -f "$clip" ] || { echo "no such file: $clip" >&2; exit 1; }
else
  model=${4:-kling}; seed=${5:-1}; take=${move}_${model}_s$seed; clip=runs/$c/videos/$move/s$seed/$model.mp4
  case $model in kling) usd=0.42;; h3) usd=0.45;; seedance) usd=1.17;; *) echo "model: kling, h3 or seedance" >&2; exit 1;; esac
  if [ -f "$clip" ]; then echo "clip exists already, not paying again: $clip (use another seed for a new try)"
  else
    grep -qE '^COMFY_API_KEY=.+' .env 2>/dev/null || [ -n "${COMFY_API_KEY:-}" ] || { echo "put your Comfy key into .env first (COMFY_API_KEY=)" >&2; exit 1; }
    mkdir -p "prompts/$c"; $PY tools/make_prompt.py "assets/$c" "$3" "prompts/$c/$move.txt" > /dev/null
    if [ "${YES:-0}" != 1 ]; then
      read -r -p "One 5 s clip on $model costs about \$$usd (price of 11 Dec 2026). Send it? [y/N] " a; [[ $a =~ ^[Yy]$ ]] || { echo "nothing sent"; exit 0; }
    fi
    export ANYMOVE_VIDEO_PROVIDER=comfy; tools/film.sh "$c" "$move" "$model" "$seed"
    [ -f "$clip" ] || { echo "no clip came back; see runs/comfy_log.jsonl" >&2; exit 1; }
  fi
fi
out=runs/$c/clips/$take; rig=assets/$c/rigged; mkdir -p "$out"; t=$SECONDS
echo "reading the joints (graphics card)"; $PY -m mocap.detect "$clip" "runs/$c/reader.pt" "runs/$c/ref/ref.png" "$out/det.npz" "$out/overlay.mp4" | tail -1
echo "fitting the skeleton (processor)";   CUDA_VISIBLE_DEVICES=-1 $PY -m mocap.solve "$out/det.npz" "$rig/rig_info.json" "$out/motion.json" > "$out/solve.log"
echo "writing the GLB"
run_blender -b -P blender/apply_motion.py -- "$rig/rigged.blend" "$rig/rig_info.json" "$out/motion.json" "$out/render" --glb > "$out/blender.log" 2>&1
[ -f "$out/render/animation.glb" ] || { echo "Blender wrote no GLB; see $out/blender.log" >&2; exit 1; }
$PY tools/score_takes.py "$c" > "$out/scores.txt"
$PY - "$c" "$take" <<'P'
import csv, sys
r = next(x for x in csv.DictReader(open(f"runs/{sys.argv[1]}/takes.csv")) if x["take"] == sys.argv[2])
print(f"\nCheck: {r['numbers'].upper()}   feet agree {r['paw'] or 'n/a'} (0.8 or more)   front {r['front_x']} px (3 or less)   side {r['side']} px (8.5 or less)")
if r["numbers"] != "PASS": print("Watch the overlay video before you pay again: a wobbling divider, swapped leg colours or two views that disagree mean a bad clip.")
P
echo "Animation: $out/render/animation.glb"; echo "Overlay:   $out/overlay.mp4"; echo "$((SECONDS - t)) s after the clip"
if [ "${PREVIEW:-0}" = 1 ]; then tools/capture.sh "$c" "$clip" "$take"; fi
