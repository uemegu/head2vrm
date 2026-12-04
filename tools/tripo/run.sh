#!/bin/bash
# Input head GLB -> the MPFB base head fitted onto its surface, with the eye and mouth openings on the input's own painted lines, and
# the input's colours baked into the base's skin texture.   run.sh HEAD_GLB OUT_DIR   (OUT_DIR/warped_e0.blend: the fitted base)
# The stages are switched by the caller (pipeline/steps.sh steps_run sets them all): LID_FIT, MOUTH_FIT, NOSE_FIT, EYE_CENTER, SEAM_SELF.
# Two stops for a person (exit 3): the lid lines (lidfit/check.jpg) and the mouth lines (mouthfit/check.jpg). Each is approved by
# writing the md5 of its check_lines.txt into `approved` next to it; lines within LINE_TOL px of the approved ones do not ask again.
set -e -o pipefail
cd "$(dirname "$0")"
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
PY=../mpfb/.venv/bin/python
M=../mpfb
MP=${MPFB_DATA:-"$HOME/Library/Application Support/Blender/5.2/extensions/.user/blender_org/mpfb/data"}
BASE=${BASE:-base_asian}
GLB=$1; O=$(mkdir -p "$2" && cd "$2" && pwd)
q() { grep -E "rror|Traceback" || true; }
uvmesh() { $B --background "$O/warped_e0.blend" --python $M/export_uv.py -- "$O/uvmesh.npz" 2>&1 | q; }
echo "== 1/7 入力の頭を読み、特徴点を取る"
$B --background --python tripo_export.py -- "$GLB" "$O" 2>&1 | grep -E "EXPORTED|rror"
$PY tripo_lm.py "$O" 2>&1 | grep -E "hits|agree|no face"
$B --background $M/$BASE/base_arkit.blend --python $M/export_uv.py -- "$O/base_uvmesh.npz" 2>&1 | q
echo "== 2/7 素体を入力の頭の表面へ合わせる"
$PY tripo_fit.py $M/$BASE/corr.npz "$O" "$O/warp.npz" $FIT_ARGS 2>&1 | grep -E "dropped|outside|iter 5|eyeball|after_mm|gap_mm|max_disp|rror|Traceback"
# the input's stray specks (small triangles textured from elsewhere in the atlas: dark and white flecks on the skin) taken out of what
# the bake and the lid and mouth renders read (pipeline/tripo_specks.py). SPECKS=0 leaves them
[ "${SPECKS:-1}" = 1 ] && $PY pipeline/tripo_specks.py "$O/tripo_in_mpfb.npz" "$O/tripo_basecolor.png" 2>&1 | grep -E "^SPECKS|rror|Traceback"
MOUTH_CLOSE=0.08 $B --background $M/$BASE/base_arkit.blend --python $M/apply.py -- "$O/warp.npz" "$O/warped_e0.blend" 2>&1 | q
uvmesh
SEAM_REF=${PORTRAIT:-${SEAM_SELF:+$O/view_+0.png}}   # SEAM_SELF=1: the openings on the lines painted on the input head itself
if [ -n "$SEAM_REF" ]; then
  echo "== 3/7 まぶたの縁と唇の合わせ目を、テクスチャに描かれた線へ"
  $PY seam_fit.py "$SEAM_REF" "$O" $M/$BASE/corr.npz $HAIR_NPZ 2>&1 | grep -E "^SEAM|^BANG|rror|Traceback"
  $B --background "$O/warped_e0.blend" --python seam_apply.py -- "$O/seam.npz" "$O/warped_e0.blend" 2>&1 | grep -E "^SEAM|rror|Traceback"
  uvmesh
fi
if [ -n "$EYE_CENTER" ]; then   # each eyeball to the middle of its opening (eye_center.py): the eyes look straight ahead
  $B --background "$O/warped_e0.blend" --python eye_center.py -- "$O" "$O/warped_e0.blend" 2>&1 | grep -E "^EYE_CENTER|rror|Traceback"
fi
if [ -n "$LID_FIT" ]; then   # the visible lid edges onto the head's own eye outline (lid_arap.py), before the bake
  echo "== 4/7 まぶたの線（人の確認が要る）"
  mkdir -p "$O/lidfit"; $PY pipeline/lines_same.py "$O/lidfit" --save
  CHECK=1 $PY lid_arap.py "$O" 2>&1 | grep -E "^target|^CHECK|rror|Traceback|failed"
  if ! $PY pipeline/lines_same.py "$O/lidfit"; then   # the approved lines, or within LINE_TOL px of them
    echo "LID_CHECK waiting: $O/lidfit/check.jpg と check_corners.jpg を見て、線が正しければ:"
    echo "  md5 -q $O/lidfit/check_lines.txt > $O/lidfit/approved   のあと、もう一度実行"
    exit 3
  fi
  $PY lid_arap.py "$O" 2>&1 | grep -E "^target|^ARAP|^step|^round|^  cover|^  zip|^folds|^wrote|rror|Traceback|failed"
  $B --background "$O/warped_e0.blend" --python seam_apply.py -- "$O/lid_delta.npz" "$O/warped_e0.blend" 2>&1 | q
  uvmesh
fi
if [ -n "$MOUTH_FIT" ]; then   # the lips onto the head's own mouth as seen from the lid-fit camera (mouth_arap.py), after LID_FIT
  echo "== 5/7 口の線（人の確認が要る）"
  mkdir -p "$O/mouthfit"; $PY pipeline/lines_same.py "$O/mouthfit" --save
  CHECK=1 $PY mouth_arap.py "$O" 2>&1 | grep -E "^  mouth|^  lower|^CHECK|rror|Traceback"
  if ! $PY pipeline/lines_same.py "$O/mouthfit"; then
    echo "MOUTH_CHECK waiting: $O/mouthfit/check.jpg を見て、線が正しければ:"
    echo "  md5 -q $O/mouthfit/check_lines.txt > $O/mouthfit/approved   のあと、もう一度実行"
    exit 3
  fi
  $B --background "$O/warped_e0.blend" --python mouth_keys.py -- "$O/mouth_keys.npz" 2>&1 | q   # tells the two lips apart
  $PY mouth_arap.py "$O" 2>&1 | grep -E "^MOUTH|^SEAM|^  dropped|^step|^folds|^wrote|rror|Traceback"
  $B --background "$O/warped_e0.blend" --python seam_apply.py -- "$O/mouth_delta.npz" "$O/warped_e0.blend" 2>&1 | q
  uvmesh
fi
if [ -n "$NOSE_FIT" ]; then   # the nose onto the head's own nose, its outward faces to the closest input surface, the nostrils following
  echo "== 6/7 鼻"
  $PY nose_fit.py "$O" 2>&1 | grep -E "^NOSE|^folds|rror|Traceback"
  $B --background "$O/warped_e0.blend" --python seam_apply.py -- "$O/nose_delta.npz" "$O/warped_e0.blend" 2>&1 | q
  uvmesh
fi
echo "== 7/7 色の焼き付けと比較画像"
# BAKE_ATLAS: the bake reads another texture of the same mesh in the same atlas layout (pipeline/tex_transfer.py): everything
# above (landmarks, seams, lid and mouth lines) read the GLB's own, so the shape and the approved lines stay
[ -n "$BAKE_ATLAS" ] && cp "$BAKE_ATLAS" "$O/tripo_basecolor.png" && echo "BAKE_ATLAS $BAKE_ATLAS"
$PY $M/raster.py "$O/uvmesh.npz" "$O/texels.npz" 4096 > /dev/null
$PY tripo_tex.py "$O/texels.npz" "$O/tripo_in_mpfb.npz" "$O/tripo_basecolor.png" "$O/warp.npz" "$MP/skins/${BASE_SKIN:-young_asian_female/young_lightskinned_female_diffuse3.png}" "$O/skin_tripo_4k.png"
(cd $M && IRIS_SCALE=${IRIS_SCALE:-1.0} .venv/bin/python iris.py "$O/view_+0.png" "$MP/eyes/materials/brown_eye.png" "$O/eye_ref.png" 2>&1 | grep -E "^iris" || true)
mkdir -p "$O/render_e0"
EYE="$O/eye_ref.png" $B --background "$O/warped_e0.blend" --python tripo_render.py -- "$O/tripo_in_mpfb.npz" "$O/tripo_basecolor.png" "$O/skin_tripo_4k.png" "$O/render_e0" 2>&1 | q
$PY cmp.py "$O/render_e0"
ls "$O/render_e0"/cmp_*.jpg
