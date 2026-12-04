#!/bin/bash
# 入力の頭の GLB → MakeHuman の素体の頭をその形と色に合わせた VRM（全身の素体つき）。目・まぶた・口・舌は動く
# （ARKit の 52 キー、VRM の表情プリセット、視線）。GLB に髪の部品があれば、頭に載せて揺れるようにする（HAIR_PART）。
# HEAD_ONLY=1 で、首で切った頭だけにする（体・服・靴を外す）。
#
#   ./make_face.sh <作業フォルダ>          作業フォルダ/face.env に設定（face.env.example を参照）
#   SKIP_RUN=1 ./make_face.sh <作業フォルダ>   合わせ直しを飛ばし、色の仕上げから（線の承認や合わせはそのまま）
#
# 途中で 2 回、人の確認で止まる（exit 3）：まぶたの線と口の線。表示される画像を見て、正しければ表示されたコマンドで承認し、
# もう一度同じコマンドを実行する。VRM ができたあと、最後にもう 1 回止まる：肌の細かい模様を入れるかどうか（入れる前後の比較画像を
# 見て、表示されたコマンドで「入れる」か「入れない」を決める。SKIN=0 で聞かない）。
#
# 出力：作業フォルダ/<NAME>.vrm、<NAME>-closedlid.png/.json（閉じたまぶたの肌の補正。付属のビューア用）
#       作業フォルダ/out/render_e0/cmp_*.jpg（元のモデルと並べた比較）
set -e -o pipefail
F=$(cd "$(dirname "$0")" && pwd); T=$F/tools/tripo; M=$F/tools/mpfb; PL=$T/pipeline
[ -n "$1" ] || { sed -n 2,13p "$0"; exit 2; }
"$F/check.sh" --quiet || { echo "事前チェックで足りないものがあります（./check.sh で詳細）"; exit 1; }
P=$(cd "$1" && pwd); NAME=; set -a; source "$P/face.env"; set +a;   # face.env の値は、どの段（Python・Blender）にも渡る
 : "${NAME:?face.env に NAME を書いてください}"; : "${HEAD_GLB:?face.env に HEAD_GLB を書いてください}"
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; PY=$M/.venv/bin/python
MP=${MPFB_DATA:-"$HOME/Library/Application Support/Blender/5.2/extensions/.user/blender_org/mpfb/data"}; export BLENDER=$B MPFB_DATA=$MP
export BASE=${BASE:-base_asian}   # 素体：base_asian（女性）か base_male（男性）
[ "$BASE" = base_male ] && export BASE_SKIN=${BASE_SKIN:-young_asian_male/young_lightskinned_male_diffuse3.png}
[ -n "$BASE_SKIN" ] && export BASE_SKIN
O=$P/out; q() { grep -E "$1" || true; }
# 肌の細かい模様（SKIN=0 で外す）：最後に候補を作り、入れる前後の比較画像を出して止まる。入れるかどうかは人が決める（tools/skin/skin_step.sh）
if [ -n "$SKIN_ONLY" ]; then PY=$PY NAME=$NAME exec "$F/tools/skin/skin_step.sh" "$P"; fi
# 顔の段は手元の作り方と同じもの（tools/tripo/pipeline/steps.sh）。この道具で既定にしている設定：
export LIP_SYM=${LIP_SYM:-1} NECK_CUT=${NECK_CUT:-1} SCALP_REL=${SCALP_REL:-1} CORNEA=${CORNEA:-1} LOOKAT_EXPR=1 BLINK_BROW=${BLINK_BROW:-1} SHOE_TRIM=${SHOE_TRIM:-1} HAIR_CUT_AREA=${HAIR_CUT_AREA:-10}
# 唇（形・つや）と口の中は、閉じた口を変えずに作り直す（細かく分けて曲線に、内側をならす）。唇の色は元のモデルから塗り直す（LIPS=keep で塗らない）
export LIP_CURVE=${LIP_CURVE:-1} LIP_LEVELS=${LIP_LEVELS:-2} LIP_SMOOTH=${LIP_SMOOTH:-1} GLOSS_FROM=${GLOSS_FROM-} GLOSS_LINES=${GLOSS_LINES:-0} SEAM_LINE=${SEAM_LINE:-0}
# 仕上げ（FINISH=0 で外す）：唇のしわ・合わせ目の影・つや、まぶたの縁を細かく、下まぶたの縁の粘膜
FINISH=${FINISH:-1}
[ "$FINISH" != 0 ] && export LIP_FINISH=${LIP_FINISH:-1} LID_SUBDIV=${LID_SUBDIV:-1} WATERLINE=${WATERLINE:-1}
LIDSUB_PY=$F/tools/finish/subdivide_eyelids.py; WATERLINE_PY=$F/tools/finish/waterline.py
[ "$BASE" = base_male ] && export SEX=${SEX:-male}
source $PL/steps.sh
steps_defaults
cd "$T"

if [ -z "$SKIP_RUN" ]; then
  echo "== 準備：顔と髪の部品を見分け、顔を 1 つのメッシュに、頭の傾きを水平に"
  mkdir -p $P/raw; rm -f $P/raw/hair.glb $P/src/hair.glb
  # 顔の部品：PREP_PARTS を書いたらその最初の部品、HEAD_PART を書いたらその部品、どちらもなければ肌の色がいちばん多い部品（hair/parts.py）
  HEAD_PART=$( [ -n "$PREP_PARTS" ] && echo "${PREP_PARTS%%:*}" || echo ${HEAD_PART:-auto} ) HAIR_PART=$( [ -n "$HAIR_GLB" ] && echo none || echo ${HAIR_PART:-auto} ) \
    $B -b -P $T/hair/parts.py -- "$HEAD_GLB" $P/raw 2>&1 | q "^PARTS|rror|Traceback"
  if [ -n "$HAIR_GLB" ]; then   # 髪は別の GLB から（同じモデルの髪つき版。大きさと位置を顔の GLB に合わせてから載せる）
    mkdir -p $P/raw_hair
    HEAD_PART=auto HAIR_PART=${HAIR_PART:-auto} $B -b -P $T/hair/parts.py -- "$HAIR_GLB" $P/raw_hair 2>&1 | q "^PARTS|rror|Traceback"
    $B -b -P $T/hair/hair_align.py -- "$HEAD_GLB" $P/raw/parts.json "$HAIR_GLB" $P/raw_hair/parts.json $P/raw/hair.glb 2>&1 | q "^HAIR_ALIGN|rror|Traceback"
    [ -f $P/raw/hair.glb ] || { echo "HAIR_GLB の髪を顔に合わせられませんでした（上のログ）"; exit 1; }
    $PY -c "import json; a=json.load(open('$P/raw/parts.json')); b=json.load(open('$P/raw_hair/parts.json')); a['hair_rgb'] = b['hair_rgb']; json.dump(a, open('$P/raw/parts.json', 'w'), indent=1)"
  fi
  [ -n "$PREP_PARTS" ] || PREP_PARTS="$($PY -c "import json; print(json.load(open('$P/raw/parts.json'))['head'])"):0,0"
  $B -b -P $PL/prep.py -- "$HEAD_GLB" $P/raw $PREP_PARTS 2>&1 | q "^PREP|rror"
  ./level_head.sh $P/raw/head.glb $P/src $( [ -f $P/raw/hair.glb ] && echo $P/raw/hair.glb )
  HEAD=$P/src/head.glb
  if [ "${SLIM_GAIN:-0}" != 0 ]; then   # 輪郭の下半分を肖像画の輪郭へ（PORTRAIT が要る）
    : "${PORTRAIT:?SLIM_GAIN を使うときは PORTRAIT（元の肖像画）が要ります}"
    $B -b -P $PL/dump_verts.py -- $P/src/head.glb $P/src/head_verts.npz 2>&1 | q "rror"
    (cd $M && .venv/bin/python -c "
from lm import detect; import numpy as np
L=detect(['$PORTRAIT','$P/src/level/level_front.png']); np.save('$P/src/lm_photo.npy',L[0]); np.save('$P/src/lm_tripo.npy',L[1])" 2>&1 | q "rror|Trace")
    $PY $PL/slim_target.py $P/src/head_verts.npz $P/src/lm_tripo.npy $P/src/lm_photo.npy $P/src/slim_s.npz $SLIM_GAIN
    mkdir -p $P/slim; $B -b -P $PL/slim_apply.py -- $P/src/head.glb $P/src/slim_s.npz $P/slim/head.glb 2>&1 | q "^SLIM|rror"
    HEAD=$P/slim/head.glb
  fi
  mkdir -p $O/lidfit; [ -f $P/corner_adjust.txt ] && cp $P/corner_adjust.txt $O/lidfit/corner_adjust.txt
  steps_run $HEAD
fi

echo "== 肌の画像：目元・唇・目"
steps_paint
HAIR_CLEAN=
if [ -f "$P/src/hair.glb" ]; then   # 入力の髪：肌の面を外し、髪の画像に残った肌を髪の色で埋め、髪の下の頭皮を根元の色に塗る
  echo "== 髪：髪の部品をきれいにして、頭皮を塗る"
  # 肌か髪かは、顔の肌の色と髪の色のどちらに近いかで見分ける（茶色の髪は暖色なので、色合いだけでは肌と見なされた）
  read SKIN_RGB HAIR_RGB <<< "$($PY -c "import json; p=json.load(open('$P/raw/parts.json')); print(*(','.join('%g' % c for c in p[k]) for k in ('skin_rgb', 'hair_rgb')))")"
  mkdir -p $O/hair; SKIN_RGB=$SKIN_RGB HAIR_RGB=$HAIR_RGB steps_hair_clean "$P/src/hair.glb" $O/hair
  HAIR_CLEAN=$O/hair/hair_clean.glb
  HAIR_ROOT_RGB=${ROOT_RGB:-$($PY -c "import json; v=json.load(open('$P/raw/parts.json'))['hair_rgb']; print(','.join('%g' % min(c + 12, 255) for c in v))")} steps_scalp $HAIR_CLEAN
fi
steps_skin_clean
steps_eyes

echo "== 書き出し：VRM"
(cd $M
steps_face_blend "$HAIR_CLEAN"
if [ -n "$HEAD_ONLY" ]; then   # 首で切った頭だけ（体・服・靴を外す）
  $B --background "$FB" --python $F/tools/head_only.py -- "$O/head_only.blend" 2>&1 | q "^HEAD_ONLY|rror|Traceback"
  FB=$O/head_only.blend
fi
NO_HAIR=1 VRM_NAME=${VRM_NAME:-$NAME} VRM_AUTHOR=${VRM_AUTHOR:-unknown} ROUGHNESS=$O/roughness_4k.png \
  $B --background "$FB" --python export_vrm.py -- "$P/$NAME.vrm" 2>&1 | q "^EXPORT|^LOOKAT|rror|Traceback"
# 閉じたまぶたの肌の補正（描かれたまつ毛のとき：LASHES=painted。付属のビューアが目の閉じ具合に合わせて混ぜる。VRM はこれなしで完結）
rm -f "$P/$NAME-closedlid.png"
steps_closed_patch "$P" $NAME-closedlid
# 補正がないときは、ないことをビューアに伝える（ファイルがないとビューアの読み込みが 404 になる）
[ -f "$P/$NAME-closedlid.png" ] || echo '{"inModel": true}' > "$P/$NAME-closedlid.json"
)
if [ "${FINISH_REF:-0}" = 1 ]; then   # 見本の顔（tools/finish/ref）のまつ毛・歯と舌・肌のつや・閉じたまぶたの肌を移す（以前の仕上げ）
  FD=$F/tools/finish
  LIP_MASK=$( [ -f "$O/mouthfit/lip_mask.npy" ] && echo "$O/mouthfit/lip_mask.npy" ) \
    $PY $FD/finish.py $FD/ref "$P/$NAME.vrm" "$O/finish_ref.vrm" | q "^(BLINK|LASHES|LIP|CLOSED)|rror|Traceback"
  mv "$O/finish_ref.vrm" "$P/$NAME.vrm"
fi
steps_blink "$P/$NAME.vrm"
cp "$P/$NAME.vrm" "$O/face_raw.vrm"   # 口の段が、口を直す前の形として読む
echo "== 口：歯と舌、唇の形と動き、仕上げ"
mouth "$P/$NAME.vrm"
steps_after_mouth "$P/$NAME.vrm"
ls -la "$P/$NAME.vrm"
cp "$P/$NAME.vrm" "$O/plain.vrm"
echo "できました：$P/$NAME.vrm（確認は viewer/index.html。比較画像は $O/render_e0/cmp_*.jpg）"
[ "${SKIN:-1}" = 0 ] || PY=$PY NAME=$NAME "$F/tools/skin/skin_step.sh" "$P"
