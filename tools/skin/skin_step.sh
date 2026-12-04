#!/bin/bash
# 肌の細かい模様（肌理・毛穴・細かい色むら）を、できあがった VRM の顔に足す段。make_face.sh の最後に呼ばれる。
#
# 顔だけを別の 4096 の画像（色・粗さ・法線）に分け、模様を顔の表面の位置から計算して焼き込む。ビューアー側の描き方ではなく
# VRM の画像に入るので、どのアプリで開いても同じに見える。入れるかどうかは人が決める：
#   1 回目  模様を入れた候補を作り、入れる前と後を同じ角度・同じ光で並べた画像（out/skin/check.jpg）を出して止まる（exit 3）
#   入れる    echo yes > <作業フォルダ>/skin_choice のあと SKIN_ONLY=1 ./make_face.sh <作業フォルダ>
#   入れない  echo no  > <作業フォルダ>/skin_choice（VRM は入れる前のまま。次からは聞かない）
# 入れる前の VRM は out/plain.vrm に残る。
set -e -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$1; O=$P/out/skin; PLAIN=$P/out/plain.vrm
CHOICE=$(cat "$P/skin_choice" 2>/dev/null | tr -d '[:space:]' || true)
if [ "$CHOICE" = no ]; then echo "肌の模様：入れない（$P/skin_choice）"; exit 0; fi
[ -f "$PLAIN" ] || { echo "肌の模様：$PLAIN がありません（先に ./make_face.sh を最後まで）"; exit 1; }
mkdir -p "$O"
if [ "$O/skin.vrm" -nt "$PLAIN" ]; then echo "== 肌の模様：作ってある候補を使う"; else
echo "== 肌の模様：候補を作る"
rm -f "$O/skin.vrm" "$O/skin.tmp.vrm"   # 前の顔の候補を残さない（作れなかったときに古い候補を使わない）
"$PY" "$D/skin_micro.py" "$PLAIN" "$O/skin.tmp.vrm" --face "${SKIN_SIZE:-4096}" --seed "${SKIN_SEED:-1}" \
  --fit "$D/fit/cheekL.json,$D/fit/cheekR.json,$D/fit/forehead.json" | grep -E "texel|wrote|rror|Traceback" || true
[ -f "$O/skin.tmp.vrm" ] && mv "$O/skin.tmp.vrm" "$O/skin.vrm"
fi
[ -f "$O/skin.vrm" ] || { echo "肌の模様：作れませんでした"; exit 1; }
if [ "$CHOICE" = yes ]; then cp "$O/skin.vrm" "$P/$NAME.vrm"; echo "肌の模様：入れました（入れる前は $PLAIN）"; exit 0; fi
"$BLENDER" -b -P "$D/compare.py" -- "$O" "before=$PLAIN" "after=$O/skin.vrm" 2>&1 | grep -E "^COMPARE|rror|Traceback" || true
"$PY" "$D/sheet.py" "$O"
echo "SKIN_CHECK waiting: $O/check.jpg（左が入れる前、右が入れた後）を見て決める:"
echo "  入れる:   echo yes > $P/skin_choice && SKIN_ONLY=1 ./make_face.sh $P"
echo "  入れない: echo no > $P/skin_choice"
exit 3
