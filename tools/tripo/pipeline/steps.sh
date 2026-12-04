# The face's steps, shared by every caller (sourced, not run). The callers differ only in how they get the head and the hair
# parts in and where the VRM goes; every step from the fit to the mouth's finish is here, so a fix reaches all of them.
#
# The caller sets: B (Blender), PY (the venv's python), T (the tripo folder, cwd), M (the mpfb folder), PL (T/pipeline),
# MP (MakeHuman's data), O (the output folder), and for the eyelids' finish LIDSUB_PY and WATERLINE_PY (their scripts).
# Every setting is an environment variable with its default here (${X:-default}).

q() { grep -E "$1" || true; }

# men's eyes: the lash and liner defaults follow a woman's; on a man they read as make-up (a dark liner, long lashes flicking up
# at the outer corner). SEX=male: shorter, straighter, fewer lashes and a thin, faint liner (each still settable)
steps_defaults() {
  if [ "${SEX:-female}" = male ]; then
    : ${LASH_UP_N:=120} ${LASH_UP_LEN:=2.0} ${LASH_LO_LEN:=1.1} ${LASH_UP_LIFT:=0.2} ${LASH_UP_CURL:=0.3} ${LASH_SWEEP:=0} ${LASH_LEN_OUT:=0.1} ${LASH_UP_CLUMP:=0.3}
    : ${LINER_LN_IN:=0.12} ${LINER_LN_OUT:=0.25} ${LINER_ALPHA:=0.55} ${LINER_RIM_OUT:=0.35}
    : ${BLINK_K:=0.86}   # the male base's blink shuts well past the lower lid (pipeline/blink_scale.py)
    # the skin round a man's lips is left as the input painted it (a moustache or stubble there): no lip outline redrawn
    # (lip_shape.py), no clean-up round the lips (lip_clean.py), no mirroring (mirror_mouth.py), no corner shading painted out
    # (corner_horns.py), nothing past the corners painted as skin (lip_inner_paint.py: CORNER_R=0 POCKET=0). The men built here set the same
    : ${SHAPE:=0} ${CLEAN:=0} ${MIRROR:=0} ${CORNER_HORNS:=0} ${LIP_CORNER_PAINT:=0}
  fi
  return 0
}

# the base fitted onto HEAD (run.sh: the lid and mouth lines each approved by a person first; exit 3 until they are)
steps_run() {
  mkdir -p $O/lidfit
  UP_RAISE=${UP_RAISE:-0} LID_FIT=1 MOUTH_FIT=1 CORNER_END=${CORNER_END:-1} MOUTH_SYM=${MOUTH_SYM:-1} MOUTH_SMOOTH=${MOUTH_SMOOTH:-1} NOSE_FIT=1 EYE_CENTER=1 KEEP_LEVEL=1 SEAM_SELF=1 SEAM_TGT=1 SEAM_CORNERS=1 TEX_EXACT=1 SHIRT=${SHIRT:-0} BAKE_ATLAS=$BAKE_ATLAS \
    ./run.sh "$1" $O 2>&1 | grep -v "^/Users"
}

# the skin texture: the eye area as the input painted it, projected from the lid-fit camera (lid_project.py), the lids made anew
# (lid_paint.py) with a liner (eyeliner.py), the lips (lip_paint.py)   -> $O/skin_nolash.png
steps_paint() {
  EU=${LIDPROJ_EU:-0.85} MAXD=${LIDPROJ_MAXD:-0.006} $PY lid_project.py "$O" "$O/skin_tripo_4k.png" "$O/skin_proj.png"
  if [ "${LASHES:-3d}" = 3d ]; then
    UP_H=${LID_UP_H:-5.5} LO_H=${LID_LO_H:-5.5} LO_CLOSE=${LID_LO_CLOSE:-9} EXT_IN=${LID_EXT_IN:-1.5} EXT=${LID_EXT:-6} $PY lid_paint.py "$O" "$O/skin_proj.png" "$O/skin_painted.png"   # LO_H 2.2 left the painted lower lashes
    LN_IN=${LINER_LN_IN:-0.4} LN_OUT=${LINER_LN_OUT:-0.7} ALPHA=${LINER_ALPHA:-0.9} RIM_OUT=${LINER_RIM_OUT:-0.5} $PY eyeliner.py "$O" "$O/skin_painted.png" "$O/skin_nolash.png"
  else cp "$O/skin_proj.png" "$O/skin_nolash.png"; fi
  # LIP_DRAW with a lit texture too (LIP_LIT_ATLAS): that render round the mouth, for the lips' fine detail (lip_draw.py)
  rm -f "$O/mouthfit/lips_lit.png"
  if [ "${LIP_DRAW:-0}" = 1 ] && [ -n "$LIP_LIT_ATLAS" ]; then
    $PY $PL/lip_source.py "$O" "$LIP_LIT_ATLAS" "$O/mouthfit/lips_lit.png" | q "^LIP_SOURCE|rror"
  fi
  # LIPS=keep: the painted lips go to a file nobody reads, so the skin keeps the input's lips; the lips' mask and coordinates
  # (mouthfit/lip_mask.npy, lip_coords.npz) are still made from this input, since the mouth's later steps read them
  rm -f "$O/mouthfit/lip_mask.npy" "$O/mouthfit/lip_coords.npz"
  LIP_DST=$O/skin_nolash.png; [ "${LIPS:-paint}" = paint ] || LIP_DST=$O/mouthfit/lips_unused.png
  ACROSS=${ACROSS:-1} GLOSS_FROM=${GLOSS_FROM-$PL/data/gloss_aoi.npz} GF_L=${GF_L:-6} $PY lip_paint.py "$O" "$O/skin_nolash.png" "$LIP_DST" | q "^LIP_PAINT|rror"
  return 0
}

# a hair part as the input made it (IN, levelled like the head) -> OUT_DIR/hair_clean.glb: its skin faces dropped (hair_cut.py) and
# the skin left in its texture painted hair (hair_skin_out.py; HAIR_SKIN_OUT=0 keeps the part's skin, when the hairline is painted on it)
steps_hair_clean() {
  CUT=${HAIR_CUT:-0.5} CUT_AREA=${HAIR_CUT_AREA:-0} $B --python-exit-code 1 -b --python $PL/hair_cut.py -- "$1" "$2/hair_cut.glb" 2>&1 | q "^HAIR_CUT|rror|Traceback"
  KEEP_SKIN=$([ "${HAIR_SKIN_OUT:-1}" = 1 ] && echo 0 || echo 1) SKIN_AREA=${HAIR_CUT_AREA:-0} $PY $PL/hair_skin_out.py "$2/hair_cut.glb" "$2/hair_clean.glb" "$2/skin_out.jpg" | q "^HAIR_SKIN|rror"
}

# the scalp under a hair mesh (HAIR, cleaned) painted the roots' colour (HAIR_ROOT_RGB): the hair put on to find where it covers
# the skin (hair_graft.py, scalp_mask.py), then painted (scalp_paint_mesh.py). SCALP_REL=1: the heights relative to the eyes and the top
steps_scalp() {
  LIFT_BACK=${HAIR_LIFT_BACK:-1} $B --python-exit-code 1 --background "$O/warped_e0.blend" --python hair_graft.py -- "$1" "$O/warp.npz" "$O/hair_probe.blend" 2>&1 | q "^HAIR|rror|Traceback"
  $PY $PL/tripo_dist.py "$O"
  if [ "${SCALP_REL:-0}" = 1 ]; then local C0=0.02 B0=-0.04; else local C0=1.46 B0=1.40; fi
  CROWN=${SCALP_CROWN:-$C0} BACK_Z=${SCALP_BACK_Z:-$B0} NEAR=${SCALP_NEAR:-3} REACH=${SCALP_REACH:-40} $B --python-exit-code 1 --background "$O/hair_probe.blend" --python $PL/scalp_mask.py -- "$O" "$O/scalp_mask.npy" 2>&1 | q "SCALP|rror|Traceback"
  ROOT_RGB=${HAIR_ROOT_RGB:-34,27,23} $PY $PL/scalp_paint_mesh.py "$O" "$O/skin_nolash.png" "$O/skin_nolash.png" | q "^SCALP_PAINT|rror"
}

# what the bake left on the skin, painted out
steps_skin_clean() {
  # the hair colour the bake put on the ears, painted with their own skin (EAR_CLEAN=1)
  if [ -n "$EAR_CLEAN" ]; then $PY $PL/ear_clean.py "$O" "$O/skin_nolash.png" "$O/skin_nolash.png" | q "^EAR_CLEAN|rror"; fi
  # a bald head's temples: drawn sideburns painted out with the skin round them (TEMPLE_CLEAN=1)
  if [ -n "$TEMPLE_CLEAN" ]; then $PY $PL/temple_clean.py "$O" "$O/skin_nolash.png" "$O/skin_nolash.png" | q "^TEMPLE_CLEAN|rror"; fi
  # small flecks left in the skin (dark dots on the cheeks, white grains in the brows)
  if [ "${SKIN_SPECKS:-1}" = 1 ]; then $PY $PL/skin_specks.py "$O" "$O/skin_nolash.png" "$O/skin_nolash.png" | q "^SKIN_SPECKS|rror"; fi
  if [ -n "$SPOT_CLEAN" ]; then $PY $PL/spot_clean.py "$O/skin_nolash.png" "$O/skin_nolash.png" "$SPOT_CLEAN" | q "^SPOT_CLEAN|rror"; fi
  # the shading round the mouth corners is not taken from the input: painted out from each corner outward (the lips' ends stay),
  # above and below the seam. CORNER_HORNS=0 keeps it
  if [ "${CORNER_HORNS:-1}" = 1 ]; then CH_IN=${CH_IN:-0} CH_LOW=${CH_LOW:--5} CH_OUT=${CH_OUT:-8} CH_DL=${CH_DL:-3} $PY $PL/corner_horns.py "$O" "$O/skin_nolash.png" "$O/skin_nolash.png" | q "^CORNER_HORNS|rror"; fi
  return 0
}

# the eyeballs' image -> $O/eye_proj.png: the prepared eye (pipeline/data/eyes/eye_<SEX>.png) unless EYES=tripo, the input's
# painted eye projected onto the ball (eye_project_cam.py; KEEP=1: the pupil a disc fitted to the painted one)
steps_eyes() {
  $B --python-exit-code 1 --background "$O/warped_e0.blend" --python eye_dump_cam.py -- "$O/eyeball_cam.npz" 2>&1 | q "rror|Traceback"
  $PY -c "from PIL import Image; Image.open('$O/eye_ref.png').resize((2048, 2048), Image.LANCZOS).save('$O/eye_ref_2k.png')"
  if [ "${EYES:-prepared}" = tripo ]; then
    KEEP=${EYE_KEEP:-1} CATCH_L=${CATCH_L:-45} $PY eye_project_cam.py "$O" "$O/eyeball_cam.npz" "$O/eye_ref_2k.png" "$O/eye_proj.png" | q "^EYE_PROJECT|rror"
  else cp "$PL/data/eyes/eye_${SEX:-female}.png" "$O/eye_proj.png"; echo "EYES prepared eye_${SEX:-female}.png"; fi
}

# the face's blend: textures, lashes, the inner corners, roughness, and the hair mesh HAIR (cleaned; empty: none) with
# spring-bone chains (HAIR_SPRING: how many round the head)   -> FB (the blend to export); run in $M
steps_face_blend() {
  local HAIR=$1
  $B --python-exit-code 1 --background "$O/warped_e0.blend" --python ../tripo/fixpaths.py -- "$O/vrm_base.blend" 2>&1 | q "rror|Traceback"
  EYE=$O/eye_proj.png $B --python-exit-code 1 --background "$O/vrm_base.blend" --python settex.py -- "$O/skin_nolash.png" "$MP/hair/ponytail01/ponytail01_diffuse.png" "$O/face_only.blend" 2>&1 | q "rror|Traceback"
  if [ "${LASHES:-3d}" = 3d ]; then
    # the lashes as a dense dark band of short lashes; every value can be set (LASH_*)
    LASH_TEX=1 CORE=${LASH_CORE:-0.8} LASH_RGB=${LASH_RGB:-40,30,28} W0=${LASH_W0:-0.11} LO_W0=${LASH_LO_W0:-0.08} UP_N=${LASH_UP_N:-160} LO_N=${LASH_LO_N:-34} \
    UP_LEN=${LASH_UP_LEN:-2.7} LO_LEN=${LASH_LO_LEN:-1.4} LO_ALPHA=${LASH_LO_ALPHA:-0.6} LASH_ALPHA=${LASH_ALPHA:-1.0} \
    UP_FWD=${LASH_UP_FWD:-0.8} UP_LIFT=${LASH_UP_LIFT:-0.35} UP_CURL=${LASH_UP_CURL:-0.6} UP_BACK=${LASH_UP_BACK:-0.1} UP_CLUMP=${LASH_UP_CLUMP:-0.4} LO_CLUMP=0.5 SWEEP=${LASH_SWEEP:-0.4} LEN_OUT=${LASH_LEN_OUT:-0.3} OUT_GAP=${LASH_OUT_GAP:-0.04} IN_GAP=${LASH_IN_GAP:-0.22} LO_OUT=0.8 \
    $B --python-exit-code 1 --background "$O/face_only.blend" --python ../tripo/lash_new.py -- "$O/face_only.blend" 2>&1 | q "^LASH_NEW|rror|Traceback"
    CLOSED_FOLD=${LASH_CLOSED_FOLD:-0} $B --python-exit-code 1 --background "$O/face_only.blend" --python lash_blink.py -- "$O/face_only.blend" 2>&1 | q "rror|Traceback"   # closed, the lashes hang down
  else
    $B --python-exit-code 1 --background "$O/face_only.blend" --python ../tripo/drop_lashes.py -- "$O/face_only.blend" 2>&1 | q "^DROP_LASHES|rror|Traceback"
  fi
  # CARUNCLE_REACH/A0/A1: how far in from the inner tip the pink patch reaches and from what pinkness it covers (caruncle.py)
  REACH=${CARUNCLE_REACH:-3.4} A0=${CARUNCLE_A0:-8} A1=${CARUNCLE_A1:-8} SOLID=${CARUNCLE_SOLID:-0} FADE=${CARUNCLE_FADE:-1.0} $B --python-exit-code 1 --background "$O/face_only.blend" --python ../tripo/caruncle.py -- "$O" "$O/face_only.blend" 2>&1 | q "^CARUNCLE|rror|Traceback"
  # BLINK_BROW=1: the eye-closing keys leave the brow hairs still (on a face with low brows they streaked down over the shut lid)
  if [ "${BLINK_BROW:-0}" = 1 ]; then $B --python-exit-code 1 --background "$O/face_only.blend" --python ../tripo/blink_brow.py -- "$O/face_only.blend" 2>&1 | q "^BLINK_BROW|rror|Traceback"; fi
  LIP_MASK=$( [ -f "$O/mouthfit/lip_mask.npy" ] && [ "${LIPS:-paint}" = paint ] && echo "$O/mouthfit/lip_mask.npy" ) \
    .venv/bin/python ../tripo/tripo_rough.py "$O/texels.npz" "$O/skin_nolash.png" "$O/warp.npz" "$O/roughness_4k.png"
  FB=$O/face_only.blend
  if [ -n "$HAIR" ]; then
    LIFT_BACK=${HAIR_LIFT_BACK:-1} $B --python-exit-code 1 --background "$FB" --python ../tripo/hair_graft.py -- "$HAIR" "$O/warp.npz" "$O/face_hair.blend" 2>&1 | q "^HAIR|rror|Traceback"
    FB=$O/face_hair.blend
    if [ "${HAIR_SPRING:-12}" != 0 ]; then
      PIN=${HAIR_PIN:-1} $B --python-exit-code 1 --background "$FB" --python ../tripo/hair_spring.py -- "$O/face_spring.blend" "${HAIR_SPRING:-12}" 2>&1 | q "^SPRING|rror|Traceback"
      FB=$O/face_spring.blend
    fi
  fi
  # SHOE_TRIM=1: the sock inside the base's shoes cut where the trousers cover it (it came through a narrow trouser leg)
  if [ "${SHOE_TRIM:-0}" = 1 ]; then
    $B --python-exit-code 1 --background "$FB" --python $PL/shoe_trim.py -- "$O/face_shoes.blend" 2>&1 | q "^SHOE_TRIM|rror|Traceback"
    FB=$O/face_shoes.blend
  fi
  return 0
}

# the closed lids' patch (for painted lashes: it hides the painted lash tips on the shut lid; with grown lashes the lids are
# painted anew and the patch only flattened them): DIR/NAME.png/.json for the viewer. CLOSED_PATCH=1 forces it. Run in $M
steps_closed_patch() {
  if [ "${LASHES:-3d}" = painted -o "${CLOSED_PATCH:-0}" = 1 ]; then
    $B --python-exit-code 1 --background "$O/face_only.blend" --python $PL/closed_lid_vis.py -- "$O/closedlid" 2>&1 | q "rror|Traceback"
    ALPHA_SIG=${CL_ALPHA_SIG:-1.2} .venv/bin/python $PL/closed_lid_patch.py "$O" "$O/skin_nolash.png" "$1" "$2" 2>&1 | q "^CLOSED_PATCH|rror"
  fi
  return 0
}

# BLINK_K: the blink keys scaled (the male base's shut past the lower lid)
steps_blink() {
  if [ "${BLINK_K:-1}" != 1 ]; then $PY $PL/blink_scale.py "$1" "$1.tmp" "$BLINK_K" | q "^BLINK_SCALE"; mv "$1.tmp" "$1"; fi
  return 0
}

# the mouth's finish on a finished VRM: the teeth lower (the upper ones show, the lower ones hide behind the lip), the tongue lower
# and back, the inside darker the deeper it is (mouth_inside.py); with VOWELS (a folder with weights.json and fix.npz: made against
# photos of the person saying the vowels) the vowels' corrective shapes and the vowels as those mixes; then the lips' shape and the
# rims. The closed mouth is not touched. MOUTH=0 leaves the VRM as exported.
mouth() {
  [ "${MOUTH:-1}" = 0 ] && return
  cp "$1" "$1.before"   # the closed mouth is kept as it was (keep_closed.py puts back the texels it shows)
  LOWER_DROP=${LOWER_DROP:-2} TEETH_BACK=${TEETH_BACK:-0} TONGUE_BACK=${TONGUE_BACK:-5} TONGUE_SHADE=${TONGUE_SHADE:-0.75} $PY $PL/mouth_inside.py "$1" "$1.tmp" | q "^MOUTH_INSIDE (teeth|head 0)"; mv "$1.tmp" "$1"
  [ "${LIP_CORNER_PAINT:-1}" = 0 ] && local CORNER_R=0 POCKET=0
  CORNER_SHADE=${CORNER_SHADE:-0} CORNER_R=${CORNER_R:-45} POCKET=${POCKET:-4} $PY $PL/lip_inner_paint.py "$1" "$1.tmp" "$O" | q "^LIP_INNER"; mv "$1.tmp" "$1"   # the lips' inner sides as lip (no streaks or band)
  if [ "${CLEAN:-1}" = 1 ]; then $PY $PL/lip_clean.py "$1" "$1.tmp" "$O" | q "^LIP_CLEAN lips"; mv "$1.tmp" "$1"; fi   # the lips' texture clean (round outline, no speckles or smear)
  if [ "${SHAPE:-1}" = 1 ]; then $PY $PL/lip_shape.py "$1" "$1.tmp" "$O" | q "^LIP_SHAPE"; mv "$1.tmp" "$1"; fi   # the lips' outline: thinner, an even taper to the corners
  if [ -n "$VOWELS" ] && [ -f "$VOWELS/weights.json" ]; then
    if [ -f "$VOWELS/fix.npz" ]; then $PY $PL/add_targets.py "$1" "$1.tmp" "$VOWELS/fix.npz" | q "^ADD_TARGETS"; mv "$1.tmp" "$1"; fi
    $PY $PL/vowels.py "$1" "$1.tmp" "$VOWELS/weights.json" | q "^VOWELS"; mv "$1.tmp" "$1"
    $PY $PL/lip_rim_smooth.py "$1" "$1.tmp" "$O" | q "^LIP_RIM"; mv "$1.tmp" "$1"   # the inner rims even on the vowels (no saw)
    if [ "${SYM:-0}" = 1 ]; then $PY $PL/mouth_sym.py "$1" "$1.tmp" "$O" | q "^MOUTH_SYM"; mv "$1.tmp" "$1"; fi   # the vowels open evenly (not aslant)
    if [ "${TUCK:-0}" = 1 ]; then $PY $PL/lip_tuck.py "$1" "$1.tmp" "$O" | q "^LIP_TUCK [UL]"; mv "$1.tmp" "$1"; fi   # the inner sides stay tucked in
    if [ "${ROUND:-1}" = 1 ]; then $PY $PL/lip_round.py "$1" "$1.tmp" "$O" | q "^LIP_ROUND"; mv "$1.tmp" "$1"; fi   # the lower lip round on o/u (no point)
    $PY $PL/corner_hold.py "$1" "$1.tmp" "$O" | q "^CORNER_HOLD"; mv "$1.tmp" "$1"
  fi
  if [ "${MIRROR:-1}" = 1 ]; then $PY $PL/mirror_mouth.py "$1" "$1.tmp" "$O" | q "^MIRROR_MOUTH"; mv "$1.tmp" "$1"; fi   # the mouth the same on both sides (shape, moves, texture)
  if [ "${ZIP:-1}" = 1 ]; then $PY $PL/lip_zip.py "$1" "$1.tmp" "$O" | q "^LIP_ZIP"; mv "$1.tmp" "$1"; fi   # the closed lips' seam shut where the upper edge stood above the lower one (no slit)
  if [ -n "$MOUTH_SU$MOUTH_SL$MOUTH_SX$MOUTH_PH" ]; then SU=${MOUTH_SU:-1} SL=${MOUTH_SL:-1} SX=${MOUTH_SX:-1} SXR=${MOUTH_SXR:-14} PH=${MOUTH_PH:-0} LOW_TAPER=${MOUTH_LOW_TAPER:-} CSM=${MOUTH_CSM:-0} $PY $PL/mouth_reshape.py "$1" "$1.tmp" "$O" | q "^MOUTH_RESHAPE"; mv "$1.tmp" "$1"; fi   # the lips' heights over the seam scaled
  if [ "${CORNER_KEYS:-1}" = 1 ]; then $PY $PL/corner_key_smooth.py "$1" "$1.tmp" "$O" | q "^CORNER_KEY_SMOOTH"; mv "$1.tmp" "$1"; fi   # the mouth keys evened round the corners (no staircase when opened)
  if [ "${RIM_REST:-1}" = 1 ]; then $PY $PL/lip_rim_rest.py "$1" "$1.tmp" "$O" | q "^LIP_RIM_REST"; mv "$1.tmp" "$1"; fi   # the inner rims smooth toward the corners (open mouths: no bumpy lip line)
  $PY $PL/lip_subdivide.py "$1" "$1.tmp" "$O" | q "^LIP_SUBDIVIDE"; mv "$1.tmp" "$1"   # every morph target gets the same rule
  if [ "${RIM_CURVE:-1}" = 1 ]; then $PY $PL/lip_rim_curve.py "$1" "$1.tmp" "$O" | q "^LIP_RIM_CURVE"; mv "$1.tmp" "$1"; fi   # the rims' new vertices on a curve, not the edges' middles
  # LIP_LEVELS=2: split once more (LIP_CURVE=1: onto curves; the open mouth's edge, a fold inside the lips, to ~1 mm steps)
  if [ "${LIP_LEVELS:-1}" = 2 ]; then $PY $PL/lip_subdivide.py "$1" "$1.tmp" "$O" | q "^LIP_SUBDIVIDE"; mv "$1.tmp" "$1"; fi
  if [ "${LIP_SMOOTH:-0}" = 1 ]; then $PY $PL/lip_inner_smooth.py "$1" "$1.tmp" "$O" | q "^LIP_INNER_SMOOTH"; mv "$1.tmp" "$1"; fi   # the hidden inner sides evened (no small steps on the open edge)
  if [ "${LIP_FINISH:-0}" = 1 ]; then $PY $PL/lip_finish.py "$1" "$1.tmp" "$O" | q "^LIP_FINISH"; mv "$1.tmp" "$1"; fi   # creases, seam and corner shadow, lip and face roughness
  # the lips drawn anew over everything above (none of the input's lip texture left: our outline, colour, creases and seam;
  # lip_draw.py). After every step that moves the mouth, since it paints on the finished shape (the model as it comes to the
  # drawing is kept in out/, so the lips can be redrawn alone: lip_draw.py out/mouth_before_draw.vrm ...)
  if [ "${LIP_DRAW:-0}" = 1 ]; then cp "$1" "$O/mouth_before_draw.vrm"; $PY $PL/lip_draw.py "$1" "$1.tmp" "$O" | q "^LIP_DRAW"; mv "$1.tmp" "$1"; fi
  # the eyelids' finish: the eye opening's rings subdivided, the lower lid's wet pink margin
  if [ "${LID_SUBDIV:-0}" = 1 ]; then $PY $LIDSUB_PY "$1" "$1.tmp" | q "^\[EYELID_SUBDIV\]"; mv "$1.tmp" "$1"; fi
  if [ "${WATERLINE:-0}" = 1 ]; then $PY $WATERLINE_PY "$1" "$1.tmp" | q "^saved|faces"; mv "$1.tmp" "$1"; fi
  if [ "${KEEP:-0}" = 1 ]; then $PY $PL/keep_closed.py "$1.before" "$1" "$1.tmp" "$O" | q "^KEEP_CLOSED"; mv "$1.tmp" "$1"; fi; rm -f "$1.before"
}

# after the mouth: NOSE_HOLD=1 the mouth's and the vowels' keys leave the nose still; SKIN_TONE="aR,gR aG,gG aB,gB" the skin's colour
# taken to a portrait's (skin_tone_fit.py fits it); SHINE_CLEAN="x,y,rx,ry,dx,dy ..." a highlight baked into the skin painted out
steps_after_mouth() {
  if [ "${NOSE_HOLD:-0}" = 1 ]; then $PY $PL/nose_hold.py "$1" "$1.tmp" | q "^NOSE_HOLD|rror"; mv "$1.tmp" "$1"; fi
  if [ -n "$SKIN_TONE" ]; then $PY $PL/skin_tone.py "$1" "$1.tmp" "$SKIN_TONE" "$O/mouthfit/lip_mask.npy" "${SKIN_TONE_LIPS:-}" | q "^SKIN_TONE|rror"; mv "$1.tmp" "$1"; fi
  if [ -n "$SHINE_CLEAN" ]; then $PY $PL/shine_clean.py "$1" "$1.tmp" "$SHINE_CLEAN" | q "^SHINE_CLEAN|rror"; mv "$1.tmp" "$1"; fi
  return 0
}
