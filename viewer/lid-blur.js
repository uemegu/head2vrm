// Softens the lower lid's edge against the eyeball.
//
// The lid skin and the eyeball are two opaque meshes, so where the lid crosses the iris the picture changes in one
// pixel: the edge reads as a cut-out line. A real lower lid meets the eye through a tear meniscus about 0.27-0.29 mm
// high (Contact Lens & Anterior Eye 2025), so the change spreads over a few tenths of a millimetre.
// Production digital humans soften this seam in screen space: Unity's Digital Human package (The Heretic, Enemies)
// blurs the colour buffer in a strip of mesh around the eyelids (ColorBufferBlurPass) and blurs normals and
// roughness across the lid/eye seam (NormalBufferBlurPass, its "tearline"); MetaHuman uses a similar blur mesh.
// Here: a thin strip along the visible lower edge, a few tenths of a mm onto the skin and onto the eyeball, drawn
// with three.js's transmission, which shows the opaque scene behind it from a mip-mapped copy. The mip level is set
// per pixel from a blur width in mm, so the softening keeps its physical size at any zoom.
//
// The strip is skinned to the same skeleton and morph targets as the face ('Human'): each vertex copies the
// triangle under it (barycentric weights), and the vertices on the eyeball copy the lid edge's point, so the strip
// moves with blinks, smiles and squints. It lives directly under the scene (not inside the model), so the viewer's
// model-wide material swaps leave it alone; with the skin's own bind matrix and attached binding it lands where the
// skin is whatever its own transform.
import * as THREE from 'three';

export const lidBlur = { value: 1 };          // strength 0..1 (panel slider)
export const lidBlurMM = { value: 0.15 };     // blur radius in mm on the face (about the tear meniscus height)
export const lidShade = { value: 1 };         // how much of the measured shade is applied (fixed when the strip is built)

const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// rows across the edge, in metres of world height from the visible edge (negative = onto the lid skin, positive =
// onto the eyeball); the strip's opacity on each row (full over the seam, nothing at the strip's own borders) and the
// shade it gives the blurred copy there. Measured on the Tripo eye (lidprofile.py): the lid just below the edge is
// darker than the skin further down (L* -8.6 at 0.2 mm, -4.8 at 0.4 mm), and the white is shaded where it meets the
// lid (no step to the skin); a rendered lid had a one-step edge and a white brighter than the skin up to the lid.
// The shade aims at about half of Tripo's (its low-resolution image widens every ramp).
const ROWS = [-0.00070, -0.00045, -0.00025, -0.00010, -0.00002, 0.00008, 0.00022, 0.00040, 0.00062, 0.00090];
const ROW_ALPHA = [0.0, 0.85, 0.95, 1.0, 1.0, 1.0, 1.0, 0.85, 0.55, 0.0];
// rgb multiplier per row. On the lid the band just below the edge is darker than the skin and leans rose (less yellow):
// Tripo's eye measures L* -4, b* -1.5 at 0.2-0.4 mm below the white (lidprofile.py); the lid's lit top edge had come
// out lighter than the skin (+2..+4) for want of the shadow of the eyeball and lashes. On the eye: a grey shade.
const ROW_TINT = [[1, 1, 1], [0.90, 0.86, 0.86], [0.84, 0.79, 0.79], [0.84, 0.79, 0.79], [0.82, 0.78, 0.78],
  [0.80, 0.80, 0.80], [0.83, 0.83, 0.83], [0.87, 0.87, 0.87], [0.91, 0.91, 0.91], [1, 1, 1]];
const NCOL = 64;

function worldTriangles(mesh, centres, reach) {      // triangles near the eyes in their current world position, with vertex ids
  const g = mesh.geometry, idx = g.index ? g.index.array : null, n = g.attributes.position.count;
  const world = new Array(n), w = new THREE.Vector3();
  for (let i = 0; i < n; i++) { mesh.getVertexPosition(i, w); world[i] = w.clone().applyMatrix4(mesh.matrixWorld); }
  const pos = [], ids = [];
  const tris = idx ? idx.length : n;
  for (let t = 0; t < tris; t += 3) {
    const ia = idx ? idx[t] : t, ib = idx ? idx[t + 1] : t + 1, ic = idx ? idx[t + 2] : t + 2;
    if (!centres.some((e) => world[ia].distanceTo(e) < reach)) continue;
    pos.push(...world[ia].toArray(), ...world[ib].toArray(), ...world[ic].toArray());
    ids.push(ia, ib, ic);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  const m = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
  m.updateMatrixWorld();
  m.userData.ids = ids;
  return m;
}

export function createLidBlur(vrm, scene, renderer) {
  let skin = null, eyes = null;
  vrm.scene.traverse((o) => {
    if (!o.isMesh) return;
    if (o.name === 'Human' || o.parent?.name === 'Human') skin = o;   // a face on its own maps: the mesh has two parts under a group; the last is the face, and it shares the vertices
    else if (/high-poly/i.test(o.name)) eyes = o;
  });
  if (!skin || !eyes || !skin.isSkinnedMesh) return null;
  skin.updateMatrixWorld(true);
  skin.skeleton.update();

  // each eye's cornea apex
  const p = eyes.geometry.attributes.position, w = new THREE.Vector3(), pts = [];
  for (let i = 0; i < p.count; i++) { eyes.getVertexPosition(i, w); pts.push(w.clone().applyMatrix4(eyes.matrixWorld)); }
  const xs = pts.map((q) => q.x), mid = (Math.min(...xs) + Math.max(...xs)) / 2;
  const apex = (f) => pts.filter(f).reduce((m, q) => (q.z > m.z ? q : m));
  const sides = [{ c: apex((q) => q.x < mid), key: 'right' }, { c: apex((q) => q.x >= mid), key: 'left' }];

  const skinRay = worldTriangles(skin, sides.map((s) => s.c), 0.03);
  const eyeRay = worldTriangles(eyes, sides.map((s) => s.c), 0.03);
  const rc = new THREE.Raycaster(), down = new THREE.Vector3(0, 0, -1), from = new THREE.Vector3();
  const hit = (x, y, objs) => { rc.set(from.set(x, y, 0.6), down); return rc.intersectObjects(objs, false)[0]; };
  const isEye = (x, y) => hit(x, y, [skinRay, eyeRay])?.object === eyeRay;

  // geometry space of the face mesh <- world, for vertices bound to one bone
  const G = skin.geometry, P0 = G.attributes.position, SI = G.attributes.skinIndex, SW = G.attributes.skinWeight;
  const morphs = G.morphAttributes.position || [];
  const infl = skin.morphTargetInfluences || [];
  const boneOf = (v) => { let best = 0, bw = -1; for (let k = 0; k < 4; k++) { const wk = SW.getComponent(v, k); if (wk > bw) { bw = wk; best = SI.getComponent(v, k); } } return best; };
  const skinMatrix = (bone) => {            // world = this * geometry position (attached binding)
    const b = skin.skeleton.bones[bone];
    return new THREE.Matrix4().copy(skin.matrixWorld).multiply(skin.bindMatrixInverse)
      .multiply(new THREE.Matrix4().multiplyMatrices(b.matrixWorld, skin.skeleton.boneInverses[bone])).multiply(skin.bindMatrix);
  };

  const pos = [], nrm = [], col = [], sIdx = [], sWgt = [], mDelta = morphs.map(() => []), index = [];
  const toCam = new THREE.Vector3(0, 0, 1);

  for (const { c, key } of sides) {
    // the visible lower edge: down each column from the eye to the first skin
    const cols = [];
    for (let x = c.x - 0.017; x <= c.x + 0.017; x += 0.00025) {
      let y0 = null;
      for (const dy of [0, 0.001, -0.001, 0.002, -0.002, 0.003]) if (isEye(x, c.y + dy)) { y0 = c.y + dy; break; }
      if (y0 === null) continue;
      let top = y0, bot = y0 - 0.012;
      if (isEye(x, bot)) continue;
      for (let k = 0; k < 16; k++) { const m = (top + bot) / 2; if (isEye(x, m)) top = m; else bot = m; }
      cols.push({ x, y: (top + bot) / 2 });
    }
    if (cols.length < 16) continue;
    const toMid = Math.sign(-c.x) || 1;                  // towards the nose
    cols.sort((a, b) => (b.x - a.x) * toMid);            // inner corner first
    const ys = cols.map((q) => q.y);
    for (let pass = 0; pass < 3; pass++) { const t = ys.slice(); for (let i = 1; i < ys.length - 1; i++) ys[i] = 0.25 * t[i - 1] + 0.5 * t[i] + 0.25 * t[i + 1]; }
    const xa = cols[0].x, xb = cols[cols.length - 1].x;
    const edgeY = (x) => {                               // smoothed edge height at x
      const f = (x - xa) / (xb - xa) * (cols.length - 1), i = Math.max(0, Math.min(cols.length - 2, Math.floor(f))), u = f - i;
      return ys[i] * (1 - u) + ys[i + 1] * u;
    };

    const base = pos.length / 3, grid = [];
    for (let i = 0; i < NCOL; i++) {
      const s = i / (NCOL - 1), x = xa + (xb - xa) * s, ye = edgeY(x);
      const endFade = smoothstep(0.0, 0.06, s) * (1 - smoothstep(0.94, 1.0, s));
      // the lid edge's own point: skin just below the edge
      const he = hit(x, ye - 0.00002, [skinRay]) || hit(x, ye - 0.00006, [skinRay]);
      const row = [];
      for (let r = 0; r < ROWS.length; r++) {
        const onSkin = ROWS[r] < 0;
        const h = onSkin ? hit(x, ye + ROWS[r], [skinRay]) : hit(x, ye + ROWS[r], [eyeRay]);
        const src = onSkin ? h : he;                      // whose deformation this vertex follows
        if (!h || !src) { row.push(-1); continue; }
        const ids = skinRay.userData.ids, f = src.faceIndex * 3, tri = [ids[f], ids[f + 1], ids[f + 2]];
        const bc = src.barycoord;
        const bone = boneOf(tri[0]);
        const Minv = skinMatrix(bone).invert();
        // morph displacement of the followed point (geometry space) and its current contribution
        const d = morphs.map((ma) => new THREE.Vector3(
          bc.x * ma.getX(tri[0]) + bc.y * ma.getX(tri[1]) + bc.z * ma.getX(tri[2]),
          bc.x * ma.getY(tri[0]) + bc.y * ma.getY(tri[1]) + bc.z * ma.getY(tri[2]),
          bc.x * ma.getZ(tri[0]) + bc.y * ma.getZ(tri[1]) + bc.z * ma.getZ(tri[2])));
        const now = new THREE.Vector3();
        d.forEach((v, k) => now.addScaledVector(v, infl[k] || 0));
        // the vertex: the hit point a hair towards the camera, in geometry space, minus the morphs now applied
        const wp = h.point.clone().addScaledVector(toCam, 0.00004);
        const gp = wp.applyMatrix4(Minv).sub(now);
        row.push(pos.length / 3);
        pos.push(gp.x, gp.y, gp.z);
        const gn = toCam.clone().transformDirection(Minv);
        nrm.push(gn.x, gn.y, gn.z);
        const t = ROW_TINT[r].map((v) => 1 - (1 - v) * lidShade.value);
        col.push(t[0], t[1], t[2], ROW_ALPHA[r] * endFade);
        sIdx.push(bone, 0, 0, 0); sWgt.push(1, 0, 0, 0);
        d.forEach((v, k) => mDelta[k].push(v.x, v.y, v.z));
      }
      grid.push(row);
    }
    for (let i = 0; i < NCOL - 1; i++) for (let r = 0; r < ROWS.length - 1; r++) {
      const a = grid[i][r], b = grid[i + 1][r], cc = grid[i][r + 1], dd = grid[i + 1][r + 1];
      if (a >= 0 && b >= 0 && cc >= 0 && dd >= 0) index.push(a, b, cc, b, dd, cc);
    }
    sides.find((s) => s.key === key).range = [base, pos.length / 3];
  }
  skinRay.geometry.dispose(); eyeRay.geometry.dispose();
  if (!index.length) return null;

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
  geom.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(sIdx, 4));
  geom.setAttribute('skinWeight', new THREE.Float32BufferAttribute(sWgt, 4));
  geom.morphAttributes.position = mDelta.map((a) => new THREE.Float32BufferAttribute(a, 3));
  geom.morphTargetsRelative = true;
  geom.setIndex(index);

  const uni = { uBlurMM: lidBlurMM, uStrength: lidBlur, uViewW: { value: 1 } };
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff, metalness: 0, roughness: 0.5, ior: 1.5, thickness: 0, transmission: 1, specularIntensity: 0,
    transparent: true, vertexColors: true, depthWrite: false, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4,
  });
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uni);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform float uBlurMM;\nuniform float uStrength;\nuniform float uViewW;\nfloat lidBlurLod = 0.0;')
      .replace('#include <transmission_pars_fragment>', THREE.ShaderChunk.transmission_pars_fragment.replace(
        'float lod = log2( transmissionSamplerSize.x ) * applyIorToRoughness( roughness, ior );',
        'float lod = lidBlurLod;'))
      .replace('#include <color_fragment>', `#include <color_fragment>
        {
          // blur radius: uBlurMM on the face, in pixels of the transmission copy -> mip level
          float pxWorld = max( length( fwidth( vWorldPosition ) ) * 0.70710678, 1e-7 );
          float rPx = uBlurMM * 0.001 / pxWorld * transmissionSamplerSize.x / uViewW;
          lidBlurLod = log2( max( rPx, 1.0 ) );
          diffuseColor.a *= uStrength;
        }`);
  };
  mat.customProgramCacheKey = () => 'lid-blur-v2';

  const mesh = new THREE.SkinnedMesh(geom, mat);
  mesh.name = 'lid-blur';
  mesh.bind(skin.skeleton, skin.bindMatrix);
  mesh.morphTargetInfluences = skin.morphTargetInfluences;      // the same array: every expression is followed
  mesh.morphTargetDictionary = skin.morphTargetDictionary;
  mesh.frustumCulled = false;
  mesh.castShadow = mesh.receiveShadow = false;
  mesh.renderOrder = 4;
  const size = new THREE.Vector2();
  mesh.onBeforeRender = (r) => { uni.uViewW.value = r.getDrawingBufferSize(size).x; };
  scene.add(mesh);
  // three.js draws the opaque scene again into the copy the strip samples; at half resolution that costs about half
  // (the strip only shows it blurred, so the coarser copy does not show). Nothing else in the viewer uses transmission.
  const prevScale = renderer.transmissionResolutionScale;
  renderer.transmissionResolutionScale = 0.5;

  const em = vrm.expressionManager;
  const baseBlink = Math.max(em?.getValue('blink') ?? 0, em?.getValue('eyeBlinkLeft') ?? 0, em?.getValue('eyeBlinkRight') ?? 0);
  const update = () => {
    // closed eyes keep their look: the strip fades out as the lids close (both eyes share one mesh)
    const b = Math.max(em?.getValue('blink') ?? 0, em?.getValue('eyeBlinkLeft') ?? 0, em?.getValue('eyeBlinkRight') ?? 0,
      em?.getValue('blinkLeft') ?? 0, em?.getValue('blinkRight') ?? 0);
    const open = 1 - smoothstep(baseBlink + 0.08, baseBlink + 0.40, b);
    mesh.visible = lidBlur.value * open > 0.005;
    mat.opacity = open;
  };
  update();
  return {
    mesh, update,
    dispose() { mesh.removeFromParent(); geom.dispose(); mat.dispose(); renderer.transmissionResolutionScale = prevScale; },
  };
}
