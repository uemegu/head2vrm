// Soft anatomical transition at the eye-skin boundary (UE Digital Humans caruncle + concave tear-meniscus & lid-rim occlusion):
// 1. Inner & outer canthus mucosal films on the eyeball so sclera corners melt into the lids instead of ending in sharp points.
// 2. Concave 3D lower tear-meniscus & mucosal-feather ribbon physically bridging the Z-gap between the lower eyelid crest and
//    the eyeball surface (warm mucosal-sclera blend on whites; crystal-clear wet specular glint + zero milky haze over the iris).
// 3. Delicate upper-lid margin & lash-root contact shadow feathering the upper skin-to-eyeball silhouette edge.
// All meshes hang on the head bone and fade out smoothly per eye during blinks so closed eyelids remain 100% clean.
import * as THREE from 'three';
const lowerLid = { value: 0.72 };   // the lower lid's film strength

export const eyeCorner = { value: 1 };   // strength, 0 = off (previous look)

const COLOR = new THREE.Color(0.82, 0.40, 0.40);
const REACH = 0.035;                     // triangles this close to an eye take part in the ray casts

const smoothstep = (e0, e1, x) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};

function frozen(mesh, centres) {          // the triangles near the eyes in their current world position
  const g = mesh.geometry, idx = g.index ? g.index.array : null, n = g.attributes.position.count;
  const world = new Array(n), w = new THREE.Vector3();
  for (let i = 0; i < n; i++) { mesh.getVertexPosition(i, w); world[i] = w.clone().applyMatrix4(mesh.matrixWorld); }
  const pos = [];
  const tris = idx ? idx.length : n;
  for (let t = 0; t < tris; t += 3) {
    const a = world[idx ? idx[t] : t], b = world[idx ? idx[t + 1] : t + 1], c = world[idx ? idx[t + 2] : t + 2];
    if (!centres.some((e) => a.distanceTo(e) < REACH)) continue;
    pos.push(...a.toArray(), ...b.toArray(), ...c.toArray());
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  const m = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
  m.updateMatrixWorld();
  return m;
}

export function createEyeCorner(vrm, scene) {
  let skin = null, eyes = null;
  vrm.scene.traverse((o) => {
    if (!o.isMesh) return;
    if (o.name === 'Human' || o.parent?.name === 'Human') skin = o;   // a face on its own maps: the mesh has two parts under a group; the last is the face, and it shares the vertices
    else if (/high-poly/i.test(o.name)) eyes = o;
  });
  const head = vrm.humanoid.getRawBoneNode('head');
  if (!skin || !eyes || !head) return null;

  // Measure resting blink level at creation time so blink fade triggers strictly above rest blink
  const em0 = vrm.expressionManager;
  const baseBlink = Math.max(em0?.getValue('blink') ?? 0, em0?.getValue('eyeBlinkLeft') ?? 0, em0?.getValue('eyeBlinkRight') ?? 0);

  // each eye's front-most point (the cornea's apex)
  const p = eyes.geometry.attributes.position, w = new THREE.Vector3(), pts = [];
  for (let i = 0; i < p.count; i++) { eyes.getVertexPosition(i, w); pts.push(w.clone().applyMatrix4(eyes.matrixWorld)); }
  const xs = pts.map((q) => q.x);
  const mid = (Math.min(...xs) + Math.max(...xs)) / 2;
  const apex = (f) => pts.filter(f).reduce((m, q) => (q.z > m.z ? q : m));
  const sides = [
    { c: apex((q) => q.x < mid), toMid: 1, sideKey: 'right' },
    { c: apex((q) => q.x >= mid), toMid: -1, sideKey: 'left' },
  ];

  const skinRay = frozen(skin, sides.map((s) => s.c)), eyeRay = frozen(eyes, sides.map((s) => s.c));
  const rc = new THREE.Raycaster(), down = new THREE.Vector3(0, 0, -1), from = new THREE.Vector3();
  const hit = (x, y, objects = [skinRay, eyeRay]) => { rc.set(from.set(x, y, 0.5), down); return rc.intersectObjects(objects, false)[0]; };
  const isEye = (x, y) => hit(x, y)?.object === eyeRay;

  const cornerMat = new THREE.MeshPhysicalMaterial({
    color: COLOR, roughness: 0.3, transparent: true, vertexColors: true, depthWrite: false,
    side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2,
  });

  const cornerFilms = [];
  const rimEntries = [];   // { mesh, mat, sideKey, kind: 'lower'|'upper' }

  const buildCornerFilm = (anchor, dirX, W, H, rx, ry, alphaScale, rgb, sideKey) => {
    const NX = 36, NY = 28;
    const id = new Int32Array(NX * NY).fill(-1), pos = [], col = [], index = [];
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
      const x = anchor.x - dirX * W * (i / (NX - 1)) + dirX * 0.0008, y = anchor.y + H * (j / (NY - 1) - 0.5);
      const h = hit(x, y, [eyeRay]);
      if (!h) continue;
      const n = h.face.normal.clone();
      if (n.z < 0) n.negate();
      const q = h.point.clone().addScaledVector(n, 0.00005);
      const d = Math.hypot((x - anchor.x) / rx, (y - anchor.y) / ry);
      id[j * NX + i] = pos.length / 3;
      pos.push(q.x, q.y, q.z);
      col.push(rgb[0], rgb[1], rgb[2], Math.pow(Math.max(0, 1 - d), 1.05) * alphaScale);
    }
    for (let j = 0; j < NY - 1; j++) for (let i = 0; i < NX - 1; i++) {
      const a = id[j * NX + i], b = id[j * NX + i + 1], cc = id[(j + 1) * NX + i], d = id[(j + 1) * NX + i + 1];
      if (a >= 0 && b >= 0 && cc >= 0 && d >= 0) index.push(a, b, cc, b, d, cc);
    }
    if (!index.length) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
    geometry.setIndex(index);
    geometry.computeVertexNormals();
    const mat = cornerMat.clone();
    const film = new THREE.Mesh(geometry, mat);
    film.name = 'eye-corner-pink';
    film.renderOrder = 4;
    film.frustumCulled = false;
    scene.add(film);
    head.attach(film);
    cornerFilms.push({ mesh: film, mat, sideKey });
  };

  for (const { c, toMid, sideKey } of sides) {
    // Scan across the eye opening to measure exact visible lower & upper eyelid silhouette edges!
    const cols = [];
    for (let x = c.x - 0.016; x <= c.x + 0.016; x += 0.00024) {
      // Find an eye pixel near c.y (scan vertically +-2.5mm in case corner is tilted above/below c.y)
      let yMid = null;
      for (const dy of [0, 0.0008, -0.0008, 0.0016, -0.0016, 0.0024, -0.0024]) {
        if (isEye(x, c.y + dy)) { yMid = c.y + dy; break; }
      }
      if (yMid === null) continue;
      let loTop = yMid, loBot = yMid - 0.012;
      if (isEye(x, loBot)) continue;
      for (let k = 0; k < 14; k++) { const m = (loTop + loBot) / 2; if (isEye(x, m)) loTop = m; else loBot = m; }
      let upBot = yMid, upTop = yMid + 0.012;
      if (isEye(x, upTop)) continue;
      for (let k = 0; k < 14; k++) { const m = (upBot + upTop) / 2; if (isEye(x, m)) upBot = m; else upTop = m; }
      cols.push({ x, yLow: 0.5 * (loTop + loBot), yUp: 0.5 * (upBot + upTop) });
    }
    if (cols.length < 12) continue;

    // Sort columns from inner corner (s=0) to outer corner (s=1)
    cols.sort((a, b) => (b.x - a.x) * toMid);
    const innerCol = cols[0], outerCol = cols[cols.length - 1];

    // 1. Inner & Outer Canthus Mucosal Pocket Films
    buildCornerFilm(new THREE.Vector3(innerCol.x, innerCol.yLow + 0.0009, 0), toMid, 0.0075, 0.006, 0.0055, 0.0032, 0.88, [1.0, 1.0, 1.0], sideKey);
    buildCornerFilm(new THREE.Vector3(outerCol.x, outerCol.yLow + 0.0007, 0), -toMid, 0.0046, 0.0042, 0.0034, 0.0023, 0.52, [0.90, 0.88, 0.86], sideKey);

    // Smooth yLow and yUp profiles slightly along columns so raycast grid never picks up micro-triangle steps
    const N = cols.length;
    const yLowS = cols.map((q) => q.yLow), yUpS = cols.map((q) => q.yUp);
    for (let pass = 0; pass < 3; pass++) {
      const tl = yLowS.slice(), tu = yUpS.slice();
      for (let i = 1; i < N - 1; i++) {
        yLowS[i] = 0.25 * tl[i - 1] + 0.5 * tl[i] + 0.25 * tl[i + 1];
        yUpS[i] = 0.25 * tu[i - 1] + 0.5 * tu[i] + 0.25 * tu[i + 1];
      }
    }

    // 2. Concave 3D Lower Tear-Meniscus & Mucosal-Feather Bridge Ribbon (NY = 9 rows spanning skin -> Z-bridge -> eyeball!)
    {
      const NY = 9;
      const vSteps = [-0.00075, -0.00042, -0.00018, -0.00004, 0.00008, 0.00022, 0.00040, 0.00062, 0.00088];
      const id = new Int32Array(N * NY).fill(-1), pos = [], nrm = [], col = [], index = [];
      for (let i = 0; i < N; i++) {
        const s = i / (N - 1);
        const x = cols[i].x, yl = yLowS[i];
        const hSkinLo = hit(x, yl - 0.00075, [skinRay]) || hit(x, yl - 0.00035, [skinRay]);
        const hSkinRim = hit(x, yl - 0.00014, [skinRay]) || hSkinLo;
        const hEyeRim = hit(x, yl + 0.00016, [eyeRay]) || hit(x, yl + 0.00040, [eyeRay]);
        const hEyeHi = hit(x, yl + 0.00088, [eyeRay]) || hEyeRim;
        if (!hSkinLo || !hSkinRim || !hEyeRim || !hEyeHi) continue;

        // Horizontal iris proximity (c.x is cornea/iris center; iris radius ~5.7mm):
        // Over brown iris, diffuse tint on the eyeball drops to zero so iris stays deep & clear (FACE_CHECKLIST E21),
        // while keeping the skin-edge anti-aliased feather + glossy concave wet meniscus reflection!
        const irisCover = 1.0 - smoothstep(0.76, 1.08, Math.abs(x - c.x) / 0.0057);
        const endFade = smoothstep(0.02, 0.14, s) * (1.0 - smoothstep(0.84, 0.98, s));

        const pSkin0 = hSkinLo.point.clone().addScaledVector(new THREE.Vector3(0, 0.15, 0.99), 0.00006);
        const pSkin1 = hSkinRim.point.clone().addScaledVector(new THREE.Vector3(0, 0.25, 0.97), 0.00008);
        const pEye0 = hEyeRim.point.clone().addScaledVector(new THREE.Vector3(0, 0.15, 0.99), 0.00009);
        const pEye1 = hEyeHi.point.clone().addScaledVector(new THREE.Vector3(0, 0.10, 0.99), 0.00005);
        pEye0.z = Math.max(pEye0.z, Math.min(pSkin1.z, pEye0.z + 0.00025));

        for (let j = 0; j < NY; j++) {
          const dy = vSteps[j];
          const q = new THREE.Vector3();
          // Forward-facing soft normal so overhead studio sun NEVER turns the meniscus into a bright white wire!
          const vn = new THREE.Vector3(0, 0.12, 0.993).normalize();
          let r, g, b, a;
          if (j <= 3) {
            const u = j / 3;
            q.lerpVectors(pSkin0, pSkin1, u);
            q.y = yl + dy;
            // Softly shaded mucosal rose-taupe matching the shaded lower eyelid rim (zero bright highlight band)
            const kI = irisCover * smoothstep(0.35, 1.0, u);
            r = 0.50 * (1 - kI) + 0.22 * kI;
            g = 0.26 * (1 - kI) + 0.11 * kI;
            b = 0.22 * (1 - kI) + 0.09 * kI;
            a = smoothstep(0.0, 1.0, u) * (0.48 - 0.16 * irisCover) * endFade;
          } else if (j <= 5) {
            const u = (j - 3) / 3;
            q.lerpVectors(pSkin1, pEye0, u);
            q.y = yl + dy;
            q.z += 0.00005 * Math.sin(Math.PI * u);
            const sclR = 0.48, sclG = 0.25, sclB = 0.22;
            const iriR = 0.055, iriG = 0.028, iriB = 0.024;
            const kI = irisCover * smoothstep(0.05, 0.65, u);
            r = sclR * (1 - kI) + iriR * kI;
            g = sclG * (1 - kI) + iriG * kI;
            b = sclB * (1 - kI) + iriB * kI;
            const aScl = 0.50 * (1 - 0.28 * u);
            const aIri = 0.28 * (1 - 0.65 * u);
            a = (aScl * (1 - irisCover) + aIri * irisCover) * endFade;
          } else {
            const u = (j - 5) / 3;
            q.lerpVectors(pEye0, pEye1, u);
            q.y = yl + dy;
            r = 0.54 * (1 - irisCover) + 0.04 * irisCover;
            g = 0.30 * (1 - irisCover) + 0.02 * irisCover;
            b = 0.27 * (1 - irisCover) + 0.018 * irisCover;
            const aBase = 0.36 * (1 - 0.85 * irisCover);
            a = aBase * Math.pow(Math.max(0, 1 - u), 1.5) * endFade;
          }
          id[j * N + i] = pos.length / 3;
          pos.push(q.x, q.y, q.z);
          nrm.push(vn.x, vn.y, vn.z);
          col.push(r, g, b, a);
        }
      }
      for (let j = 0; j < NY - 1; j++) for (let i = 0; i < N - 1; i++) {
        const a = id[j * N + i], b = id[j * N + i + 1], cc = id[(j + 1) * N + i], d = id[(j + 1) * N + i + 1];
        if (a >= 0 && b >= 0 && cc >= 0 && d >= 0) index.push(a, b, cc, b, d, cc);
      }
      if (index.length) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
        geom.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
        geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
        geom.setIndex(index);
        const lowMat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff, roughness: 0.24, specularIntensity: 0.32,
          transparent: true, vertexColors: true, depthWrite: false,
          side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -3,
        });
        const mesh = new THREE.Mesh(geom, lowMat);
        mesh.name = 'eye-lower-meniscus';
        mesh.renderOrder = 5;
        mesh.frustumCulled = false;
        scene.add(mesh);
        head.attach(mesh);
        rimEntries.push({ mesh, mat: lowMat, sideKey, kind: 'lower' });
      }
    }

    // 3. Delicate Upper-Lid Margin & Lash-Root Contact Softener Ribbon (NY = 5 rows across upper lid silhouette!)
    {
      const NY = 5;
      const uSteps = [0.00024, 0.00004, -0.00010, -0.00030, -0.00060];
      const id = new Int32Array(N * NY).fill(-1), pos = [], col = [], index = [];
      for (let i = 0; i < N; i++) {
        const s = i / (N - 1);
        const x = cols[i].x, yu = yUpS[i];
        const hSkinUp = hit(x, yu + 0.00022, [skinRay]) || hit(x, yu + 0.00045, [skinRay]);
        const hEyeUp0 = hit(x, yu - 0.00014, [eyeRay]) || hit(x, yu - 0.00035, [eyeRay]);
        const hEyeUp1 = hit(x, yu - 0.00060, [eyeRay]) || hEyeUp0;
        if (!hSkinUp || !hEyeUp0 || !hEyeUp1) continue;

        const endFade = smoothstep(0.01, 0.09, s) * (1.0 - smoothstep(0.91, 0.99, s));
        const pS = hSkinUp.point.clone().addScaledVector(new THREE.Vector3(0, -0.1, 1.0), 0.00006);
        const pE0 = hEyeUp0.point.clone().addScaledVector(new THREE.Vector3(0, 0.0, 1.0), 0.00008);
        const pE1 = hEyeUp1.point.clone().addScaledVector(new THREE.Vector3(0, 0.0, 1.0), 0.00005);

        for (let j = 0; j < NY; j++) {
          const q = new THREE.Vector3();
          if (j <= 2) q.lerpVectors(pS, pE0, j / 2);
          else q.lerpVectors(pE0, pE1, (j - 2) / 2);
          q.y = yu + uSteps[j];
          // Warm espresso-umber contact shadow softening the upper skin-to-eyeball cut
          const alphas = [0.0, 0.44, 0.42, 0.20, 0.0];
          id[j * N + i] = pos.length / 3;
          pos.push(q.x, q.y, q.z);
          col.push(0.055, 0.028, 0.022, alphas[j] * endFade);
        }
      }
      for (let j = 0; j < NY - 1; j++) for (let i = 0; i < N - 1; i++) {
        const a = id[j * N + i], b = id[j * N + i + 1], cc = id[(j + 1) * N + i], d = id[(j + 1) * N + i + 1];
        if (a >= 0 && b >= 0 && cc >= 0 && d >= 0) index.push(a, b, cc, b, d, cc);
      }
      if (index.length) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
        geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
        geom.setIndex(index);
        geom.computeVertexNormals();
        const upMat = new THREE.MeshPhysicalMaterial({
          color: 0xffffff, roughness: 0.78, specularIntensity: 0.15,
          transparent: true, vertexColors: true, depthWrite: false,
          side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -3,
        });
        const mesh = new THREE.Mesh(geom, upMat);
        mesh.name = 'eye-upper-occlusion';
        mesh.renderOrder = 5;
        mesh.frustumCulled = false;
        scene.add(mesh);
        head.attach(mesh);
        rimEntries.push({ mesh, mat: upMat, sideKey, kind: 'upper' });
      }
    }
  }

  skinRay.geometry.dispose(); eyeRay.geometry.dispose();
  skinRay.material.dispose(); eyeRay.material.dispose();

  const sideOpen = (sideKey) => {
    const em = vrm.expressionManager;
    if (!em) return 1;
    const allB = em.getValue('blink') ?? 0;
    const sideB = sideKey === 'left'
      ? Math.max(em.getValue('blinkLeft') ?? 0, em.getValue('eyeBlinkLeft') ?? 0)
      : Math.max(em.getValue('blinkRight') ?? 0, em.getValue('eyeBlinkRight') ?? 0);
    const happy = (em.getValue('happy') ?? 0) * 0.25;
    const cl = Math.max(allB, sideB) + happy;
    return 1 - smoothstep(baseBlink + 0.05, baseBlink + 0.32, cl);
  };

  const update = () => {
    const cVal = Math.min(1, eyeCorner.value);
    for (const f of cornerFilms) {
      const op = cVal * sideOpen(f.sideKey);
      f.mat.opacity = op;
      f.mesh.visible = op > 0.005;
    }
    const lVal = Math.min(1.25, Math.max(0, lowerLid.value));
    for (const r of rimEntries) {
      const op = lVal * sideOpen(r.sideKey);
      r.mat.opacity = op;
      r.mesh.visible = op > 0.005;
    }
  };
  update();
  return {
    update,
    dispose() {
      for (const f of cornerFilms) { f.mesh.removeFromParent(); f.mesh.geometry.dispose(); f.mat.dispose(); }
      for (const r of rimEntries) { r.mesh.removeFromParent(); r.mesh.geometry.dispose(); r.mat.dispose(); }
      cornerMat.dispose();
    },
  };
}
