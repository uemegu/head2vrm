import * as THREE from 'three';

// How skin answers light, for the lit view. Only the response to light changes; the skin's own colours stay those of the
// texture. Skin is not a painted surface: light enters it, spreads under it and comes out again, mostly red. So
//  - the shade side keeps a warm band past where the light stops (red light reaches furthest, then green, then blue),
//    instead of the plain falloff that turns shadows grey;
//  - thin parts (ears, nostrils, eyelids) glow warm when lit from behind or the side (skin-thickness.png, in the base
//    body's UV layout, which every model made here shares; used on the head only);
//  - the highlight has a sharp and a broad part (oily film and the rough skin under it), with a faint peach-fuzz sheen at
//    grazing angles, and fine pores and furrows break it up.
// The model's own roughness map keeps deciding where the skin is glossy (lips) or matte (hair painted on the scalp).

const SKIN = /body|skin|face/i;
const EYE = /eye(?!lash|brow)|high-poly|iris|cornea/i;

const thickness = new THREE.TextureLoader().load(new URL('./skin-thickness.png', import.meta.url).href);
thickness.flipY = false;
thickness.colorSpace = THREE.NoColorSpace;

const WRAP_DIFFUSE = /* glsl */`
	#ifdef SKIN_WRAP
		float nlP = dot( geometryNormal, directLight.direction );
		float nlS = dot( skinSmoothNormal, directLight.direction );
		vec3 nlC = mix( vec3( nlP ), vec3( nlS ), vec3( 0.85, 0.55, 0.35 ) );
		vec3 lam = saturate( nlC );
		float cMod = mix( 0.70, 1.30, skinCurvature );
		vec3 wrapW = vec3( 0.34, 0.14, 0.08 ) * cMod;
		vec3 spill = saturate( ( nlC + wrapW ) / ( 1.0 + wrapW ) );
		vec3 band = max( spill - lam, 0.0 ) * vec3( 0.72, 0.34, 0.22 );
		// a little warmth along the edge of the shade, so that shadows on the jaw and cheek stay clear instead of grey
		float termGlow = exp( - pow2( ( nlS + 0.12 ) / 0.42 ) ) * ( 0.40 + 0.60 * skinCurvature );
		vec3 sssTerm = termGlow * vec3( 0.10, 0.042, 0.030 );
		// light through thin parts
		vec3 transDir = normalize( directLight.direction + skinSmoothNormal * 0.35 );
		float backScatter = pow( saturate( dot( geometryViewDir, -transDir ) ), 2.6 );
		float sideScatter = saturate( 0.5 - 0.5 * nlS ) * saturate( dot( geometryViewDir, skinSmoothNormal ) );
		vec3 translucency = skinThickness * ( backScatter * 0.85 + sideScatter * 0.22 ) * vec3( 1.0, 0.28, 0.14 );
		reflectedLight.directDiffuse += ( lam + band + sssTerm + translucency ) * directLight.color * BRDF_Lambert( material.diffuseContribution );
	#else
		reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseContribution );
	#endif`;
const DIFFUSE_LINE = 'reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseContribution );';
const DIRECT_SPEC_LINE = 'reflectedLight.directSpecular += irradiance * BRDF_GGX_Multiscatter( directLight.direction, geometryViewDir, geometryNormal, material );';
const DUAL_SPEC = /* glsl */`
	#ifdef SKIN_WRAP
		{
			PhysicalMaterial lobeSharp = material, lobeBroad = material;
			lobeSharp.roughness = clamp( material.roughness * 0.76, 0.055, 1.0 );
			lobeBroad.roughness = clamp( material.roughness * 1.38, 0.055, 1.0 );
			vec3 specDual = mix(
				BRDF_GGX_Multiscatter( directLight.direction, geometryViewDir, geometryNormal, lobeBroad ),
				BRDF_GGX_Multiscatter( directLight.direction, geometryViewDir, geometryNormal, lobeSharp ),
				0.80
			);
			reflectedLight.directSpecular += irradiance * specDual;
		}
	#else
		${DIRECT_SPEC_LINE}
	#endif`;

function skinChunk() {
  let chunk = THREE.ShaderChunk.lights_physical_pars_fragment;
  const at = chunk.lastIndexOf(DIFFUSE_LINE);
  if (at < 0) return null;   // a three.js whose lighting code differs: keep its plain lighting
  chunk = chunk.slice(0, at) + WRAP_DIFFUSE + chunk.slice(at + DIFFUSE_LINE.length);
  if (chunk.includes(DIRECT_SPEC_LINE)) chunk = chunk.replace(DIRECT_SPEC_LINE, DUAL_SPEC);
  return '#ifdef SKIN_WRAP\nvec3 skinSmoothNormal;\nfloat skinCurvature;\nfloat skinThickness;\n#endif\n' + chunk;
}

// Tileable skin micro-relief (furrows between small cells, and pores) as a normal map.
function poreNormal(size = 768, seed = 7) {
  let s = seed;
  const rand = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const h = new Float32Array(size * size);
  const wrap = (v, n = size) => ((v % n) + n) % n;
  const grid = 44, sites = [];
  for (let i = 0; i < grid * grid; i++) sites.push([rand(), rand()]);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const px = (x / size) * grid, py = (y / size) * grid;
    const ix = Math.floor(px), iy = Math.floor(py);
    let d1 = 100, d2 = 100;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const site = sites[wrap(iy + j, grid) * grid + wrap(ix + i, grid)];
      const d = Math.hypot(ix + i + site[0] - px, iy + j + site[1] - py);
      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
    }
    h[y * size + x] -= 0.22 * Math.exp(-Math.pow((d2 - d1) / 0.085, 2));
  }
  for (let k = 0; k < 4200; k++) {
    const cx = rand() * size, cy = rand() * size, r = 0.75 + Math.pow(rand(), 1.6) * 1.65, depth = 0.35 + rand() * 0.45;
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
      const d2 = (dx * dx + dy * dy) / (r * r);
      if (d2 < 4) h[wrap(Math.round(cy) + dy) * size + wrap(Math.round(cx) + dx)] -= depth * Math.exp(-d2);
    }
  }
  const fine = new Float32Array(size * size);
  for (let i = 0; i < fine.length; i++) fine[i] = rand() - 0.5;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let a = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) a += fine[wrap(y + dy) * size + wrap(x + dx)];
    h[y * size + x] += a * 0.045;
  }
  const nrm = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const gx = h[y * size + wrap(x + 1)] - h[y * size + wrap(x - 1)];
    const gy = h[wrap(y + 1) * size + x] - h[wrap(y - 1) * size + x];
    const n = new THREE.Vector3(-gx * 1.35, -gy * 1.35, 1).normalize();
    nrm.set([(n.x * 0.5 + 0.5) * 255, (n.y * 0.5 + 0.5) * 255, (n.z * 0.5 + 0.5) * 255, 255], (y * size + x) * 4);
  }
  const t = new THREE.DataTexture(nrm, size, size, THREE.RGBAFormat);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.NoColorSpace;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

// The pore tiling is set for a head whose UV unit spans 0.76 m of skin; a mesh with UVs spread over more skin per unit gets a
// larger repeat so the pores keep their real size.
function poreRepeat(geometry, repeat) {
  const pos = geometry?.attributes.position, uv = geometry?.attributes.uv;
  if (!pos || !uv) return repeat;
  const idx = geometry.index;
  let A = 0, Au = 0;
  const n = idx ? idx.count : pos.count;
  for (let t = 0; t < n; t += 3) {
    const a = idx ? idx.getX(t) : t, b = idx ? idx.getX(t + 1) : t + 1, c = idx ? idx.getX(t + 2) : t + 2;
    const ux = pos.getX(b) - pos.getX(a), uy = pos.getY(b) - pos.getY(a), uz = pos.getZ(b) - pos.getZ(a);
    const vx = pos.getX(c) - pos.getX(a), vy = pos.getY(c) - pos.getY(a), vz = pos.getZ(c) - pos.getZ(a);
    A += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
    Au += Math.abs((uv.getX(b) - uv.getX(a)) * (uv.getY(c) - uv.getY(a)) - (uv.getY(b) - uv.getY(a)) * (uv.getX(c) - uv.getX(a))) / 2;
  }
  if (!(A > 0 && Au > 0)) return repeat;
  return repeat * Math.max(1, Math.sqrt(A / Au) / 0.76);
}

// The nose tip (the foremost point near the middle, in the top 20 cm of the mesh) and the head's size against the head the
// eyelid place below was measured on.
function faceTip(geometry) {
  const pos = geometry.attributes.position;
  let top = -Infinity;
  for (let i = 0; i < pos.count; i++) top = Math.max(top, pos.getY(i));
  const tip = new THREE.Vector4(0, 1e6, 0, 1);
  let front = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    if (Math.abs(pos.getX(i)) < 0.01 && pos.getY(i) > top - 0.2 && pos.getZ(i) > front) {
      front = pos.getZ(i);
      tip.set(pos.getX(i), pos.getY(i), front, (top - pos.getY(i)) / 0.1272);
    }
  }
  return tip;
}

function skinMaterial(m, pores, geometry) {
  const p = new THREE.MeshPhysicalMaterial();
  for (const k of ['name', 'map', 'color', 'transparent', 'opacity', 'alphaTest', 'side', 'depthWrite', 'roughness', 'metalness', 'roughnessMap', 'metalnessMap', 'alphaMap', 'emissive', 'emissiveMap', 'aoMap']) {
    if (m[k] !== undefined && m[k] !== null) p[k] = m[k]?.clone && !(m[k] instanceof THREE.Texture) ? m[k].clone() : m[k];
  }
  const chunk = skinChunk();
  const repeat = poreRepeat(geometry, 18);
  if (m.normalMap) {   // the model carries its own skin relief (tools/skin): keep it, no tiled pores on top
    p.normalMap = m.normalMap; p.normalScale = m.normalScale.clone();
  } else {
    p.normalMap = pores.clone();
    p.normalMap.repeat.set(repeat, repeat);
    p.normalScale = new THREE.Vector2(0.18, 0.18);
  }
  if (m.roughnessMap) p.roughness = 1.0;   // the model's own map decides the gloss
  p.specularIntensity = 0.38;
  p.sheen = 0.28;
  p.sheenRoughness = 0.8;
  p.sheenColor = new THREE.Color(1.0, 0.86, 0.8);
  if (!chunk) return p;
  const matte = Boolean(m.roughnessMap);   // the model's map marks hair painted on the scalp as fully rough
  p.defines = { ...(p.defines || {}), SKIN_WRAP: '' };
  if (matte) p.defines.MATTE_HAIR = '';
  const tip = faceTip(geometry);
  p.onBeforeCompile = (shader) => {
    shader.uniforms.uSkinThickness = { value: thickness };
    shader.uniforms.uFaceTip = { value: tip };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vSkinRest;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvSkinRest = position;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vSkinRest;
uniform sampler2D uSkinThickness;
uniform vec4 uFaceTip;`)
      .replace('#include <lights_physical_pars_fragment>', chunk)
      // pores fade where the skin is glossy (lips) and over the eyelids
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
{
  vec3 d = ( vSkinRest - uFaceTip.xyz ) / uFaceTip.w;
  vec2 fp = d.xy * step( -0.085, d.z );
  vec2 e = ( vec2( abs( fp.x ), fp.y ) - vec2( 0.0275, 0.030 ) ) / vec2( 0.019, 0.012 );
  float eyelid = exp( - dot( e, e ) ) * step( 1e-5, dot( fp, fp ) );
  normal = normalize( mix( nonPerturbedNormal, normal, smoothstep( 0.3, 0.55, roughnessFactor ) * ( 1.0 - 0.72 * eyelid ) ) );
}
skinSmoothNormal = nonPerturbedNormal;
skinCurvature = clamp( length( fwidth( nonPerturbedNormal ) ) / max( length( fwidth( vViewPosition ) ), 1e-4 ) * 0.016, 0.0, 1.0 );
#ifdef USE_MAP
  // the head's part of the layout only (the map is for the head's thin parts)
  float headPart = step( 0.635, vMapUv.x ) * step( 0.17, vMapUv.y ) * step( vMapUv.y, 0.87 );
  skinThickness = texture2D( uSkinThickness, vMapUv ).r * headPart * ( 1.0 - smoothstep( 0.8, 0.95, roughnessFactor ) );
#else
  skinThickness = 0.0;
#endif`)
      .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
#ifdef MATTE_HAIR
{
  float hair = smoothstep( 0.8, 0.95, roughnessFactor );
  material.sheenColor *= 1.0 - hair;
  material.specularColor *= 1.0 - 0.85 * hair;
  material.specularF90 *= 1.0 - 0.85 * hair;
}
#endif`);
  };
  p.customProgramCacheKey = () => (matte ? 'skin-light-matte-v1' : 'skin-light-v1');
  return p;
}

let pores = null;
/** Gives the skin of a loaded VRM the lit skin material (the eyes, mouth, hair and clothes keep theirs). */
export function applySkin(root) {
  pores ||= poreNormal();
  root.traverse((o) => {
    if (!o.isMesh || Array.isArray(o.material)) return;
    const m = o.material;
    if (!m.isMeshStandardMaterial || !SKIN.test(`${o.name} ${m.name}`) || EYE.test(`${o.name} ${m.name}`)) return;
    o.material = skinMaterial(m, pores, o.geometry);
    m.dispose();
  });
}
