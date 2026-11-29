// Fixational eye movements for a resting face.
//
// A gaze held on one point is never still: the eyes drift slowly and, one to two times a second, make a microsaccade,
// a jump of well under a degree (median about 21 arcmin = 0.35 deg, up to 1 deg) lasting 6-30 ms (median about 19 ms).
// (Martinez-Conde et al., "Microsaccades: small steps on a long way", Vision Research 2009; Engbert & Kliegl,
// PNAS 2006; Frontiers in Psychology 2024.) Eyes with none of this look like a doll's.
//
// The model's eyes turn through the ARKit gaze shape keys (eyeLookUp/Down/In/Out), and on the face mesh those keys
// also move the lids with the eye (measured on a finished face: the upper lid edge follows 83 % of the iris top
// looking down and 60 % looking up, as lids do: downward lid movements match the eye, upward ones are smaller).
// So the jumps are driven through the same keys and the lids come along; nothing is added to the blink.
// The angle each key turns the eyeball is read from the eye mesh, so the jumps have their size in degrees.

const SIDES = ['Left', 'Right'];

/** degrees the eyeball turns at weight 1 of each gaze key, read from the eye mesh's morph targets */
function keyAngles(vrm, THREE) {
  let eyes = null;
  vrm.scene.traverse((o) => { if (o.isMesh && /high-poly/i.test(o.name) && o.morphTargetDictionary) eyes = o; });
  if (!eyes) return null;
  const P = eyes.geometry.attributes.position, M = eyes.geometry.morphAttributes.position, dict = eyes.morphTargetDictionary;
  const out = {};
  for (const side of SIDES) {
    const sgn = side === 'Left' ? 1 : -1;
    // the eyeball's centre and front-most point (the cornea's apex), in the mesh's own space
    const box = new THREE.Box3(), v = new THREE.Vector3();
    let apex = -1, apexZ = -Infinity;
    for (let i = 0; i < P.count; i++) {
      if (Math.sign(P.getX(i)) !== sgn) continue;
      box.expandByPoint(v.fromBufferAttribute(P, i));
      if (P.getZ(i) > apexZ) { apexZ = P.getZ(i); apex = i; }
    }
    if (apex < 0) return null;
    const c = box.getCenter(new THREE.Vector3()), a = v.fromBufferAttribute(P, apex).clone();
    for (const dir of ['Up', 'Down', 'In', 'Out']) {
      const k = dict[`eyeLook${dir}${side}`];
      if (k === undefined || !M?.[k]) return null;
      const d = new THREE.Vector3(M[k].getX(apex), M[k].getY(apex), M[k].getZ(apex));
      const b = a.clone().add(d);
      const vert = dir === 'Up' || dir === 'Down';
      const ang = vert
        ? Math.atan2(b.y - c.y, b.z - c.z) - Math.atan2(a.y - c.y, a.z - c.z)
        : Math.atan2(b.x - c.x, b.z - c.z) - Math.atan2(a.x - c.x, a.z - c.z);
      out[`eyeLook${dir}${side}`] = Math.abs(THREE.MathUtils.radToDeg(ang));
    }
  }
  return out;
}

export function createGazeLife(vrm, THREE) {
  const deg = keyAngles(vrm, THREE);
  if (!deg || Object.values(deg).some((x) => !(x > 1))) return null;
  const rand = Math.random;
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  // gaze offset in degrees: x = towards the avatar's left (+x), y = up
  const off = { x: 0, y: 0 };
  let wait = 0.3 + rand() * 0.6;          // time to the next microsaccade
  let jump = null;                        // { from, to, t, dur }
  let wasOn = false;

  function nextInterval() {
    // about 1.6 per second, never closer than 0.15 s (a gamma-like spread: sum of two exponentials)
    return 0.15 + (-Math.log(1 - rand()) - Math.log(1 - rand())) * 0.24;
  }
  function startJump() {
    // amplitude: log-normal around 0.35 deg, kept within 0.08-1.0 deg
    const amp = Math.min(1.0, Math.max(0.08, 0.35 * Math.exp(0.45 * gauss())));
    // direction: mostly horizontal, and drawn back towards the point being looked at when the drift took it away
    let ang = (rand() < 0.5 ? 0 : Math.PI) + gauss() * 0.6;
    const r = Math.hypot(off.x, off.y);
    if (r > 0.05) {
      const back = Math.atan2(-off.y, -off.x);
      const w = Math.min(1, r / 0.4);
      ang = Math.atan2((1 - w) * Math.sin(ang) + w * Math.sin(back), (1 - w) * Math.cos(ang) + w * Math.cos(back));
    }
    const to = { x: off.x + amp * Math.cos(ang), y: off.y + amp * Math.sin(ang) };
    jump = { from: { ...off }, to, t: 0, dur: 0.012 + 0.018 * amp };      // 14-30 ms, longer for bigger jumps
  }

  return {
    deg,
    /** sets the gaze keys to the panel's own values plus the eyes' resting movement (on) or just the panel's (off) */
    apply(em, manual, dt, on) {
      if (!em) return;
      if (!on) {
        if (wasOn) {   // put the keys back to the panel's values once
          off.x = off.y = 0; jump = null;
          for (const name of Object.keys(deg)) if (em.getExpression(name)) em.setValue(name, Math.min(1, manual[name] || 0));
        }
        wasOn = false;
        return;
      }
      wasOn = true;
      // slow drift between jumps: a random walk pulled gently back to the point looked at
      if (!jump) {
        const s = 0.08 * Math.sqrt(dt);                       // ~0.08 deg per sqrt(s)
        off.x += -0.6 * off.x * dt + s * gauss();
        off.y += -0.6 * off.y * dt + s * gauss();
        wait -= dt;
        if (wait <= 0) startJump();
      }
      if (jump) {
        jump.t += dt;
        const u = Math.min(1, jump.t / jump.dur), e = 0.5 - 0.5 * Math.cos(Math.PI * u);
        off.x = jump.from.x + (jump.to.x - jump.from.x) * e;
        off.y = jump.from.y + (jump.to.y - jump.from.y) * e;
        if (u >= 1) { jump = null; wait = nextInterval(); }
      }
      // to the keys: up/down for both eyes; towards the avatar's left = out for the left eye, in for the right eye
      const add = {};
      for (const side of SIDES) {
        add[`eyeLookUp${side}`] = Math.max(0, off.y) / deg[`eyeLookUp${side}`];
        add[`eyeLookDown${side}`] = Math.max(0, -off.y) / deg[`eyeLookDown${side}`];
      }
      add.eyeLookOutLeft = Math.max(0, off.x) / deg.eyeLookOutLeft;
      add.eyeLookInLeft = Math.max(0, -off.x) / deg.eyeLookInLeft;
      add.eyeLookInRight = Math.max(0, off.x) / deg.eyeLookInRight;
      add.eyeLookOutRight = Math.max(0, -off.x) / deg.eyeLookOutRight;
      for (const [name, a] of Object.entries(add)) {
        if (em.getExpression(name)) em.setValue(name, Math.min(1, (manual[name] || 0) + a));
      }
    },
    get offset() { return { ...off }; },
  };
}
