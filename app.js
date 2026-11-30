import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

/* ---------- constants ---------- */
const FPS = 20;
const PART_LABELS = ['Global position', 'Pelvis', 'Right hip', 'Left hip', 'Right knee', 'Left knee', 'Right ankle', 'Left ankle',
  'Lumbar', 'Neck', 'Right shoulder', 'Left shoulder', 'Right elbow', 'Left elbow'];
const DOF = [['x', 'y', 'z'], ['tilt', 'list', 'rotation'], ['flexion', 'adduction', 'rotation'], ['flexion', 'adduction', 'rotation'],
  ['flexion'], ['flexion'], ['flexion'], ['flexion'], ['extension', 'bending', 'rotation'], ['flexion', 'bending'],
  ['flexion', 'adduction', 'rotation'], ['flexion', 'adduction', 'rotation'], ['flexion'], ['flexion']];
// SMPL joints: 0 pelvis 1 l_hip 2 r_hip 3 spine1 4 l_knee 5 r_knee 6 spine2 7 l_ankle 8 r_ankle 9 spine3 10 l_foot 11 r_foot
// 12 neck 13 l_collar 14 r_collar 15 head 16 l_shoulder 17 r_shoulder 18 l_elbow 19 r_elbow 20 l_wrist 21 r_wrist
// bone: [jointA, jointB, radius, part index, side] ; side -1 right, 0 centre, 1 left
const BONES = [
  [0, 3, .10, 8, 0], [3, 6, .105, 8, 0], [6, 9, .11, 8, 0], [9, 12, .07, 9, 0], [12, 15, .045, 9, 0],
  [9, 13, .06, 11, 1], [13, 16, .055, 11, 1], [16, 18, .048, 11, 1], [18, 20, .04, 13, 1],
  [9, 14, .06, 10, -1], [14, 17, .055, 10, -1], [17, 19, .048, 10, -1], [19, 21, .04, 12, -1],
  [0, 1, .085, 1, 0], [0, 2, .085, 1, 0],
  [1, 4, .07, 3, 1], [4, 7, .052, 5, 1], [7, 10, .045, 7, 1],
  [2, 5, .07, 2, -1], [5, 8, .052, 4, -1], [8, 11, .045, 6, -1]];
const COL = { 0: 0x5b8def, 1: 0x8fb4f7, [-1]: 0x3b6fd6 };
const HOT = new THREE.Color(0xf2711c);
const MAGMA = [[23, 19, 31], [81, 18, 124], [182, 54, 121], [251, 136, 97], [252, 253, 191]];
function magma(v) {
  v = Math.min(1, Math.max(0, v)) * (MAGMA.length - 1); const i = Math.min(MAGMA.length - 2, Math.floor(v)), a = v - i;
  return MAGMA[i].map((c, k) => Math.round(c + (MAGMA[i + 1][k] - c) * a));
}


/* ---------- rigged character (Mixamo skeleton) driven by the 22 joint positions ---------- */
// bone: [from joint, to joint, child bone that gives the rest direction]
const RIG = { Spine: [3, 6, 'Spine1'], Spine1: [6, 9, 'Spine2'], Neck: [12, 15, 'Head'],
  LeftShoulder: [13, 16, 'LeftArm'], LeftArm: [16, 18, 'LeftForeArm'], LeftForeArm: [18, 20, 'LeftHand'],
  RightShoulder: [14, 17, 'RightArm'], RightArm: [17, 19, 'RightForeArm'], RightForeArm: [19, 21, 'RightHand'],
  LeftUpLeg: [1, 4, 'LeftLeg'], LeftLeg: [4, 7, 'LeftFoot'], LeftFoot: [7, 10, 'LeftToeBase'],
  RightUpLeg: [2, 5, 'RightLeg'], RightLeg: [5, 8, 'RightFoot'], RightFoot: [8, 11, 'RightToeBase'] };
const RIG_ORDER = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'LeftArm', 'LeftForeArm', 'RightShoulder', 'RightArm', 'RightForeArm',
  'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'RightUpLeg', 'RightLeg', 'RightFoot'];
const BONE_PART = [['LeftForeArm', 13], ['LeftHand', 13], ['RightForeArm', 12], ['RightHand', 12], ['LeftShoulder', 11], ['LeftArm', 11], ['RightShoulder', 10], ['RightArm', 10],
  ['LeftUpLeg', 3], ['RightUpLeg', 2], ['LeftLeg', 5], ['RightLeg', 4], ['LeftFoot', 7], ['LeftToe', 7], ['RightFoot', 6], ['RightToe', 6],
  ['Hips', 1], ['Spine', 8], ['Neck', 9], ['Head', 9]];
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _m = new THREE.Matrix4(), _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3();
function frame(left, right, lo, hi, out) {   // orientation from a left-right axis and an up axis
  _x.subVectors(left, right).normalize(); _y.subVectors(hi, lo); _z.crossVectors(_x, _y).normalize(); _y.crossVectors(_z, _x);
  return out.setFromRotationMatrix(_m.makeBasis(_x, _y, _z));
}
const gltfLoader = new GLTFLoader();
const CHAR_B64 = false;   // true: read data/char/<name>.txt (base64 of the .glb) for hosts that do not serve .glb
async function loadChar(file) {
  if (!CHAR_B64) return gltfLoader.loadAsync(`data/char/${file}.glb`);
  const bin = atob((await (await fetch(`data/char/${file}.txt`)).text()).trim()), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Promise((res, rej) => gltfLoader.parse(u.buffer, '', res, rej));
}
class Rig {
  constructor(gltf, tint) {
    const root = this.root = gltf.scene, B = this.bones = {}; this.meshes = [];
    root.traverse(o => { if (o.isBone) B[o.name.replace(/^mixamorig:?/, '')] = o;
      if (o.isSkinnedMesh) { o.frustumCulled = false; o.castShadow = true; this.meshes.push(o); } });
    root.updateMatrixWorld(true);
    const pos = n => B[n].getWorldPosition(new THREE.Vector3());
    this.rest = {}; for (const n in B) this.rest[n] = B[n].getWorldQuaternion(new THREE.Quaternion());
    this.dir = {}; for (const n in RIG) this.dir[n] = pos(RIG[n][2]).sub(pos(n)).normalize();
    this.hipRest = frame(pos('LeftUpLeg'), pos('RightUpLeg'), pos('Hips'), pos('Spine'), new THREE.Quaternion()).invert();
    this.chestRest = frame(pos('LeftArm'), pos('RightArm'), pos('Spine2'), pos('Neck'), new THREE.Quaternion()).invert();
    this.leg = pos('LeftUpLeg').distanceTo(pos('LeftLeg')) + pos('LeftLeg').distanceTo(pos('LeftFoot'));
    this.parentQ = B.Hips.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
    this.Q = {}; for (const n of RIG_ORDER) this.Q[n] = new THREE.Quaternion();
    this.W = {}; for (const n of RIG_ORDER) this.W[n] = new THREE.Quaternion();
    if (tint) this.initTint(tint);
  }
  /** per-vertex colors so that body parts can be highlighted */
  initTint(tint) {
    this.tint = this.meshes.map((mesh, k) => {
      const g = mesh.geometry, n = g.attributes.position.count, si = g.attributes.skinIndex, sw = g.attributes.skinWeight;
      const part = mesh.skeleton.bones.map(b => { const nm = b.name.replace(/^mixamorig:?/, ''); const hit = BONE_PART.find(([p]) => nm.startsWith(p)); return hit ? hit[1] : 8; });
      const parts = new Uint8Array(n * 4), w = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) for (let c = 0; c < 4; c++) { parts[i * 4 + c] = part[si.getComponent(i, c)]; w[i * 4 + c] = sw.getComponent(i, c); }
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      mesh.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .55, metalness: .05 });
      return { g, n, parts, w, base: new THREE.Color(tint[k % tint.length]) };
    });
    this.setHeat(null);
  }
  setHeat(heat) {
    this.heat = heat; if (this.rig) this.rig.setHeat(heat);
    if (!this.tint) return; const key = heat ? heat.map(v => v.toFixed(2)).join() : ''; if (key === this.heatKey) return; this.heatKey = key;
    for (const { g, n, parts, w, base } of this.tint) { const c = g.attributes.color.array;
      for (let i = 0; i < n; i++) { let h = 0; if (heat) for (let k = 0; k < 4; k++) h += w[i * 4 + k] * heat[parts[i * 4 + k]];
        c[i * 3] = base.r + (HOT.r - base.r) * h; c[i * 3 + 1] = base.g + (HOT.g - base.g) * h; c[i * 3 + 2] = base.b + (HOT.b - base.b) * h; }
      g.attributes.color.needsUpdate = true; }
  }
  fit(P) { this.root.scale.setScalar((P[1].distanceTo(P[4]) + P[4].distanceTo(P[7])) / this.leg); this.root.updateMatrixWorld(true); }
  pose(P) {
    const B = this.bones, Q = this.Q, W = this.W;
    frame(P[1], P[2], P[0], P[3], Q.Hips).multiply(this.hipRest);
    for (const n of RIG_ORDER) {
      if (n === 'Hips') { W.Hips.multiplyQuaternions(Q.Hips, this.rest.Hips); B.Hips.quaternion.multiplyQuaternions(this.parentQ, W.Hips); continue; }
      const pn = B[n].parent.name.replace(/^mixamorig:?/, '');
      if (n === 'Spine2') frame(P[16], P[17], P[9], P[12], Q[n]).multiply(this.chestRest);
      else { const [a, b] = RIG[n]; _d.subVectors(P[b], P[a]).normalize(); _a.copy(this.dir[n]).applyQuaternion(Q[pn]);
        Q[n].setFromUnitVectors(_a, _d).multiply(Q[pn]); }
      W[n].multiplyQuaternions(Q[n], this.rest[n]); B[n].quaternion.copy(_q.copy(W[pn]).invert()).multiply(W[n]);
    }
    B.Hips.position.copy(B.Hips.parent.worldToLocal(_a.copy(P[0])));
  }
}

/* ---------- 3D viewer ---------- */
const viewers = [];
const UP = new THREE.Vector3(0, 1, 0), _a = new THREE.Vector3(), _b = new THREE.Vector3(), _d = new THREE.Vector3();
class Viewer {
  constructor(el, char) {
    this.el = el; this.time = 0; this.playing = true; this.visible = false; this.motion = null; this.onTick = null;
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
    el.appendChild(r.domElement);
    const s = this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(34, 1, .1, 100);
    s.add(new THREE.HemisphereLight(0xffffff, 0xcdbfa8, 1.15));
    const sun = this.sun = new THREE.DirectionalLight(0xffffff, 1.9); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: .5, far: 20 }); s.add(sun, sun.target);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.ShadowMaterial({ opacity: .2 }));
    ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; s.add(ground);
    const grid = new THREE.GridHelper(80, 160, 0xb9ab95, 0xb9ab95); grid.material.transparent = true; grid.material.opacity = .3; s.add(grid);
    s.fog = new THREE.Fog(0xf3ede2, 5, 11);
    // body
    this.mats = PART_LABELS.map(() => ({})); this.items = [];
    const cyl = new THREE.CylinderGeometry(1, 1, 1, 20), sph = new THREE.SphereGeometry(1, 20, 14);
    const mat = (part, side) => this.mats[part][side] ||= Object.assign(
      new THREE.MeshStandardMaterial({ color: COL[side], roughness: .5, metalness: .05 }), { userData: { base: new THREE.Color(COL[side]) } });
    const add = (geo, part, side) => { const m = new THREE.Mesh(geo, mat(part, side)); m.castShadow = true; s.add(m); return m; };
    for (const [a, b, rad, part, side] of BONES) {
      this.items.push({ kind: 'bone', a, b, rad, mesh: add(cyl, part, side) });
      this.items.push({ kind: 'ball', j: a, rad, mesh: add(sph, part, side) }, { kind: 'ball', j: b, rad, mesh: add(sph, part, side) });
    }
    this.items.push({ kind: 'head', mesh: add(sph, 9, 0) }, { kind: 'ball', j: 20, rad: .05, mesh: add(sph, 13, 1) }, { kind: 'ball', j: 21, rad: .05, mesh: add(sph, 12, -1) });
    this.ring = new THREE.Mesh(new THREE.RingGeometry(.34, .42, 48), new THREE.MeshBasicMaterial({ color: HOT, transparent: true, opacity: 0 }));
    this.ring.rotation.x = -Math.PI / 2; this.ring.position.y = .005; s.add(this.ring);
    this.P = Array.from({ length: 22 }, () => new THREE.Vector3());
    this.target = new THREE.Vector3(0, .9, 0);
    this.camera.position.copy(this.target).add(new THREE.Vector3(.75, .32, 1).normalize().multiplyScalar(4.6));
    this.controls = new OrbitControls(this.camera, r.domElement);
    Object.assign(this.controls, { enablePan: false, enableZoom: false, enableDamping: true, maxPolarAngle: Math.PI * .52 });
    this.controls.target.copy(this.target);
    new ResizeObserver(() => this.resize()).observe(el); this.resize();
    new IntersectionObserver(e => { this.visible = e[0].isIntersecting; }, { rootMargin: '120px' }).observe(el);
    viewers.push(this);
    if (char) loadChar(char.file).then(g => { this.rig = new Rig(g, char.tint); this.scene.add(g.scene);
      for (const it of this.items) it.mesh.visible = false; this.rig.setHeat(this.heat || null); this.fitted = null; }).catch(e => console.warn('character not loaded, using the mannequin', e));
  }
  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight; if (!w || !h) return;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h;
    this.camera.fov = w / h < .9 ? 36 : 34; this.camera.updateProjectionMatrix();
  }
  setMotion(m) { this.motion = m; this.time = 0; this.snap = true; }
  get duration() { return this.motion ? this.motion.T / FPS : 1; }
  /** heat: array of 14 intensities in [0,1], or null */
  setHeat(heat) {
    this.heat = heat; if (this.rig) this.rig.setHeat(heat);
    this.mats.forEach((sides, p) => { for (const k in sides) { const m = sides[k], v = heat ? heat[p] : 0;
      m.color.copy(m.userData.base).lerp(HOT, v); m.emissive.copy(HOT).multiplyScalar(v * .35); } });
    this.ring.material.opacity = heat ? heat[0] * .9 : 0;
  }
  tick(dt) {
    const m = this.motion; if (!m) return;
    if (this.playing) this.time = (this.time + dt) % this.duration;
    const f = Math.min(this.time * FPS, m.T - 1), i0 = Math.floor(f), i1 = Math.min(i0 + 1, m.T - 1), a = f - i0, A = m.joints[i0], B = m.joints[i1];
    for (let j = 0; j < 22; j++) this.P[j].set(A[3 * j] + (B[3 * j] - A[3 * j]) * a, A[3 * j + 1] + (B[3 * j + 1] - A[3 * j + 1]) * a, A[3 * j + 2] + (B[3 * j + 2] - A[3 * j + 2]) * a).multiplyScalar(.001);
    const P = this.P;
    if (this.rig) { if (this.fitted !== m) { this.rig.fit(P); this.fitted = m; } this.rig.pose(P); }
    else for (const it of this.items) {
      if (it.kind === 'bone') {
        _a.copy(P[it.a]); _b.copy(P[it.b]); _d.subVectors(_b, _a); const len = _d.length() || 1e-4;
        it.mesh.position.addVectors(_a, _b).multiplyScalar(.5); it.mesh.quaternion.setFromUnitVectors(UP, _d.divideScalar(len)); it.mesh.scale.set(it.rad, len, it.rad);
      } else if (it.kind === 'ball') { it.mesh.position.copy(P[it.j]); it.mesh.scale.setScalar(it.rad); }
      else { _d.subVectors(P[15], P[12]).normalize(); it.mesh.position.copy(P[15]).addScaledVector(_d, .1); it.mesh.scale.setScalar(.108); }
    }
    this.ring.position.set(P[0].x, .005, P[0].z);
    // camera follows the root
    _a.set(P[0].x, .9, P[0].z); const k = this.snap ? 1 : Math.min(1, dt * 3.5); this.snap = false;
    _b.subVectors(_a, this.target).multiplyScalar(k); this.target.add(_b); this.camera.position.add(_b); this.controls.target.copy(this.target);
    this.sun.position.set(this.target.x + 2.5, 6, this.target.z + 3); this.sun.target.position.copy(this.target);
    this.controls.update(); this.renderer.render(this.scene, this.camera);
    if (this.onTick) this.onTick(f);
  }
}
let last = performance.now();
function loop(now) { const dt = Math.min(.1, (now - last) / 1000); last = now; for (const v of viewers) if (v.visible) v.tick(dt); requestAnimationFrame(loop); }

/* ---------- helpers ---------- */
const $ = s => document.querySelector(s);
const short = (s, n = 40) => s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s;
function fit(canvas) { const d = Math.min(devicePixelRatio, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * d || canvas.height !== h * d) { canvas.width = w * d; canvas.height = h * d; } const c = canvas.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); return [c, w, h]; }
function labels(el, onHover) { el.innerHTML = ''; return PART_LABELS.map((t, i) => { const s = document.createElement('span'); s.textContent = t;
  s.onmouseenter = () => onHover(i); el.appendChild(s); return s; }); }
function chips(el, items, onPick) { el.innerHTML = ''; const bs = items.map((t, i) => { const b = document.createElement('button'); b.className = 'chip'; b.textContent = short(t); b.title = t;
  b.onclick = () => onPick(i); el.appendChild(b); return b; }); return i => bs.forEach((b, k) => b.classList.toggle('on', k === i)); }

/* ---------- main ---------- */
const D = await (await fetch('data/data.json')).json();
const M = D.motions, F = D.featured;
const offs = D.part_dims.reduce((a, d) => (a.push(a[a.length - 1] + d), a), [0]);

// characters: the two bots can be recolored per body part, the textured ones cannot
const BOT = { file: 'X_Bot', tint: ['#3b6fd6', '#dfe6f2'] }, BOT2 = { file: 'Y_Bot', tint: ['#2e3440', '#c9d3e3'] };
const TEX = ['Remy', 'Michelle_Ch03', 'Amy_Ch46', 'Ninja_Ch24'].map(file => ({ file }));
const dbg = new URLSearchParams(location.search).get('char'), pick = c => dbg ? (dbg === 'none' ? null : { file: dbg, tint: /Bot/.test(dbg) ? BOT.tint : null }) : c;
// hero
const hero = new Viewer($('#heroViewer'), pick(null)); hero.setMotion(M[F[0].id]); $('#heroCap').textContent = '“' + M[F[0].id].caption + '”';

// ----- Motion Image explorer + MaxSim explorer share the selected example -----
const imgV = new Viewer($('#imgViewer'), pick(null)), simV = new Viewer($('#simViewer'), pick(null));
const miC = $('#miCanvas'), smC = $('#simCanvas');
let cur = 0, band = 2, miBitmap = null, simVals = null, simArg = null;
const miLab = labels($('#miLabels'), i => setBand(i)), smLab = labels($('#simLabels'), () => {});
const pickers = [...document.querySelectorAll('[data-picker]')].map(el => chips(el, F.map(f => M[f.id].caption), i => select(i)));
const caps = document.querySelectorAll('[data-cap]');

const CURVE_COL = ['#0a66e0', '#f2711c', '#2e8b57'];
const CURVE_PARTS = [0, 2, 4];   // global position, right hip, right knee
const curveBoxes = CURVE_PARTS.map(p => { const el = document.createElement('div'); el.className = 'curve-box';
  el.innerHTML = `<div class="curve-head"><h3>${PART_LABELS[p]} (${p === 0 ? 'm' : '°'})</h3><span class="legend">` +
    DOF[p].map((n, k) => `<span><i style="background:${CURVE_COL[k]}"></i>${n}</span>`).join('') + '</span></div><canvas></canvas>';
  el.onmouseenter = el.onclick = () => setBand(p); $('#curves').appendChild(el); return { p, el, cv: el.querySelector('canvas') }; });
function setBand(i) { band = i; miLab.forEach((s, k) => s.classList.toggle('on', k === i));
  imgV.setHeat(PART_LABELS.map((_, k) => +(k === i))); curveBoxes.forEach(b => b.el.classList.toggle('on', b.p === i)); }

async function loadImage(id) {
  const im = new Image(); im.src = `data/img/mi_${id}.png`; await im.decode();
  const T = M[id].T, c = Object.assign(document.createElement('canvas'), { width: T, height: 224 }), x = c.getContext('2d');
  x.drawImage(im, 0, 0, T, 224, 0, 0, T, 224); const d = x.getImageData(0, 0, T, 224);
  for (let i = 0; i < d.data.length; i += 4) { const [r, g, b] = magma(d.data[i] / 255); d.data[i] = r; d.data[i + 1] = g; d.data[i + 2] = b; }
  x.putImageData(d, 0, 0); return c;
}
function drawMI(f) {
  const [c, w, h] = fit(miC), T = M[F[cur].id].T; c.clearRect(0, 0, w, h); if (!miBitmap) return;
  c.imageSmoothingEnabled = false; c.drawImage(miBitmap, 0, 0, w, h);
  const bh = h / 14; c.fillStyle = 'rgba(10,8,16,.55)'; c.fillRect(0, 0, w, band * bh); c.fillRect(0, (band + 1) * bh, w, h - (band + 1) * bh);
  c.strokeStyle = '#f2711c'; c.lineWidth = 2; c.strokeRect(1, band * bh, w - 2, bh);
  const x = f / (T - 1) * w; c.fillStyle = '#fff'; c.fillRect(x - 1, 0, 2, h);
}
function drawCurve(f, cv, part) {
  const [c, w, h] = fit(cv), A = F[cur].angles, T = A.length, o = offs[part], n = D.part_dims[part]; c.clearRect(0, 0, w, h);
  let lo = Infinity, hi = -Infinity; for (let t = 0; t < T; t++) for (let k = 0; k < n; k++) { const v = A[t][o + k]; if (v < lo) lo = v; if (v > hi) hi = v; }
  const pad = Math.max((hi - lo) * .15, part === 0 ? .05 : 3); lo -= pad; hi += pad; const Y = v => h - (v - lo) / (hi - lo) * h, X = t => t / (T - 1) * w;
  if (lo < 0 && hi > 0) { c.strokeStyle = '#d9cfbf'; c.lineWidth = 1; c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.stroke(); }
  for (let k = 0; k < n; k++) { c.strokeStyle = CURVE_COL[k]; c.lineWidth = 2; c.lineJoin = 'round'; c.beginPath();
    for (let t = 0; t < T; t++) t ? c.lineTo(X(t), Y(A[t][o + k])) : c.moveTo(X(t), Y(A[t][o + k])); c.stroke(); }
  c.fillStyle = '#221d18'; c.fillRect(X(Math.min(f, T - 1)) - 1, 0, 2, h);
  c.fillStyle = '#6f665c'; c.font = '11px Inter'; c.fillText(hi.toFixed(part === 0 ? 2 : 0), 4, 11); c.fillText(lo.toFixed(part === 0 ? 2 : 0), 4, h - 3);
}
miC.onmousemove = e => { const r = miC.getBoundingClientRect(); setBand(Math.min(13, Math.max(0, Math.floor((e.clientY - r.top) / r.height * 14)))); };
miC.onclick = e => { const r = miC.getBoundingClientRect(); imgV.time = (e.clientX - r.left) / r.width * imgV.duration; };
imgV.onTick = f => { drawMI(f); for (const b of curveBoxes) drawCurve(f, b.cv, b.p); };

// MaxSim
function nSeg() { return Math.ceil(M[F[cur].id].T / 16); }
function computeSim() {
  const S = F[cur].sim, ns = nSeg(), vals = new Float32Array(ns * 14); let lo = Infinity, hi = -Infinity, arg = 0;
  for (let s = 0; s < ns; s++) for (let p = 0; p < 14; p++) { let v = 0;
    for (const row of S) v += row[s * 14 + p]; v /= S.length;
    vals[s * 14 + p] = v; if (v < lo) lo = v; if (v > hi) { hi = v; arg = s * 14 + p; } }
  // same normalization as the score maps in the paper: clip to the 60th-99th percentile of the valid cells
  const srt = Float32Array.from(vals).sort(), pct = q => { const x = q * (srt.length - 1), i = Math.floor(x), j = Math.min(i + 1, srt.length - 1); return srt[i] + (srt[j] - srt[i]) * (x - i); };
  lo = pct(.6); hi = pct(.99);
  simVals = vals.map(v => Math.min(1, Math.max(0, (v - lo) / (hi - lo + 1e-9)))); simArg = arg;
  const s = Math.floor(arg / 14), p = arg % 14, t0 = (s * 16 / FPS).toFixed(1), t1 = (Math.min((s + 1) * 16, M[F[cur].id].T) / FPS).toFixed(1);
  $('#simNote').innerHTML = `Average over the ${S.length} tokens of the caption. Highest similarity: <b>${PART_LABELS[p]}</b>, ${t0}–${t1} s (outlined in white).`;
  smLab.forEach((el, k) => el.classList.toggle('on', k === p));
}
function drawSim(f) {
  const [c, w, h] = fit(smC), ns = nSeg(), cw = w / ns, ch = h / 14; c.clearRect(0, 0, w, h); if (!simVals) return;
  for (let s = 0; s < ns; s++) for (let p = 0; p < 14; p++) { const [r, g, b] = magma(simVals[s * 14 + p]); c.fillStyle = `rgb(${r},${g},${b})`; c.fillRect(s * cw, p * ch, cw + .5, ch + .5); }
  const s = Math.floor(simArg / 14), p = simArg % 14; c.strokeStyle = '#fff'; c.lineWidth = 2.5; c.strokeRect(s * cw + 1.5, p * ch + 1.5, cw - 3, ch - 3);
  const x = f / (M[F[cur].id].T - 1) * w; c.fillStyle = 'rgba(255,255,255,.9)'; c.fillRect(x - 1, 0, 2, h);
  const seg = Math.min(ns - 1, Math.floor(f / 16)); simV.setHeat(Array.from({ length: 14 }, (_, k) => Math.pow(simVals[seg * 14 + k], 1.6)));
}
smC.onclick = e => { const r = smC.getBoundingClientRect(); simV.time = (e.clientX - r.left) / r.width * simV.duration; };
simV.onTick = drawSim;
async function select(i) {
  cur = i; const m = M[F[i].id]; pickers.forEach(p => p(i)); caps.forEach(c => c.textContent = '“' + m.caption + '”');
  imgV.setMotion(m); simV.setMotion(m); computeSim(); setBand(band);
  miBitmap = null; const bmp = await loadImage(F[i].id); if (cur === i) miBitmap = bmp;
}
await select(0);

// ----- pipeline diagram -----
const PIPE = { 1: ['Joint-angle Motion Image', 'Joint positions are converted to 29 anatomical joint angles of 14 joints. Each joint is written to its own 16-pixel band of a 224 × 224 image, with time along the other axis. A fixed position in the image always refers to the same joint.'],
  2: ['Token-patch late interaction (MaxSim)', 'The ViT gives 196 patch embeddings per motion and the text encoder gives one embedding per token. For each token, MaxSim takes the highest similarity over all patches. The retrieval score is the mean of these values.'],
  3: ['Masked language modeling (MLM)', 'During training, the text encoder also predicts masked words in the caption. This adds sentence context to each token embedding before matching. MLM is not used at inference.'] };
// example used in the diagram
const PX = F[0], PM = M[PX.id], PT = ['a', 'person', 'walks', 'slowly', 'forward'], MASK = 2;   // sentence of Figure 1 in the paper
const words = (id, cls, rep) => { $(id).innerHTML = PT.map((t, i) => `<i class="${i === MASK && cls ? cls : ''}">${i === MASK && rep ? rep : t}</i>`).join(''); };
words('#pipeText'); words('#pipeMask', 'mask', '[mask]'); words('#pipePred', 'pred');
$('#pipeTok').innerHTML = '<i></i>'.repeat(PT.length); $('#pipePatch').innerHTML = '<i></i>'.repeat(20) + '<b>…</b>';
new Viewer($('#pipeViewer')).setMotion(PM);
const pipeBmp = await loadImage(PX.id);
const angBmp = (() => { const A = PX.angles, T = A.length, cv = Object.assign(document.createElement('canvas'), { width: T, height: 29 }), x = cv.getContext('2d'), d = x.createImageData(T, 29);
  for (let k = 0; k < 29; k++) { let lo = Infinity, hi = -Infinity; for (let t = 0; t < T; t++) { const v = A[t][k]; if (v < lo) lo = v; if (v > hi) hi = v; }
    for (let t = 0; t < T; t++) { const [r, g, b] = magma((A[t][k] - lo) / (hi - lo + 1e-9)), o = (k * T + t) * 4; d.data[o] = r; d.data[o + 1] = g; d.data[o + 2] = b; d.data[o + 3] = 255; } }
  x.putImageData(d, 0, 0); return cv; })();
function drawPipeStatic() {
  let [c, w, h] = fit($('#pipeAng')); c.imageSmoothingEnabled = false; c.drawImage(angBmp, 0, 0, w, h);
  [c, w, h] = fit($('#pipeImg')); c.imageSmoothingEnabled = false; c.fillStyle = '#17131f'; c.fillRect(0, 0, w, h);
  const x = w * PM.T / 224; c.drawImage(pipeBmp, 0, 0, x, h); c.fillStyle = '#e5484d'; c.fillRect(x, 0, 2, h); c.font = '600 12px Inter'; c.fillText('padding', x + 8, 16);
}
// schematic similarity matrix (illustration only, as in Figure 1 of the paper)
const NP = 8, grey = v => { const g = Math.round(238 - v * 200); return `rgb(${g},${g - 3},${g - 8})`; };
const PS = (() => { let k = 5; const S = PT.map(() => Array.from({ length: NP }, () => (k = (k * 73 + 11) % 101) / 101 * .7)), arg = [5, 1, 3, 6, 2];
  arg.forEach((p, i) => S[i][p] = .82 + .04 * i); const max = S.map((r, i) => r[arg[i]]);
  return { S, arg, max, score: max.reduce((x, y) => x + y, 0) / max.length }; })();
let simStep = 0;
function drawPipeSim() {
  const n = PT.length, k = Math.min(simStep, n - 1), L = 70;
  let [c, w, h] = fit($('#pipeSim')); c.clearRect(0, 0, w, h); const cw = (w - L) / NP, ch = h / n; c.textBaseline = 'middle'; c.textAlign = 'right';
  for (let i = 0; i < n; i++) { c.font = (i === k ? '700 ' : '500 ') + '13px Inter'; c.fillStyle = i === k ? '#f2711c' : '#6f665c'; c.fillText(PT[i], L - 8, (i + .5) * ch);
    for (let j = 0; j < NP; j++) { c.fillStyle = grey(PS.S[i][j]); c.fillRect(L + j * cw, i * ch, cw - 2, ch - 2); } }
  c.strokeStyle = '#f2711c'; c.lineWidth = 3; for (let i = 0; i <= k; i++) c.strokeRect(L + PS.arg[i] * cw + 1.5, i * ch + 1.5, cw - 5, ch - 5);
  [c, w, h] = fit($('#pipeMax')); c.clearRect(0, 0, w, h);
  for (let i = 0; i < n; i++) { if (i <= k) { c.fillStyle = grey(PS.max[i]); c.fillRect(0, i * ch, w, ch - 2); }
    else { c.strokeStyle = '#b0a698'; c.lineWidth = 1; c.strokeRect(.5, i * ch + .5, w - 1, ch - 3); } }
  const done = simStep >= n - 1, sc = $('#pipeScore'); sc.style.background = done ? grey(PS.score) : ''; sc.classList.toggle('on', done);
  [...$('#pipeTok').children].forEach((x, i) => x.classList.toggle('hit', i === k));
  [...$('#pipePatch').children].forEach((x, i) => x.classList.toggle('hit', i === PS.arg[k] * 2 + 3));
}
drawPipeStatic(); drawPipeSim();
addEventListener('resize', () => { drawPipeStatic(); drawPipeSim(); });
setInterval(() => { simStep = (simStep + 1) % (PT.length + 3); drawPipeSim(); }, 1000);
let pipeG = 1, pipeAuto = true;
function setPipe(gp) { pipeG = gp;
  document.querySelectorAll('#pipe .pbox').forEach(n => n.classList.toggle('on', n.dataset.g == gp));
  [...$('#pipeTabs').children].forEach(b => b.classList.toggle('on', b.dataset.g == gp));
  $('#pipeDesc').innerHTML = `<b>${PIPE[gp][0]}</b>${PIPE[gp][1]}`; }
$('#pipeTabs').onclick = e => { const b = e.target.closest('button'); if (b) { pipeAuto = false; setPipe(+b.dataset.g); } };
document.querySelectorAll('#pipe .pbox').forEach(n => n.onmouseenter = () => { pipeAuto = false; setPipe(+n.dataset.g); });
setPipe(1);
setInterval(() => { if (pipeAuto) setPipe(pipeG % 3 + 1); }, 6000);

// ----- retrieval -----
$('#galleryN').textContent = D.gallery_size.toLocaleString('en-US');
const cards = Array.from({ length: 5 }, () => { const el = document.createElement('div'); el.className = 'res';
  el.innerHTML = '<div class="stage"><div class="viewer"></div></div><div class="meta"><div class="rank"></div><div class="cap"></div></div>';
  $('#resultCards').appendChild(el); return { el, v: new Viewer(el.querySelector('.viewer'), pick(TEX[1])) }; });
const markQ = chips($('#queryChips'), D.retrieval.map(r => r.query), q => showQuery(q));
function showQuery(q) {
  const R = D.retrieval[q]; markQ(q); $('#queryText').textContent = '“' + R.query + '”';
  R.results.forEach((res, k) => { const c = cards[k]; c.v.setMotion(M[res.id]); c.el.classList.toggle('gt', res.gt);
    c.el.querySelector('.rank').innerHTML = `<span>#${k + 1}</span>` + (res.gt ? '<span class="badge">ground truth</span>' : `<span style="color:var(--sub);font-weight:500">${res.score.toFixed(3)}</span>`);
    c.el.querySelector('.cap').textContent = M[res.id].caption; });
}
showQuery(0);

// ----- results (Table 2 of the paper): [R@1,R@2,R@3,R@5,R@10,MedR] for T2M then M2T -----
const _ = null, TAB = {
  H: [['TMR', [8.92, 12.04, 16.33, 22.06, 33.37, 25], [9.44, 11.84, 16.90, 22.92, 32.21, 26]],
    ['CAR', [10.10, 13.50, 18.96, 26.42, 37.28, 19.5], [11.18, 13.85, 20.19, 26.65, 36.37, 20.5]],
    ['KinMo †', [9.05, 15.23, 20.47, 28.62, 41.60, 16], [9.01, 15.92, 21.42, 29.50, 41.43, 16]],
    ['PL-TMR †', [11.00, 17.02, 22.18, 29.48, 43.43, 14], [12.25, 14.95, 21.45, 28.34, 39.11, 19]],
    ['Lyu et al.', [11.80, 17.11, 23.25, 30.81, 43.36, 14], [12.39, 15.55, 22.17, 29.25, 40.34, 17]],
    ['MoPatch', [11.52, 15.78, 21.94, 29.15, 40.78, 17], [11.70, 14.67, 21.94, 29.08, 38.73, 18]],
    ['MoPatch-L', [12.07, 16.88, 22.88, 30.36, 42.36, 15], [12.29, 15.65, 22.51, 29.36, 40.10, 17]],
    ['SGAR †', [12.86, _, 23.52, 30.75, 43.00, 15], [13.82, _, 23.38, 30.09, 41.83, 16]],
    ['SGAR-L †', [11.27, 16.43, 21.59, 28.50, 41.37, 16], [11.07, 14.10, 20.84, 27.38, 39.37, 17]],
    ['Multi-Modal MR †', [8.78, _, 19.19, 27.10, 40.69, 16], [9.32, _, 20.78, 27.64, 41.61, 15]],
    ['MotionColBert', [11.87, 18.13, 23.53, 31.71, 43.80, 14], [13.10, 16.21, 22.82, 30.45, 41.45, 16], 1],
    ['MotionColBert-L', [13.76, 19.18, 26.22, 34.89, 48.08, 11], [13.76, 17.42, 25.47, 33.22, 44.74, 13], 1]],
  K: [['TMR', [10.05, 13.87, 20.74, 30.03, 44.66, 14], [11.83, 13.74, 22.14, 29.39, 38.55, 16]],
    ['CAR', [13.87, 19.63, 25.78, 37.22, 53.01, 11], [13.01, 14.69, 24.93, 32.53, 46.74, 14]],
    ['Lyu et al.', [15.13, 23.74, 31.61, 36.81, 54.12, 8], [15.01, 19.47, 30.06, 35.63, 47.53, 10.5]],
    ['MoPatch', [_, _, 28.60, 34.33, 50.78, 10], [_, _, 26.14, 34.70, 44.23, 13]],
    ['MoPatch-L', [_, _, 28.08, 33.89, 50.31, 10], [_, _, 25.92, 34.07, 44.60, 13]],
    ['SGAR †', [16.75, _, 30.48, 40.00, 53.61, 9], [14.46, _, 25.54, 35.54, 48.31, 11]],
    ['SGAR-L †', [16.39, 23.01, 30.36, 39.88, 54.70, 8], [14.58, 16.87, 25.90, 36.02, 49.76, 11]],
    ['MotionColBert', [13.86, 23.01, 32.29, 43.37, 59.28, 7], [14.46, 16.75, 25.78, 35.06, 49.64, 11], 1],
    ['MotionColBert-L', [16.27, 22.77, 30.60, 42.65, 56.39, 8], [16.02, 17.71, 28.80, 38.80, 51.33, 9], 1]] };
const st = { data: 'H', dir: 0, metric: 4 };
function renderBars(el, rows, lowerBetter) {
  const vals = rows.map(r => r[1]).filter(v => v != null), max = Math.max(...vals), best = lowerBetter ? Math.min(...vals) : max;
  el.innerHTML = rows.map(([name, v, ours]) => `<div class="bar${ours ? ' ours' : ''}${v === best ? ' best' : ''}"><span class="name">${name}</span>
    <span class="track"><span class="fill" style="display:block;width:${v == null ? 0 : v / max * 100}%"></span></span><span class="val">${v == null ? '–' : v.toFixed(lowerBetter ? 1 : 2)}</span></div>`).join('');
}
const drawBars = () => renderBars($('#bars'), TAB[st.data].map(r => [r[0], r[1 + st.dir][st.metric], r[3]]), st.metric === 5);
for (const [id, key] of [['segData', 'data'], ['segDir', 'dir'], ['segMetric', 'metric']])
  $('#' + id).onclick = e => { const b = e.target.closest('button'); if (!b) return; st[key] = key === 'data' ? b.dataset.v : +b.dataset.v;
    [...b.parentNode.children].forEach(x => x.classList.toggle('on', x === b)); drawBars(); };
drawBars();
renderBars($('#ablBars'), [['Pos + Global', 42.36], ['Pos + Global + MLM', 40.02], ['Pos + MaxSim', 43.17], ['Pos + MaxSim + MLM', 44.18],
  ['Angle + Global', 44.72], ['Angle + Global + MLM', 41.08], ['Angle + MaxSim', 45.64], ['Angle + MaxSim + MLM', 48.08, 1]], false);

$('#copyBib').onclick = async e => { await navigator.clipboard.writeText($('#bibtex').textContent); e.target.textContent = 'Copied'; setTimeout(() => e.target.textContent = 'Copy BibTeX', 1500); };
requestAnimationFrame(loop);
