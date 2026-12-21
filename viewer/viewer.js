// Minimal .romi test viewer: reads the package (docs/romi-format.md), extracts
// the outer surface of the tetrahedral mesh and evaluates the reduced model
//   u = F · (phi(p)^T A)
// on the surface nodes each time a parameter changes.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const DEFAULT_ROMI = '../examples/IPC_PP_demo.romi';
const $ = (id) => document.getElementById(id);

// ── .romi parsing ────────────────────────────────────────────

function readMatrix(buf) {
  const dv = new DataView(buf);
  const rows = dv.getInt32(0, true), cols = dv.getInt32(4, true);
  if (buf.byteLength !== 8 + rows * cols * 4) throw new Error('matrix size mismatch');
  return { rows, cols, data: new Float32Array(buf.slice(8)) };
}

function readMesh(buf) {
  const dv = new DataView(buf);
  const nNodes = dv.getInt32(0, true), nElems = dv.getInt32(4, true), flag = dv.getInt32(8, true);
  const sizeV1 = 8 + nNodes * 12 + nElems * 16;
  const sizeV2 = 12 + nNodes * 12 + flag * nNodes * 4 + nElems * 16;
  let off, version, hasIds = false;
  if ((flag === 0 || flag === 1) && buf.byteLength === sizeV2) { off = 12; version = 2; hasIds = flag === 1; }
  else if (buf.byteLength === sizeV1) { off = 8; version = 1; }
  else throw new Error('unrecognised mesh block');
  const positions = new Float32Array(buf.slice(off, off + nNodes * 12)); off += nNodes * 12;
  if (hasIds) off += nNodes * 4;
  const conn = new Int32Array(buf.slice(off, off + nElems * 16));
  return { nNodes, nElems, positions, conn, version, hasIds };
}

// Minimal ZIP reader (stored / deflate entries, no ZIP64) using the browser's
// native DecompressionStream.
function zipEntries(buf) {
  const dv = new DataView(buf);
  let eocd = buf.byteLength - 22;
  while (eocd >= 0 && dv.getUint32(eocd, true) !== 0x06054b50) eocd--;
  if (eocd < 0) throw new Error('not a ZIP file');
  const count = dv.getUint16(eocd + 10, true);
  let p = dv.getUint32(eocd + 16, true);
  const entries = {};
  const dec = new TextDecoder();
  for (let i = 0; i < count; i++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('corrupt ZIP directory');
    const method = dv.getUint16(p + 10, true), size = dv.getUint32(p + 20, true);
    const nameLen = dv.getUint16(p + 28, true), extraLen = dv.getUint16(p + 30, true), commentLen = dv.getUint16(p + 32, true);
    const local = dv.getUint32(p + 42, true);
    const name = dec.decode(new Uint8Array(buf, p + 46, nameLen));
    const start = local + 30 + dv.getUint16(local + 26, true) + dv.getUint16(local + 28, true);
    entries[name] = { method, start, size };
    p += 46 + nameLen + extraLen + commentLen;
  }
  return {
    has: (n) => n in entries,
    names: () => Object.keys(entries),
    async read(n) {
      const e = entries[n];
      const raw = new Uint8Array(buf, e.start, e.size);
      if (e.method === 0) return raw.slice().buffer;
      if (e.method !== 8) throw new Error(`unsupported compression in ${n}`);
      return new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer();
    },
  };
}

async function readRomi(arrayBuffer) {
  const zip = zipEntries(arrayBuffer);
  const mesh = readMesh(await zip.read('model'));
  const families = {};
  for (const name of zip.names()) {
    const m = name.match(/^families\/(.+)\/aa\.bin$/);
    if (!m) continue;
    const aa = readMatrix(await zip.read(name));
    const ff = readMatrix(await zip.read(`families/${m[1]}/ff.bin`));
    if (aa.cols !== ff.cols || ff.rows !== 3 * mesh.nNodes) throw new Error(`inconsistent family ${m[1]}`);
    families[m[1]] = { aa, ff };
  }
  const json = async (n) => (zip.has(n) ? JSON.parse(new TextDecoder().decode(await zip.read(n))) : {});
  return { mesh, families, defaults: await json('defaults.json'), bounds: await json('bounds.json') };
}

// ── Outer surface of a tetrahedral mesh ──────────────────────
// A face is on the boundary when it belongs to exactly one tetrahedron.
// It is oriented so that its normal points away from the tet's 4th vertex.

function extractSurface(mesh) {
  const { nNodes, nElems, conn, positions: P } = mesh;
  const N = nNodes;
  const faces = new Map();
  // Face f of a tet uses local vertices F[f][0..2]; F[f][3] is the opposite vertex.
  const F = [1, 2, 3, 0, 0, 3, 2, 1, 0, 1, 3, 2, 0, 2, 1, 3];
  // Display-only guard: skip elements whose longest edge is > 5x the median one
  // (defects of the source mesh would otherwise draw long spikes).
  const d2 = (a, b) => {
    const x = P[3 * a] - P[3 * b], y = P[3 * a + 1] - P[3 * b + 1], z = P[3 * a + 2] - P[3 * b + 2];
    return x * x + y * y + z * z;
  };
  const maxEdge = new Float32Array(nElems);
  for (let e = 0; e < nElems; e++) {
    const a = conn[4 * e], b = conn[4 * e + 1], c = conn[4 * e + 2], d = conn[4 * e + 3];
    maxEdge[e] = Math.max(d2(a, b), d2(a, c), d2(a, d), d2(b, c), d2(b, d), d2(c, d));
  }
  const limit = 25 * maxEdge.slice().sort()[nElems >> 1]; // squared lengths: 5^2
  let skipped = 0;
  for (let e = 0; e < nElems; e++) {
    if (maxEdge[e] > limit) { skipped++; continue; }
    for (let f = 0; f < 4; f++) {
      let a = conn[4 * e + F[4 * f]], b = conn[4 * e + F[4 * f + 1]], c = conn[4 * e + F[4 * f + 2]], t;
      if (a > b) { t = a; a = b; b = t; }
      if (b > c) { t = b; b = c; c = t; }
      if (a > b) { t = a; a = b; b = t; }
      const key = (a * N + b) * N + c;
      if (faces.has(key)) faces.delete(key);
      else faces.set(key, 4 * e + f);
    }
  }
  const map = new Int32Array(N).fill(-1);
  const nodes = [];
  const tris = new Uint32Array(faces.size * 3);
  let i = 0;
  for (const ef of faces.values()) {
    const e = ef >> 2, f = ef & 3;
    const a = conn[4 * e + F[4 * f]], b = conn[4 * e + F[4 * f + 1]], c = conn[4 * e + F[4 * f + 2]], d = conn[4 * e + F[4 * f + 3]];
    const ux = P[3 * b] - P[3 * a], uy = P[3 * b + 1] - P[3 * a + 1], uz = P[3 * b + 2] - P[3 * a + 2];
    const vx = P[3 * c] - P[3 * a], vy = P[3 * c + 1] - P[3 * a + 1], vz = P[3 * c + 2] - P[3 * a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const out = nx * (P[3 * a] - P[3 * d]) + ny * (P[3 * a + 1] - P[3 * d + 1]) + nz * (P[3 * a + 2] - P[3 * d + 2]) >= 0;
    for (const node of out ? [a, b, c] : [a, c, b]) {
      if (map[node] < 0) { map[node] = nodes.length; nodes.push(node); }
      tris[i++] = map[node];
    }
  }
  return { nodes: Int32Array.from(nodes), tris, skipped };
}

// ── Reduced model evaluation ─────────────────────────────────

function features(p, nFeat) {
  const { x1, x2, x3, x4, x5, x6, x7 = 0 } = p;
  const phi = [1, x1, x2, x3, x4, x5, x6, x1 * x2, x1 * x3, x1 * x1, x2 * x2, x7, x1 * x7, x7 * x7];
  return phi.slice(0, nFeat);
}

function modeWeights(fam, p) {
  const { rows: P, cols: K, data: A } = fam.aa;
  const phi = features(p, P);
  const w = new Float64Array(K);
  for (let r = 0; r < P; r++) for (let k = 0; k < K; k++) w[k] += phi[r] * A[r * K + k];
  return w;
}

// ── Viewer state ─────────────────────────────────────────────

const S = { romi: null, surf: null, famName: null, ffSurf: null, K: 0, presets: {}, geom: null, base: null, mesh: null, edges: null };

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
$('view').appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf6f7f9);
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1e5);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa3ad, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
scene.add(sun);

function resize() {
  const el = $('view');
  renderer.setSize(el.clientWidth, el.clientHeight);
  camera.aspect = el.clientWidth / Math.max(1, el.clientHeight);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe($('view'));
renderer.setAnimationLoop(() => { sun.position.copy(camera.position); controls.update(); renderer.render(scene, camera); });

// Colormap (viridis, 5 stops)
const CMAP = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function cmap(t) {
  t = Math.min(1, Math.max(0, t)) * (CMAP.length - 1);
  const i = Math.min(CMAP.length - 2, Math.floor(t)), f = t - i;
  return CMAP[i].map((c, j) => (c + f * (CMAP[i + 1][j] - c)) / 255);
}
$('bar').style.background = `linear-gradient(90deg, ${CMAP.map((c) => `rgb(${c})`).join(',')})`;

function buildScene() {
  const { mesh } = S.romi;
  const { nodes, tris } = S.surf;
  const n = nodes.length;
  S.base = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) S.base[3 * i + c] = mesh.positions[3 * nodes[i] + c];
  if (S.mesh) { scene.remove(S.mesh); scene.remove(S.edges); S.geom.dispose(); }
  S.geom = new THREE.BufferGeometry();
  S.geom.setAttribute('position', new THREE.BufferAttribute(S.base.slice(), 3));
  S.geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  S.geom.setIndex(new THREE.BufferAttribute(tris, 1));
  S.geom.computeBoundingSphere();
  S.mesh = new THREE.Mesh(S.geom, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, metalness: 0, side: THREE.DoubleSide }));
  S.edges = new THREE.LineSegments(new THREE.WireframeGeometry(S.geom), new THREE.LineBasicMaterial({ color: 0x1b1f24, transparent: true, opacity: 0.15 }));
  S.edges.visible = $('edges').checked;
  scene.add(S.mesh, S.edges);
  const bs = S.geom.boundingSphere;
  controls.target.copy(bs.center);
  camera.position.copy(bs.center).add(new THREE.Vector3(0.9, 1.4, 1.6).normalize().multiplyScalar(bs.radius * 3.2));
  camera.near = bs.radius / 100; camera.far = bs.radius * 100; camera.updateProjectionMatrix();
}

function selectFamily(name) {
  S.famName = name;
  const fam = S.romi.families[name];
  const { nodes } = S.surf;
  const K = fam.ff.cols;
  S.K = K;
  S.ffSurf = new Float32Array(nodes.length * 3 * K);
  for (let i = 0; i < nodes.length; i++) {
    S.ffSurf.set(fam.ff.data.subarray(nodes[i] * 3 * K, nodes[i] * 3 * K + 3 * K), i * 3 * K);
  }
  $('x7box').hidden = fam.aa.rows < 14;
  const sel = $('preset');
  sel.innerHTML = '';
  const presets = S.presets[name] || [];
  presets.forEach((p, i) => sel.add(new Option(p.name, i)));
  if (!presets.length) sel.add(new Option('Model defaults (defaults.json)', 'defaults'));
  sel.value = presets.length ? '0' : 'defaults';
  applyPreset();
}

// Every slider is bounded by the validity range of the model (bounds.json):
// the viewer never extrapolates.
function setupSliders() {
  const b = S.romi.bounds, d = S.romi.defaults[S.famName] || {};
  const cfg = { x1: 'density', x4: 'temperature', x5: 'flowRate', x6: 'packingPressure' };
  for (const [id, key] of Object.entries(cfg)) {
    const r = b[key] || { min: d[id] ?? 0, max: d[id] ?? 0, defaultValue: d[id] ?? 0 };
    Object.assign($(id), { min: r.min, max: r.max, value: d[id] ?? r.defaultValue });
    $(id).disabled = r.min === r.max;
  }
}

// a(T), b(T) [, c(T)] are not user inputs: they are computed from the
// material's viscosity law and the melt temperature, then fed to the model.
function viscosityDescriptors() {
  const v = $('preset').value, T = +$('x4').value;
  if (v === 'defaults') {
    const d = S.romi.defaults[S.famName] || {};
    $('matnote').textContent = 'No viscosity law for this family in materials.json: a, b fixed at the model defaults.';
    return { x2: d.x2 ?? 0, x3: d.x3 ?? 0, x7: d.x7 ?? 0 };
  }
  const p = S.presets[S.famName][+v];
  $('matnote').textContent = 'a = a0 + a1·T, b = b0 + b1·T (viscosity law of the material, see docs/pgd-method.md §5).';
  return { x2: p.a0 + p.a1 * T, x3: p.b0 + p.b1 * T, x7: p.c0 !== undefined ? p.c0 + p.c1 * T : 0 };
}

function applyPreset() {
  const v = $('preset').value;
  if (v !== 'defaults') {
    const x1 = $('x1');
    x1.value = Math.min(+x1.max, Math.max(+x1.min, S.presets[S.famName][+v].density));
  }
  update();
}

function params() {
  const p = viscosityDescriptors();
  for (const k of ['x1', 'x4', 'x5', 'x6']) p[k] = +$(k).value;
  $('x2').value = p.x2.toFixed(4);
  $('x3').value = p.x3.toFixed(5);
  $('x7').value = p.x7.toFixed(6);
  return p;
}

function update() {
  if (!S.ffSurf) return;
  const p = params();
  const units = { x1: 'g/cm³', x4: '°C', x5: 'cm³/s', x6: 'MPa' };
  for (const k of ['x1', 'x4', 'x5', 'x6']) $('v_' + k).textContent = `${p[k]} ${units[k]}`;
  $('v_scale').textContent = `×${$('scale').value}`;

  const t0 = performance.now();
  const w = modeWeights(S.romi.families[S.famName], p);
  const n = S.surf.nodes.length, K = S.K, ff = S.ffSurf;
  const u = new Float32Array(n * 3);
  const mag = new Float32Array(n);
  let mn = Infinity, mx = 0;
  for (let i = 0; i < n; i++) {
    let s2 = 0;
    for (let c = 0; c < 3; c++) {
      const row = (3 * i + c) * K;
      let s = 0;
      for (let k = 0; k < K; k++) s += ff[row + k] * w[k];
      u[3 * i + c] = s; s2 += s * s;
    }
    mag[i] = Math.sqrt(s2);
    if (mag[i] < mn) mn = mag[i];
    if (mag[i] > mx) mx = mag[i];
  }
  const dt = performance.now() - t0;

  const scale = +$('scale').value;
  const pos = S.geom.attributes.position.array, col = S.geom.attributes.color.array;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) pos[3 * i + c] = S.base[3 * i + c] + scale * u[3 * i + c];
    col.set(cmap((mag[i] - mn) / (mx - mn || 1)), 3 * i);
  }
  S.geom.attributes.position.needsUpdate = true;
  S.geom.attributes.color.needsUpdate = true;
  S.geom.computeVertexNormals();
  if (S.edges.visible) { S.edges.geometry.dispose(); S.edges.geometry = new THREE.WireframeGeometry(S.geom); }

  $('lmin').textContent = mn.toFixed(3);
  $('lmax').textContent = mx.toFixed(3);
  $('stats').innerHTML = `max |u| = <b>${mx.toFixed(3)} mm</b><br>modes K = ${K}<br>evaluation: ${dt.toFixed(1)} ms (${n} surface nodes)`;
}

// ── Loading ──────────────────────────────────────────────────

async function load(arrayBuffer, label) {
  $('overlay').hidden = false;
  $('overlay').textContent = `Reading ${label}…`;
  await new Promise((r) => setTimeout(r, 20));
  try {
    const t0 = performance.now();
    S.romi = await readRomi(arrayBuffer);
    const t1 = performance.now();
    $('overlay').textContent = 'Extracting the outer surface…';
    await new Promise((r) => setTimeout(r, 20));
    const t2 = performance.now();
    S.surf = extractSurface(S.romi.mesh);
    console.log(`[romi] read ${(t1 - t0).toFixed(0)} ms, surface ${(performance.now() - t2).toFixed(0)} ms`);
    buildScene();
    const fams = Object.keys(S.romi.families);
    const m = S.romi.mesh;
    $('info').innerHTML = `<b>${label}</b><br>${m.nNodes.toLocaleString('en')} nodes · ${m.nElems.toLocaleString('en')} tetrahedra · mesh v${m.version}<br>` +
      fams.map((f) => `${f}: ${S.romi.families[f].aa.rows} features × ${S.romi.families[f].aa.cols} modes`).join("<br>") +
      (S.surf.skipped ? `<br>${S.surf.skipped} distorted elements hidden (mesh defect)` : "");
    $('family').innerHTML = '';
    fams.forEach((f) => $('family').add(new Option(f, f)));
    $('famRow').hidden = fams.length < 2;
    S.famName = fams[0];
    setupSliders();
    selectFamily(fams[0]);
    $('stats').hidden = $('legend').hidden = false;
    $('overlay').hidden = true;
  } catch (err) {
    console.error(err);
    $('overlay').textContent = `Could not read ${label}: ${err.message}`;
  }
}

$('drop').onclick = () => $('file').click();
$('file').onchange = async (e) => { const f = e.target.files[0]; if (f) load(await f.arrayBuffer(), f.name); };
$('drop').ondragover = (e) => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('view').ondragover = (e) => e.preventDefault();
const onDrop = async (e) => {
  e.preventDefault(); $('drop').classList.remove('over');
  const f = e.dataTransfer.files[0]; if (f) load(await f.arrayBuffer(), f.name);
};
$('drop').ondrop = onDrop; $('view').ondrop = onDrop;

$('family').onchange = (e) => { S.famName = e.target.value; setupSliders(); selectFamily(e.target.value); };
$('preset').onchange = applyPreset;
for (const id of ['x1', 'x4', 'x5', 'x6', 'scale']) $(id).oninput = update;
$('edges').onchange = (e) => { S.edges.visible = e.target.checked; update(); };

(async () => {
  try { S.presets = await (await fetch('materials.json')).json(); } catch { S.presets = {}; }
  try {
    const r = await fetch(DEFAULT_ROMI);
    if (!r.ok) throw new Error(r.status);
    await load(await r.arrayBuffer(), DEFAULT_ROMI.split('/').pop());
  } catch {
    $('overlay').textContent = 'Drop a .romi file in the left panel to start.';
  }
})();
