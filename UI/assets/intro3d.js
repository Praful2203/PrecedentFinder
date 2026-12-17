// PrecedentFinder — 3D scroll-driven introduction: a walk through an Indian court.
//
// The camera climbs the steps of a court, walks down a hall of records, watches a search
// pull the right case files off the shelves, reads a granted and a rejected judgment side by side in the Book of Precedent, and ends in a
// courtroom where the gavel falls. The data is real: there is one case file on the shelves
// for every judgment in the dataset (green spine = bail granted, red = rejected), ordered by
// category and by the PCA projection of its embedding so that similar cases stand together.
// The files pulled in the search chapter are the true top matches for the sample query.

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const root = document.querySelector('#intro3d');
const canvas = document.querySelector('#i3-canvas');
const labelLayer = document.querySelector('#i3-labels');
const fade = document.querySelector('#i3-fade');
const chapters = [...document.querySelectorAll('.i3-chapter')];
const dots = [...document.querySelectorAll('.i3-progress button')];
const hint = document.querySelector('.i3-scroll-hint');
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const STAGES = 6;
const SPEED = 1.17; // the last chapter is reached at ~85% of the scroll; the rest is the exit

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t); };
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const lerp = (a, b, t) => a + (b - a) * t;
function mulberry(seed) { return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const rand = mulberry(1200);
const V = (x, y, z) => new THREE.Vector3(x, y, z);

// ---------- procedural textures ----------
function canvasTex(w, h, draw, repeat) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d', { willReadFrequently: true }), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 16;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat[0], repeat[1]); }
  return t;
}
function drawMarble(g, w, h, base, vein, seed = 7) {
  g.fillStyle = base; g.fillRect(0, 0, w, h);
  const r = mulberry(seed);
  for (let k = 0; k < 26; k++) {
    g.strokeStyle = vein; g.globalAlpha = 0.05 + r() * 0.12; g.lineWidth = 0.6 + r() * 2.2;
    g.beginPath(); let x = r() * w, y = r() * h; g.moveTo(x, y);
    for (let s = 0; s < 14; s++) { x += (r() - 0.5) * 90; y += (r() - 0.3) * 60; g.lineTo(x, y); }
    g.stroke();
  }
  g.globalAlpha = 1;
}
const marbleTex = (base, vein, repeat) => canvasTex(512, 512, (g, w, h) => drawMarble(g, w, h, base, vein), repeat);
function checkerTex(a, b, repeat) {
  return canvasTex(512, 512, (g, w, h) => {
    const n = 4, s = w / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      drawMarble(g, s, s, (i + j) % 2 ? b : a, (i + j) % 2 ? '#5d554a' : '#8d8274', i * 4 + j);
      const img = g.getImageData(0, 0, s, s); g.putImageData(img, i * s, j * s);
    }
    g.strokeStyle = 'rgba(30,24,16,.45)'; g.lineWidth = 2;
    for (let i = 0; i <= n; i++) { g.beginPath(); g.moveTo(i * s, 0); g.lineTo(i * s, h); g.stroke(); g.beginPath(); g.moveTo(0, i * s); g.lineTo(w, i * s); g.stroke(); }
  }, repeat);
}
function woodTex(base, repeat) {
  return canvasTex(256, 512, (g, w, h) => {
    g.fillStyle = base; g.fillRect(0, 0, w, h);
    const r = mulberry(11);
    for (let k = 0; k < 90; k++) {
      g.strokeStyle = r() > 0.5 ? 'rgba(0,0,0,.16)' : 'rgba(255,220,170,.06)'; g.lineWidth = 0.5 + r() * 2;
      const x = r() * w; g.beginPath(); g.moveTo(x, 0);
      g.bezierCurveTo(x + (r() - 0.5) * 30, h * 0.33, x + (r() - 0.5) * 30, h * 0.66, x + (r() - 0.5) * 20, h); g.stroke();
    }
  }, repeat);
}
function textTex(text, opts = {}) {
  const { w = 2048, h = 256, font = '600 150px "Cormorant Garamond", Georgia, serif', color = '#e9c98a', bg = null, spacing = 18 } = opts;
  return canvasTex(w, h, (g) => {
    if (bg) { g.fillStyle = bg; g.fillRect(0, 0, w, h); }
    g.font = font; g.fillStyle = color; g.textAlign = 'center'; g.textBaseline = 'middle';
    if ('letterSpacing' in g) g.letterSpacing = `${spacing}px`;
    const fit = Math.min(1, (w * 0.9) / g.measureText(text).width);
    if (fit < 1) { const px = parseFloat(font.match(/(\d+)px/)[1]) * fit; g.font = font.replace(/\d+px/, `${Math.floor(px)}px`); if ('letterSpacing' in g) g.letterSpacing = `${spacing * fit}px`; }
    g.shadowColor = 'rgba(0,0,0,.55)'; g.shadowBlur = 6; g.shadowOffsetY = 3;
    g.fillText(text, w / 2, h / 2 + 6);
  });
}


// ---------- sound design: everything is synthesised with Web Audio, no audio files ----------
const Sound = (() => {
  let ctx = null, master = null, verb = null, on = false, hum = null;
  function impulse(sec, decay) {
    const len = ctx.sampleRate * sec, buf = ctx.createBuffer(2, len, ctx.sampleRate);
    for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay); }
    return buf;
  }
  function noise(sec) {
    const len = ctx.sampleRate * sec, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    const src = ctx.createBufferSource(); src.buffer = buf; return src;
  }
  function init() {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    master = ctx.createGain(); master.gain.value = 0; master.connect(ctx.destination);
    verb = ctx.createConvolver(); verb.buffer = impulse(3.2, 2.6);
    const wet = ctx.createGain(); wet.gain.value = 0.55; verb.connect(wet); wet.connect(master);
    // the hall: a low, slowly breathing drone and a soft room tone
    hum = ctx.createGain(); hum.gain.value = 0.05; hum.connect(master); hum.connect(verb);
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 420; lp.connect(hum);
    [[55, 0], [82.4, 4], [110, -6], [164.8, 3]].forEach(([f, det], k) => {
      const o = ctx.createOscillator(); o.type = k % 2 ? 'triangle' : 'sine'; o.frequency.value = f; o.detune.value = det;
      const g = ctx.createGain(); g.gain.value = [0.5, 0.25, 0.18, 0.08][k];
      const lfo = ctx.createOscillator(); lfo.frequency.value = 0.05 + k * 0.03; const lg = ctx.createGain(); lg.gain.value = g.gain.value * 0.5; lfo.connect(lg); lg.connect(g.gain); lfo.start();
      o.connect(g); g.connect(lp); o.start();
    });
    const room = noise(4); room.loop = true; const rf = ctx.createBiquadFilter(); rf.type = 'bandpass'; rf.frequency.value = 500; rf.Q.value = 0.4;
    const rg = ctx.createGain(); rg.gain.value = 0.012; room.connect(rf); rf.connect(rg); rg.connect(master); room.start();
  }
  return {
    get on() { return on; },
    toggle() {
      if (!ctx) init();
      on = !on;
      if (ctx.state === 'suspended') ctx.resume();
      master.gain.cancelScheduledValues(ctx.currentTime);
      master.gain.setTargetAtTime(on ? 0.9 : 0, ctx.currentTime, 0.4);
      return on;
    },
    whoosh(strength = 1) {
      if (!on) return;
      const t = ctx.currentTime, src = noise(1.4), bp = ctx.createBiquadFilter(), g = ctx.createGain();
      bp.type = 'bandpass'; bp.Q.value = 1.2; bp.frequency.setValueAtTime(250, t); bp.frequency.exponentialRampToValueAtTime(1800, t + 0.55); bp.frequency.exponentialRampToValueAtTime(400, t + 1.3);
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.22 * strength, t + 0.35); g.gain.exponentialRampToValueAtTime(0.001, t + 1.35);
      src.connect(bp); bp.connect(g); g.connect(master); g.connect(verb); src.start(t); src.stop(t + 1.4);
    },
    chime() {
      if (!on) return;
      const t = ctx.currentTime;
      [880, 1318.5, 1760].forEach((f, k) => {
        const o = ctx.createOscillator(), g = ctx.createGain(); o.type = 'sine'; o.frequency.value = f;
        g.gain.setValueAtTime(0, t + k * 0.09); g.gain.linearRampToValueAtTime(0.07 / (k + 1), t + k * 0.09 + 0.01); g.gain.exponentialRampToValueAtTime(0.0001, t + k * 0.09 + 1.8);
        o.connect(g); g.connect(master); g.connect(verb); o.start(t + k * 0.09); o.stop(t + 2.2);
      });
    },
    paper() {
      if (!on) return;
      const t = ctx.currentTime, src = noise(0.25), hp = ctx.createBiquadFilter(), g = ctx.createGain();
      hp.type = 'highpass'; hp.frequency.value = 2500; g.gain.setValueAtTime(0.05, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.22);
      src.connect(hp); hp.connect(g); g.connect(master); src.start(t);
    },
    gavel() {
      if (!on) return;
      const t = ctx.currentTime;
      // the wooden knock: a pitched thump plus a short filtered click, into a big hall reverb
      const o = ctx.createOscillator(), og = ctx.createGain(); o.type = 'sine';
      o.frequency.setValueAtTime(190, t); o.frequency.exponentialRampToValueAtTime(70, t + 0.18);
      og.gain.setValueAtTime(0.9, t); og.gain.exponentialRampToValueAtTime(0.001, t + 0.35);
      o.connect(og); og.connect(master); og.connect(verb); o.start(t); o.stop(t + 0.4);
      const n = noise(0.12), bp = ctx.createBiquadFilter(), ng = ctx.createGain(); bp.type = 'bandpass'; bp.frequency.value = 1400; bp.Q.value = 0.9;
      ng.gain.setValueAtTime(0.7, t); ng.gain.exponentialRampToValueAtTime(0.001, t + 0.09);
      n.connect(bp); bp.connect(ng); ng.connect(master); ng.connect(verb); n.start(t);
      // a low swell after the strike
      const sw = ctx.createOscillator(), sg = ctx.createGain(); sw.type = 'triangle'; sw.frequency.value = 55;
      sg.gain.setValueAtTime(0, t); sg.gain.linearRampToValueAtTime(0.25, t + 0.4); sg.gain.exponentialRampToValueAtTime(0.001, t + 3.5);
      sw.connect(sg); sg.connect(verb); sw.start(t); sw.stop(t + 3.6);
    },
    door() {
      if (!on) return;
      const t = ctx.currentTime, o = ctx.createOscillator(), g = ctx.createGain(), f = ctx.createBiquadFilter();
      o.type = 'sawtooth'; o.frequency.setValueAtTime(70, t); o.frequency.linearRampToValueAtTime(52, t + 1.6);
      f.type = 'lowpass'; f.frequency.value = 300; g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.06, t + 0.3); g.gain.exponentialRampToValueAtTime(0.001, t + 1.8);
      o.connect(f); f.connect(g); g.connect(master); g.connect(verb); o.start(t); o.stop(t + 1.9);
    },
  };
})();
const soundBtn = document.querySelector('.i3-sound');
soundBtn?.addEventListener('click', () => {
  const on = Sound.toggle();
  soundBtn.setAttribute('aria-pressed', String(on));
  soundBtn.querySelector('.i3-sound-label').textContent = on ? 'SOUND ON' : 'SOUND OFF';
  soundBtn.title = on ? 'Turn sound off' : 'Turn sound on';
});
const bars = [...document.querySelectorAll('.i3-bar')];
const cues = { door: false, pull: false, chapter: 0, paperT: 0, seqOn: false, seqT: 0, k1: false, k2: false, autoDone: false };

async function main() {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  } catch (e) {
    root.classList.add('no-webgl');
    return;
  }
  const data = await fetch('/assets/judgment_map.json').then((r) => r.json());
  const N = data.points.length;
  document.querySelectorAll('[data-count]').forEach((el) => { el.textContent = data.counts[el.dataset.count].toLocaleString('en-IN'); });
  try { await document.fonts.ready; } catch (e) { /* fonts are optional */ }

  renderer.setPixelRatio(Math.min(Math.max(window.devicePixelRatio, 1.25), 2));
  renderer.setClearColor(0x05060a, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x07080d, 0.018);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.35;
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 300);

  // ---------- materials ----------
  const M = {
    marble: new THREE.MeshStandardMaterial({ map: marbleTex('#d8d0c2', '#6f6658', [1, 1]), roughness: 0.38 }),
    marbleCol: new THREE.MeshStandardMaterial({ map: marbleTex('#e2dbcf', '#7b7264', [1, 2]), roughness: 0.32 }),
    floor: new THREE.MeshStandardMaterial({ map: checkerTex('#d9d1c3', '#2a2622', [3, 22]), roughness: 0.2, metalness: 0.05 }),
    stone: new THREE.MeshStandardMaterial({ map: marbleTex('#a59b8b', '#4a4338', [4, 1]), roughness: 0.7 }),
    wall: new THREE.MeshStandardMaterial({ color: 0x3a3029, roughness: 0.85 }),
    plaster: new THREE.MeshStandardMaterial({ color: 0x5b4c3f, roughness: 0.9 }),
    wood: new THREE.MeshStandardMaterial({ map: woodTex('#4a2c18', [1, 1]), roughness: 0.55 }),
    woodDark: new THREE.MeshStandardMaterial({ map: woodTex('#2d190d', [1, 1]), roughness: 0.5 }),
    gold: new THREE.MeshStandardMaterial({ color: 0xd8a94f, metalness: 1, roughness: 0.22, emissive: 0x2a1a04 }),
    goldGlow: new THREE.MeshStandardMaterial({ color: 0xf0c879, metalness: 0.6, roughness: 0.3, emissive: 0xd4952f, emissiveIntensity: 0.9 }),
    leatherG: new THREE.MeshStandardMaterial({ color: 0x1f6b4e, roughness: 0.55 }),
    leatherR: new THREE.MeshStandardMaterial({ color: 0x8a2234, roughness: 0.55 }),
    lamp: new THREE.MeshBasicMaterial({ color: 0xffd9a0 }),
    paper: new THREE.MeshStandardMaterial({ color: 0xf1e7d2, roughness: 0.8, side: THREE.DoubleSide }),
  };

  // ---------- small builders ----------
  const box = (w, h, d, mat, x, y, z, parent = scene) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat); m.position.set(x, y, z); parent.add(m); return m; };
  const cyl = (rt, rb, h, mat, x, y, z, seg = 32, parent = scene) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(rt, rb, h, seg), mat); m.position.set(x, y, z); parent.add(m); return m; };
  const fluteMat = new THREE.MeshStandardMaterial({ color: 0xc4baa9, roughness: 0.5 });
  function column(x, z, h, r, parent = scene) {
    const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
    box(r * 2.6, 0.28, r * 2.6, M.marble, 0, 0.14, 0, g);
    const tor = new THREE.Mesh(new THREE.TorusGeometry(r * 1.05, r * 0.16, 10, 32), M.marble); tor.rotation.x = Math.PI / 2; tor.position.y = 0.38; g.add(tor);
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.9, r, h - 1.0, 40, 1), M.marbleCol); shaft.position.y = 0.45 + (h - 1.0) / 2; g.add(shaft);
    for (let k = 0; k < 16; k++) { // flutes
      const a = (k / 16) * Math.PI * 2;
      const fl = new THREE.Mesh(new THREE.BoxGeometry(0.05, h - 1.2, 0.04), fluteMat);
      fl.position.set(Math.cos(a) * r * 0.95, 0.45 + (h - 1.0) / 2, Math.sin(a) * r * 0.95); fl.rotation.y = -a; g.add(fl);
    }
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.3, r * 0.92, 0.32, 32), M.marble); cap.position.y = h - 0.45; g.add(cap);
    box(r * 2.9, 0.26, r * 2.9, M.marble, 0, h - 0.16, 0, g);
    return g;
  }

  // ======================================================================
  // 1. EXTERIOR: the court building at night
  // ======================================================================
  const ext = new THREE.Group(); scene.add(ext);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(220, 220), new THREE.MeshStandardMaterial({ map: marbleTex('#3b372f', '#18150f', [30, 30]), roughness: 0.9 }));
  ground.rotation.x = -Math.PI / 2; ground.position.set(0, -2.4, 40); ext.add(ground);
  for (let k = 0; k < 12; k++) box(30 - k * 0.25, 0.2, 0.55, M.stone, 0, -2.3 + k * 0.2, 9.5 - k * 0.55, ext);
  box(30, 2.4, 3.4, M.stone, 0, -1.2, 1.3, ext); // portico podium
  [-12, -8.6, -5.2, -1.9, 1.9, 5.2, 8.6, 12].forEach((x) => column(x, 1.8, 10, 0.62, ext));
  box(27.5, 0.7, 2.6, M.marble, 0, 10.35, 1.8, ext);
  box(26.2, 1.2, 2.5, M.marble, 0, 11.3, 1.85, ext);
  const frieze = new THREE.Mesh(new THREE.PlaneGeometry(26, 1.2), new THREE.MeshStandardMaterial({ map: textTex('PRECEDENT  ·  REASON  ·  JUSTICE', { w: 4096, h: 190, color: '#2e2418', bg: '#d6cdbd', font: '700 140px "Cormorant Garamond", Georgia, serif', spacing: 34 }), roughness: 0.6 }));
  frieze.position.set(0, 11.3, 3.11); ext.add(frieze);
  box(28.2, 0.4, 2.9, M.marble, 0, 12.1, 1.8, ext);
  const ped = new THREE.Shape(); ped.moveTo(-14.1, 0); ped.lineTo(14.1, 0); ped.lineTo(0, 4.2); ped.closePath();
  const pedMesh = new THREE.Mesh(new THREE.ExtrudeGeometry(ped, { depth: 2.6, bevelEnabled: false }), M.marble);
  pedMesh.position.set(0, 12.3, 0.5); ext.add(pedMesh);
  const pedIn = new THREE.Shape(); pedIn.moveTo(-12, 0); pedIn.lineTo(12, 0); pedIn.lineTo(0, 3.4); pedIn.closePath();
  const pedInMesh = new THREE.Mesh(new THREE.ShapeGeometry(pedIn), M.stone); pedInMesh.position.set(0, 12.55, 3.12); ext.add(pedInMesh);
  // gold scales emblem in the pediment
  const emblem = new THREE.Group(); emblem.position.set(0, 13.75, 3.2); ext.add(emblem);
  emblem.add(new THREE.Mesh(new THREE.TorusGeometry(1.0, 0.06, 12, 64), M.goldGlow));
  box(1.3, 0.06, 0.06, M.goldGlow, 0, 0.35, 0, emblem); box(0.06, 1.2, 0.06, M.goldGlow, 0, -0.1, 0, emblem);
  for (const sx of [-1, 1]) {
    const p = new THREE.Mesh(new THREE.SphereGeometry(0.22, 16, 8, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2), M.goldGlow); p.position.set(sx * 0.6, -0.05, 0); emblem.add(p);
    const l1 = box(0.02, 0.42, 0.02, M.goldGlow, sx * 0.6, 0.15, 0, emblem); l1.rotation.z = 0;
  }
  // façade wall with the doorway
  box(11.4, 12, 0.6, M.stone, -6.9, 6, -0.3, ext); box(11.4, 12, 0.6, M.stone, 6.9, 6, -0.3, ext);
  box(2.4, 5.5, 0.6, M.stone, 0, 9.25, -0.3, ext);
  box(3.1, 0.35, 0.8, M.gold, 0, 6.7, -0.1, ext);
  for (const sx of [-1, 1]) box(0.25, 6.5, 0.8, M.gold, sx * 1.33, 3.25, -0.1, ext);
  const doorMat = new THREE.MeshStandardMaterial({ map: woodTex('#3a2112', [1, 1]), roughness: 0.45, metalness: 0.1 });
  const doors = [-1, 1].map((sx) => {
    const pivot = new THREE.Group(); pivot.position.set(sx * 1.2, 0, -0.3); ext.add(pivot);
    box(1.2, 6.5, 0.18, doorMat, -sx * 0.6, 3.25, 0, pivot);
    for (const py of [1.6, 4.6]) box(0.8, 2.2, 0.05, M.woodDark, -sx * 0.6, py, 0.12, pivot);
    box(0.06, 0.5, 0.08, M.gold, -sx * 1.08, 3.2, 0.16, pivot);
    return pivot;
  });
  const doorGlow = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 6.5), new THREE.MeshBasicMaterial({ color: 0xffc77a, transparent: true, opacity: 0 }));
  doorGlow.position.set(0, 3.25, -0.9); ext.add(doorGlow);
  // the dome
  cyl(5.2, 5.2, 2.6, M.marble, 0, 14.6, -14, 48, ext);
  for (let k = 0; k < 20; k++) { const a = (k / 20) * Math.PI * 2; const p = new THREE.Mesh(new THREE.BoxGeometry(0.35, 2.3, 0.3), M.stone); p.position.set(Math.sin(a) * 5.25, 14.6, -14 + Math.cos(a) * 5.25); p.rotation.y = a; ext.add(p); }
  const dome = new THREE.Mesh(new THREE.SphereGeometry(5.1, 64, 32, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x3e5a55, metalness: 0.7, roughness: 0.35 }));
  dome.position.set(0, 15.9, -14); ext.add(dome);
  for (let k = 0; k < 16; k++) { const rib = new THREE.Mesh(new THREE.TorusGeometry(5.13, 0.05, 6, 48, Math.PI / 2), M.gold); rib.position.set(0, 15.9, -14); rib.rotation.set(0, (k / 16) * Math.PI * 2, Math.PI / 2); ext.add(rib); }
  cyl(0.5, 0.7, 1.4, M.marble, 0, 21.6, -14, 24, ext);
  const finial = new THREE.Mesh(new THREE.SphereGeometry(0.35, 24, 16), M.goldGlow); finial.position.set(0, 22.6, -14); ext.add(finial);
  box(17, 1.2, 92, M.stone, 0, 12.6, -46, ext);
  box(0.6, 13, 92, M.wall, -8.3, 6, -46, ext); box(0.6, 13, 92, M.wall, 8.3, 6, -46, ext);
  for (const sx of [-1, 1]) for (const z of [13, 22]) {
    cyl(0.08, 0.12, 5, M.woodDark, sx * 16, 0, z, 12, ext);
    const globe = new THREE.Mesh(new THREE.SphereGeometry(0.32, 16, 12), M.lamp); globe.position.set(sx * 16, 2.7, z); ext.add(globe);
  }
  const starGeo = new THREE.BufferGeometry(); const sp = new Float32Array(1800 * 3);
  for (let i = 0; i < 1800; i++) { const th = rand() * Math.PI * 2, ph = rand() * 0.48 * Math.PI, R = 140; sp.set([Math.cos(th) * Math.sin(ph) * R, Math.cos(ph) * R * 0.6 + 5, Math.sin(th) * Math.sin(ph) * R], i * 3); }
  starGeo.setAttribute('position', new THREE.BufferAttribute(sp, 3));
  const stars = new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xcfc6b5, size: 0.35, fog: false, transparent: true, opacity: 0.8 }));
  scene.add(stars);
  const moon = new THREE.DirectionalLight(0x8fa3c8, 0.6); moon.position.set(-20, 30, 25); scene.add(moon);
  scene.add(new THREE.HemisphereLight(0x5a6a8a, 0x1a120a, 0.35));
  const spot = (color, I, dist, ang, pos, tgt) => { const L = new THREE.SpotLight(color, I, dist, ang, 0.6, 1.5); L.position.copy(pos); L.target.position.copy(tgt); scene.add(L, L.target); return L; };
  spot(0xffb866, 230, 45, 0.7, V(-9, -1.5, 14), V(-5, 8, 1));
  spot(0xffb866, 230, 45, 0.7, V(9, -1.5, 14), V(5, 8, 1));
  spot(0xffd29a, 140, 50, 0.5, V(0, 2, 26), V(0, 16, -12));

  // ======================================================================
  // 2. HALL OF RECORDS: one case file per judgment
  // ======================================================================
  const HALL_Z0 = -5, HALL_LEN = 30, ROWS = 6, PER_ROW = 100;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(16, 92), M.floor); floor.rotation.x = -Math.PI / 2; floor.position.set(0, 0, -46); scene.add(floor);
  const carpet = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 88), new THREE.MeshStandardMaterial({ color: 0x5b1420, roughness: 0.95 })); carpet.rotation.x = -Math.PI / 2; carpet.position.set(0, 0.01, -47); scene.add(carpet);
  for (const sx of [-1, 1]) { const b = new THREE.Mesh(new THREE.PlaneGeometry(0.12, 88), M.gold); b.rotation.x = -Math.PI / 2; b.position.set(sx * 1.36, 0.012, -47); scene.add(b); }
  const ceil = new THREE.Mesh(new THREE.PlaneGeometry(16, 92), M.plaster); ceil.rotation.x = Math.PI / 2; ceil.position.set(0, 11.9, -46); scene.add(ceil);
  const coffer = new THREE.InstancedMesh(new THREE.BoxGeometry(3.6, 0.35, 3.6), M.wall, 4 * 22);
  { let c = 0; const m4 = new THREE.Matrix4(); for (let i = 0; i < 4; i++) for (let j = 0; j < 22; j++) { m4.makeTranslation(-6 + i * 4, 11.75, -3 - j * 4); coffer.setMatrixAt(c++, m4); } }
  scene.add(coffer);
  const shelfBoards = new THREE.InstancedMesh(new THREE.BoxGeometry(1.1, 0.08, HALL_LEN + 0.4), M.wood, (ROWS + 1) * 2);
  const uprights = new THREE.InstancedMesh(new THREE.BoxGeometry(1.15, ROWS * 1.15 + 0.6, 0.16), M.woodDark, 2 * 7);
  { const m4 = new THREE.Matrix4(); let c = 0, u = 0;
    for (const sx of [-1, 1]) {
      for (let r = 0; r <= ROWS; r++) { m4.makeTranslation(sx * 6.4, 0.55 + r * 1.15, HALL_Z0 - HALL_LEN / 2); shelfBoards.setMatrixAt(c++, m4); }
      for (let k = 0; k < 7; k++) { m4.makeTranslation(sx * 6.4, (ROWS * 1.15 + 0.6) / 2 + 0.1, HALL_Z0 - k * (HALL_LEN / 6)); uprights.setMatrixAt(u++, m4); }
    } }
  scene.add(shelfBoards, uprights);
  for (const sx of [-1, 1]) { const rail = cyl(0.04, 0.04, HALL_LEN, M.gold, sx * 5.7, 7.6, HALL_Z0 - HALL_LEN / 2, 8); rail.rotation.x = Math.PI / 2; }
  // a cornice of gold text above each wall of shelves
  for (const sx of [-1, 1]) {
    const t = new THREE.Mesh(new THREE.PlaneGeometry(HALL_LEN, 1.0), new THREE.MeshBasicMaterial({ map: textTex(sx < 0 ? 'BAIL  GRANTED  ·  BAIL  GRANTED  ·  BAIL  REJECTED' : 'BAIL  REJECTED  ·  BAIL  GRANTED  ·  BAIL  REJECTED', { color: '#d9b26a', font: '600 110px "Cormorant Garamond", Georgia, serif', spacing: 30, w: 4096 }), transparent: true }));
    t.position.set(sx * 7.9, 8.9, HALL_Z0 - HALL_LEN / 2); t.rotation.y = -sx * Math.PI / 2; scene.add(t);
  }

  // order judgments by category, then by their first PCA axis, so related cases stand together
  const order = [...Array(N).keys()].sort((a, b) => (data.points[a][4] - data.points[b][4]) || (data.points[a][0] - data.points[b][0]));
  const slot = new Array(N);
  order.forEach((idx, k) => {
    const side = k < N / 2 ? -1 : 1, kk = k % (N / 2);
    const row = Math.floor(kk / PER_ROW), col = kk % PER_ROW;
    slot[idx] = { side, x: side * 6.0, y: 0.59 + row * 1.15 + 0.45, z: HALL_Z0 - 0.15 - col * (HALL_LEN / PER_ROW) };
  });
  const isTop = new Set(data.query.top);
  const fileGeo = new THREE.BoxGeometry(0.75, 0.9, 0.24);
  const files = new THREE.InstancedMesh(fileGeo, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.05 }), N);
  const bands = new THREE.InstancedMesh(new THREE.BoxGeometry(0.02, 0.09, 0.2), M.gold, N);
  {
    const m4 = new THREE.Matrix4(), c = new THREE.Color(), q = new THREE.Quaternion(), zero = V(0, 0, 0);
    for (let i = 0; i < N; i++) {
      const p = slot[i], g = data.points[i][3] === 1, hide = isTop.has(i);
      const h = 0.82 + rand() * 0.18;
      q.setFromEuler(new THREE.Euler((rand() - 0.5) * 0.04, 0, 0));
      m4.compose(V(p.x, p.y - (1 - h) * 0.45, p.z), q, hide ? zero : V(1, h, 1)); files.setMatrixAt(i, m4);
      c.set(g ? 0x1e6a4c : 0x8c2336).offsetHSL((rand() - 0.5) * 0.02, (rand() - 0.5) * 0.1, (rand() - 0.5) * 0.08); files.setColorAt(i, c);
      m4.compose(V(p.x - p.side * 0.38, p.y + 0.16, p.z), q, hide ? zero : V(1, 1, 1)); bands.setMatrixAt(i, m4);
    }
  }
  scene.add(files, bands);
  for (let k = 0; k < 5; k++) {
    const z = HALL_Z0 - 3 - k * 7;
    cyl(0.015, 0.015, 3, M.woodDark, 0, 10.4, z, 6);
    const shade = new THREE.Mesh(new THREE.ConeGeometry(0.6, 0.45, 24, 1, true), M.gold); shade.position.set(0, 8.85, z); scene.add(shade);
    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.2, 16, 12), M.lamp); bulb.position.set(0, 8.6, z); scene.add(bulb);
  }
  for (const [z, I] of [[HALL_Z0 - 6, 60], [HALL_Z0 - 20, 60], [HALL_Z0 - 32, 45]]) { const L = new THREE.PointLight(0xffc888, I, 22, 1.6); L.position.set(0, 8, z); scene.add(L); }

  // the files the search pulls off the shelves (the real top matches)
  const pulled = data.query.top.map((idx, k) => {
    const g = new THREE.Group();
    const body = new THREE.Mesh(fileGeo, new THREE.MeshStandardMaterial({ color: data.points[idx][3] ? 0x1e6a4c : 0x8c2336, roughness: 0.5, emissive: 0x6a4410, emissiveIntensity: 0 }));
    g.add(body);
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.77, 0.09, 0.25), M.goldGlow); band.position.y = 0.16; g.add(band);
    const page = new THREE.Mesh(new THREE.PlaneGeometry(0.6, 0.8), M.paper); page.position.set(0, 0, 0.125); g.add(page);
    for (let l = 0; l < 6; l++) { const ln = new THREE.Mesh(new THREE.PlaneGeometry(0.44 - (l === 5 ? 0.18 : 0), 0.025), new THREE.MeshBasicMaterial({ color: 0x8b7d68 })); ln.position.set(-(l === 5 ? 0.09 : 0), 0.22 - l * 0.08, 0.127); g.add(ln); }
    scene.add(g);
    return { g, body, page, idx, from: slot[idx] };
  });
  const scanMat = new THREE.MeshBasicMaterial({ color: 0xf0c879, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  const scan = new THREE.Mesh(new THREE.PlaneGeometry(12.4, 7.6), scanMat); scan.position.set(0, 4.1, HALL_Z0); scene.add(scan);
  const queryCard = new THREE.Mesh(new THREE.PlaneGeometry(1.7, 0.85), new THREE.MeshBasicMaterial({ map: canvasTex(880, 440, (g, w, h) => {
    g.fillStyle = '#f6edd9'; g.fillRect(0, 0, w, h); g.strokeStyle = '#b88a3a'; g.lineWidth = 10; g.strokeRect(14, 14, w - 28, h - 28);
    g.fillStyle = '#7a1f2b'; g.font = '700 30px "Roboto Condensed", sans-serif'; if ('letterSpacing' in g) g.letterSpacing = '6px'; g.fillText('YOUR QUERY', 52, 84);
    if ('letterSpacing' in g) g.letterSpacing = '0px';
    g.fillStyle = '#2a2018'; g.font = '600 44px "Cormorant Garamond", Georgia, serif';
    let line = '', y = 160;
    for (const wd of data.query.text.split(' ')) { if (g.measureText(line + wd).width > w - 110) { g.fillText(line, 52, y); line = ''; y += 54; } line += wd + ' '; }
    g.fillText(line, 52, y);
  }), transparent: true, opacity: 0, side: THREE.DoubleSide, color: 0xa69d8e }));
  scene.add(queryCard);

  // ======================================================================
  // 3. ROTUNDA: the Book of Precedent
  // ======================================================================
  const RZ = -50;
  const inlay = new THREE.Mesh(new THREE.RingGeometry(3.2, 3.5, 96), M.gold); inlay.rotation.x = -Math.PI / 2; inlay.position.set(0, 0.02, RZ); scene.add(inlay);
  const inlay2 = new THREE.Mesh(new THREE.CircleGeometry(3.2, 96), new THREE.MeshStandardMaterial({ map: marbleTex('#1d1b19', '#6a5f4f', [2, 2]), roughness: 0.2 })); inlay2.rotation.x = -Math.PI / 2; inlay2.position.set(0, 0.015, RZ); scene.add(inlay2);
  for (let k = 0; k < 10; k++) { const a = (k / 10) * Math.PI * 2 + Math.PI / 10; if (Math.abs(Math.sin(a)) < 0.45) continue; column(Math.sin(a) * 6.6, RZ + Math.cos(a) * 6.6, 11.8, 0.45); }
  // ---------- the Book of Precedent: a granted and a rejected judgment, read side by side ----------
  // lectern
  cyl(0.75, 0.9, 0.25, M.woodDark, 0, 0.13, RZ, 48);
  cyl(0.22, 0.3, 2.3, M.wood, 0, 1.4, RZ, 32);
  for (let k = 0; k < 4; k++) { const a = k * Math.PI / 2 + Math.PI / 4; const leg = box(0.12, 0.5, 0.9, M.woodDark, Math.sin(a) * 0.45, 0.35, RZ + Math.cos(a) * 0.45); leg.rotation.y = a; }
  cyl(0.32, 0.22, 0.3, M.gold, 0, 2.6, RZ, 32);
  const BOOK_TILT = 1.02;
  const book = new THREE.Group(); book.position.set(0, 3.05, RZ + 0.05); book.rotation.x = -BOOK_TILT; scene.add(book);
  const desk = new THREE.Mesh(new THREE.BoxGeometry(3.9, 2.55, 0.12), M.woodDark); desk.position.z = -0.12; book.add(desk);
  const lip = new THREE.Mesh(new THREE.BoxGeometry(3.9, 0.1, 0.16), M.woodDark); lip.position.set(0, -1.27, 0); book.add(lip);
  // leather cover with gilt edges
  const cover = new THREE.Mesh(new THREE.BoxGeometry(3.55, 2.3, 0.07), new THREE.MeshStandardMaterial({ color: 0x5a1220, roughness: 0.45 })); cover.position.z = -0.02; book.add(cover);
  for (const sy of [-1, 1]) { const e = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.05, 0.1), M.gold); e.position.set(0, sy * 1.06, 0.03); book.add(e); }
  const PW = 1.62, PH = 2.12;
  const leftRows = [['OFFENCE', 'Dowry harassment, s. 498A IPC'], ['RECORD', 'No previous criminal record'], ['INVESTIGATION', 'Chargesheet already filed'], ['CONDUCT', 'Cooperated with the police'], ['CUSTODY', 'Not needed for interrogation']];
  const rightRows = [['OFFENCE', 'Dowry harassment, s. 498A IPC'], ['RECORD', 'Two earlier cases pending'], ['INVESTIGATION', 'Still in progress'], ['CONDUCT', 'Threats to witnesses alleged'], ['CUSTODY', 'Interrogation sought']];
  const SAME = [0]; // rows that match across the two judgments
  const ROW_Y0 = 0.33, ROW_DY = 0.104; // row positions as fractions of the page height
  function pageTex(title, accent, rows, verdict) {
    return canvasTex(1024, 1340, (g, w, h) => {
      const grd = g.createLinearGradient(0, 0, w, 0); grd.addColorStop(0, '#efe3c8'); grd.addColorStop(0.5, '#f7eedb'); grd.addColorStop(1, '#eadcbe');
      g.fillStyle = grd; g.fillRect(0, 0, w, h);
      g.strokeStyle = 'rgba(120,90,40,.35)'; g.lineWidth = 3; g.strokeRect(50, 50, w - 100, h - 100);
      g.fillStyle = '#6e5a3c'; g.font = '600 30px "Roboto Condensed", sans-serif'; if ('letterSpacing' in g) g.letterSpacing = '8px'; g.fillText('JUDGMENT', 110, 140);
      if ('letterSpacing' in g) g.letterSpacing = '0px';
      g.fillStyle = accent; g.font = '700 82px "Cormorant Garamond", Georgia, serif'; g.fillText(title, 110, 240);
      g.fillStyle = accent; g.fillRect(110, 270, 120, 6);
      rows.forEach(([k, v], r) => {
        const y = h * (ROW_Y0 + r * ROW_DY);
        if (SAME.includes(r)) { g.fillStyle = 'rgba(232,180,80,.35)'; g.fillRect(70, y - 62, w - 140, 104); }
        g.fillStyle = '#8a7350'; g.font = '700 26px "Roboto Condensed", sans-serif'; if ('letterSpacing' in g) g.letterSpacing = '5px'; g.fillText(k, 110, y - 22);
        if ('letterSpacing' in g) g.letterSpacing = '0px';
        g.fillStyle = '#2a2018'; g.font = '600 46px "Cormorant Garamond", Georgia, serif'; g.fillText(v, 110, y + 26);
      });
      g.fillStyle = 'rgba(60,45,30,.25)'; for (let l = 0; l < 3; l++) g.fillRect(110, h * 0.82 + l * 34, w - 560 - (l === 2 ? 120 : 0), 10);
      g.save(); g.translate(w - 240, h - 115); g.rotate(-0.22); g.strokeStyle = accent; g.lineWidth = 7; g.strokeRect(-150, -50, 300, 100);
      g.fillStyle = accent; g.font = '800 44px "Roboto Condensed", sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; if ('letterSpacing' in g) g.letterSpacing = '6px'; g.fillText(verdict, 0, 4); g.restore();
    });
  }
  const pageL = new THREE.Mesh(new THREE.PlaneGeometry(PW, PH), new THREE.MeshStandardMaterial({ map: pageTex('Bail granted', '#1d6a4b', leftRows, 'GRANTED'), roughness: 1, color: 0xb9ae98 }));
  pageL.position.set(-PW / 2 - 0.03, 0, 0.065); book.add(pageL);
  const pageR = new THREE.Mesh(new THREE.PlaneGeometry(PW, PH), new THREE.MeshStandardMaterial({ map: pageTex('Bail rejected', '#8c2336', rightRows, 'REJECTED'), roughness: 1, color: 0xb9ae98 }));
  pageR.position.set(PW / 2 + 0.03, 0, 0.065); book.add(pageR);
  // page edges (the thickness of the book)
  for (const sx of [-1, 1]) { const st = new THREE.Mesh(new THREE.BoxGeometry(PW, PH, 0.07), new THREE.MeshStandardMaterial({ color: 0xe9dcc0, roughness: 0.9 })); st.position.set(sx * (PW / 2 + 0.03), 0, 0.015); book.add(st); }
  const spine = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, PH, 12), M.gold); spine.position.z = 0.03; book.add(spine);
  // turning pages
  const leafTex = canvasTex(256, 336, (g, w, h) => { g.fillStyle = '#f3e8d0'; g.fillRect(0, 0, w, h); g.fillStyle = 'rgba(60,45,30,.22)'; for (let l = 0; l < 14; l++) g.fillRect(24, 40 + l * 20, w - 48 - (l % 4 === 3 ? 60 : 0), 5); });
  const leaves = [].map((k) => {
    const pivot = new THREE.Group(); pivot.position.z = 0.075; book.add(pivot);
    const leaf = new THREE.Mesh(new THREE.PlaneGeometry(PW * 0.98, PH * 0.98, 12, 1), new THREE.MeshStandardMaterial({ map: leafTex, roughness: 1, color: 0xb9ae98, side: THREE.DoubleSide, transparent: true }));
    leaf.position.x = PW / 2; pivot.add(leaf);
    return { pivot, leaf, phase: k / 3 };
  });
  // gold threads linking the matching facts, and red/green threads for the facts that differ
  const rowPoint = (side, r) => V(side * (PW / 2 + 0.02) - side * 0.15, (0.5 - (ROW_Y0 + r * ROW_DY) + 0.012) * PH, 0.1);
  const threads = leftRows.map((_, r) => {
    const a = rowPoint(-1, r), b = rowPoint(1, r), same = SAME.includes(r);
    const mid = a.clone().add(b).multiplyScalar(0.5).add(V(0, 0, same ? 0.75 : 0.4));
    const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
    const geo = new THREE.TubeGeometry(curve, 48, same ? 0.016 : 0.008, 6, false);
    const mat = new THREE.MeshBasicMaterial({ color: same ? 0xffd27a : (r % 2 ? 0xff6f8a : 0x5fe0b0), transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
    const m = new THREE.Mesh(geo, mat); book.add(m);
    return { m, count: geo.index.count, same, r };
  });
  // two towers of case files, in proportion to the real counts (one file per 20 judgments)
  const dropN = [Math.round(data.counts.granted / 20), Math.round(data.counts.rejected / 20)];
  const TOWER_X = [-2.5, 2.5];
  for (const tx of TOWER_X) { cyl(0.62, 0.7, 0.3, M.marble, tx, 0.15, RZ + 0.3, 40); const ring = new THREE.Mesh(new THREE.TorusGeometry(0.64, 0.025, 8, 48), M.gold); ring.rotation.x = Math.PI / 2; ring.position.set(tx, 0.3, RZ + 0.3); scene.add(ring); }
  const drops = [];
  [0, 1].forEach((side) => { for (let k = 0; k < dropN[side]; k++) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.78, 0.07, 0.58), side === 0 ? M.leatherG : M.leatherR);
    const band = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.02, 0.1), M.gold); band.position.set(0, 0, 0.2); m.add(band);
    const to = V(TOWER_X[side] + (rand() - 0.5) * 0.05, 0.34 + k * 0.074, RZ + 0.3 + (rand() - 0.5) * 0.05);
    drops.push({ m, side, k, to, rot: (rand() - 0.5) * 0.35, spin: rand() * Math.PI * 2, delay: (k / dropN[side]) * 0.62, from: V(TOWER_X[side] + (rand() - 0.5) * 2, 11 + rand() * 2, RZ + (rand() - 0.5) * 2) });
    m.visible = false; scene.add(m);
  } });
  const towerTop = [0, 1].map((side) => V(TOWER_X[side], 0.34 + dropN[side] * 0.074 + 0.25, RZ + 0.3));
  spot(0xffe0ad, 90, 30, 0.55, V(0.5, 11.5, RZ + 3), V(0, 2.6, RZ));
  { const L = new THREE.PointLight(0x9fb4ff, 25, 16, 1.6); L.position.set(0, 6, RZ - 5); scene.add(L); }
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(1.4, 3.4, 11, 48, 1, true), new THREE.MeshBasicMaterial({ color: 0xffe2b0, transparent: true, opacity: 0.06, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  shaft.position.set(0, 6.4, RZ); scene.add(shaft);

  // ======================================================================
  // 4. THE COURTROOM
  // ======================================================================
  const CZ = -86; // the judge's bench
  for (const sx of [-1, 1]) { box(0.3, 7, 30, M.wood, sx * 7.85, 3.5, -77); for (let k = 0; k < 9; k++) box(0.1, 5.4, 2.2, M.woodDark, sx * 7.66, 3.3, -64.5 - k * 3); }
  box(16, 12, 0.4, M.wood, 0, 6, CZ - 4);
  for (let k = 0; k < 7; k++) box(1.6, 3.6, 0.08, M.woodDark, -6 + k * 2, 2.3, CZ - 3.75);
  // the wheel of justice on the back wall
  const wheel = new THREE.Group(); wheel.position.set(0, 7.7, CZ - 3.7); scene.add(wheel);
  wheel.add(new THREE.Mesh(new THREE.TorusGeometry(1.6, 0.09, 16, 96), M.goldGlow));
  wheel.add(new THREE.Mesh(new THREE.TorusGeometry(1.25, 0.03, 8, 96), M.gold));
  for (let k = 0; k < 24; k++) { const a = (k / 24) * Math.PI * 2; const s2 = box(0.025, 1.25, 0.03, M.gold, Math.sin(a) * 0.62, Math.cos(a) * 0.62, 0, wheel); s2.rotation.z = -a; }
  wheel.add(new THREE.Mesh(new THREE.CircleGeometry(0.22, 32), M.goldGlow));
  const motto = new THREE.Mesh(new THREE.PlaneGeometry(7, 0.55), new THREE.MeshBasicMaterial({ map: textTex('JUSTICE  ACCORDING  TO  LAW', { color: '#e9c98a', font: '600 110px "Cormorant Garamond", Georgia, serif', spacing: 26 }), transparent: true }));
  motto.position.set(0, 5.5, CZ - 3.75); scene.add(motto);
  box(9.5, 1.1, 3.2, M.woodDark, 0, 0.55, CZ - 0.6);
  box(9.2, 1.9, 0.5, M.wood, 0, 2.05, CZ + 0.8);
  box(9.6, 0.14, 1.3, M.woodDark, 0, 3.05, CZ + 0.5);
  for (let k = 0; k < 6; k++) box(1.2, 1.3, 0.06, M.woodDark, -3.75 + k * 1.5, 2.0, CZ + 1.07);
  box(1.5, 0.25, 1.3, M.leatherR, 0, 1.75, CZ - 1.2); box(1.5, 3.6, 0.3, M.leatherR, 0, 3.4, CZ - 1.85); box(1.7, 0.25, 0.45, M.gold, 0, 5.25, CZ - 1.85);
  const plaque = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 0.4), new THREE.MeshBasicMaterial({ map: textTex('NEUTRAL  REVIEW', { color: '#f0c879', bg: '#1d120a', font: '700 120px "Roboto Condensed", sans-serif', spacing: 24 }) }));
  plaque.position.set(0, 2.55, CZ + 1.11); scene.add(plaque);
  // ---------- the judge, seated at the bench ----------
  const robe = new THREE.MeshStandardMaterial({ color: 0x121216, roughness: 0.62, metalness: 0.05, sheen: 1 });
  const skin = new THREE.MeshStandardMaterial({ color: 0x8a5a3c, roughness: 0.55 });
  const white = new THREE.MeshStandardMaterial({ color: 0xf4f1ea, roughness: 0.6 });
  const judge = new THREE.Group(); judge.position.set(0, 0, CZ - 1.0); scene.add(judge);
  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.52, 1.45, 32), robe); torso.position.y = 2.55; judge.add(torso);
  const shoulders = new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 16), robe); shoulders.scale.set(1.05, 0.42, 0.62); shoulders.position.y = 3.18; judge.add(shoulders);
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.1, 0.18, 16), skin); neck.position.y = 3.42; judge.add(neck);
  const collar = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.035, 8, 24), white); collar.rotation.x = Math.PI / 2; collar.position.y = 3.36; judge.add(collar);
  for (const bx of [-0.045, 0.045]) { const band = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.24, 0.015), white); band.position.set(bx, 3.2, 0.31); band.rotation.x = -0.25; judge.add(band); }
  const headG = new THREE.Group(); headG.position.y = 3.68; judge.add(headG);
  const headM = new THREE.Mesh(new THREE.SphereGeometry(0.22, 32, 24), skin); headM.scale.set(0.92, 1.08, 0.98); headG.add(headM);
  const hair = new THREE.Mesh(new THREE.SphereGeometry(0.228, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.42), new THREE.MeshStandardMaterial({ color: 0x9a958e, roughness: 0.9 })); hair.rotation.x = -0.35; hair.position.set(0, 0.02, -0.03); headG.add(hair);
  for (const ex of [-0.075, 0.075]) { const lens = new THREE.Mesh(new THREE.TorusGeometry(0.048, 0.008, 8, 24), M.gold); lens.position.set(ex, 0.03, 0.2); headG.add(lens); }
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.008, 0.008), M.gold); bridge.position.set(0, 0.04, 0.21); headG.add(bridge);
  for (const ex of [-1, 1]) { const ear = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 8), skin); ear.position.set(ex * 0.2, 0, 0); headG.add(ear); }
  // resting left arm on the desk
  const restArm = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.12, 1.05, 16), robe); restArm.position.set(-0.52, 3.05, 0.45); restArm.rotation.x = 1.25; judge.add(restArm);
  const restHand = new THREE.Mesh(new THREE.SphereGeometry(0.08, 16, 12), skin); restHand.scale.set(1, 0.6, 1.3); restHand.position.set(-0.52, 3.2, 0.98); judge.add(restHand);
  // the gavel arm: shoulder → elbow → hand → gavel, pointing along local +z
  const shoulder = new THREE.Group(); shoulder.position.set(0.5, 3.18, 0.05); shoulder.rotation.y = 0.18; judge.add(shoulder);
  const upper = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, 0.62, 16), robe); upper.rotation.x = Math.PI / 2; upper.position.z = 0.31; shoulder.add(upper);
  const elbow = new THREE.Group(); elbow.position.z = 0.6; shoulder.add(elbow);
  const fore = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.11, 0.55, 16), robe); fore.rotation.x = Math.PI / 2; fore.position.z = 0.27; elbow.add(fore);
  const cuff = new THREE.Mesh(new THREE.TorusGeometry(0.095, 0.022, 8, 20), white); cuff.position.z = 0.54; elbow.add(cuff);
  const hand = new THREE.Mesh(new THREE.SphereGeometry(0.085, 16, 12), skin); hand.scale.set(1, 0.85, 1.2); hand.position.z = 0.62; elbow.add(hand);
  const gavel = new THREE.Group(); gavel.position.z = 0.62; elbow.add(gavel);
  const gHandle = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.04, 0.62, 12), M.wood); gHandle.rotation.x = Math.PI / 2; gHandle.position.z = 0.22; gavel.add(gHandle);
  const gHead = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 0.42, 32), M.woodDark); gHead.rotation.z = Math.PI / 2; gHead.position.z = 0.52; gavel.add(gHead);
  for (const dx of [-0.14, 0.14]) { const gb = new THREE.Mesh(new THREE.TorusGeometry(0.12, 0.016, 8, 32), M.gold); gb.rotation.y = Math.PI / 2; gb.position.set(dx, 0, 0.52); gavel.add(gb); }
  // the gavel hangs from the hand at an angle so its head comes down flat
  gavel.rotation.x = 0.5;
  const ELBOW = 0.55;
  elbow.rotation.x = ELBOW;
  // find the shoulder angle where the gavel head just touches the sound block, then put the block there
  const DESK_TOP = 3.12, BLOCK_H = 0.14;
  const headWorld = V(0, 0, 0);
  let strikePitch = 0;
  for (let th = -0.6; th < 1.6; th += 0.002) {
    shoulder.rotation.x = th; judge.updateMatrixWorld(true);
    gHead.getWorldPosition(headWorld);
    if (headWorld.y - 0.12 <= DESK_TOP + BLOCK_H) { strikePitch = th; break; }
  }
  const blockPos = headWorld.clone(); blockPos.y = DESK_TOP + BLOCK_H / 2;
  cyl(0.3, 0.33, BLOCK_H, M.woodDark, blockPos.x, blockPos.y, blockPos.z, 40);
  const blockRing = new THREE.Mesh(new THREE.TorusGeometry(0.315, 0.018, 8, 48), M.gold); blockRing.rotation.x = Math.PI / 2; blockRing.position.set(blockPos.x, blockPos.y + 0.07, blockPos.z); scene.add(blockRing);
  const RAISE = strikePitch - 1.75, REST = strikePitch - 0.35;
  shoulder.rotation.x = REST;

  // counsel tables: defence (granted, green) and prosecution (rejected, red)
  const tables = [-1, 1].map((sx) => {
    const tx = sx * 3.6, tz = -76.5;
    box(3.6, 0.12, 1.6, M.woodDark, tx, 1.5, tz);
    for (const lx of [-1.6, 1.6]) for (const lz of [-0.65, 0.65]) box(0.1, 1.45, 0.1, M.woodDark, tx + lx, 0.72, tz + lz);
    box(3.4, 0.9, 0.06, M.wood, tx, 1.0, tz + 0.75);
    const lampCol = sx < 0 ? 0x1f8a5f : 0xa0283d;
    cyl(0.03, 0.03, 0.5, M.gold, tx - 1.1, 1.8, tz - 0.3, 8);
    const sh = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.28, 0.2, 24, 1, true), new THREE.MeshStandardMaterial({ color: lampCol, emissive: lampCol, emissiveIntensity: 1.4, side: THREE.DoubleSide })); sh.position.set(tx - 1.1, 2.1, tz - 0.3); scene.add(sh);
    const L = new THREE.PointLight(lampCol, 22, 7, 1.6); L.position.set(tx - 1.1, 2.0, tz - 0.3); scene.add(L);
    for (let k = 0; k < 5; k++) box(0.6, 0.06, 0.45, sx < 0 ? M.leatherG : M.leatherR, tx + 0.9, 1.59 + k * 0.065, tz - 0.25);
    const brief = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.5), M.paper); brief.rotation.x = -Math.PI / 2; brief.position.set(tx - 0.1, 1.57, tz + 0.1); scene.add(brief);
    const pl = new THREE.Mesh(new THREE.PlaneGeometry(1.8, 0.3), new THREE.MeshBasicMaterial({ map: textTex(sx < 0 ? 'DEFENCE' : 'PROSECUTION', { color: sx < 0 ? '#6fe0b4' : '#ff8aa0', bg: '#140d08', font: '700 130px "Roboto Condensed", sans-serif', spacing: 28 }) }));
    pl.position.set(tx, 1.15, tz + 0.79); scene.add(pl);
    // chairs
    for (const cx of [-0.8, 0.8]) { box(0.6, 0.1, 0.6, M.leatherR, tx + cx, 0.9, tz + 1.4); box(0.6, 0.9, 0.1, M.leatherR, tx + cx, 1.35, tz + 1.7); }
    return { x: tx, z: tz, L };
  });
  box(15, 0.14, 0.2, M.wood, 0, 1.2, -72.5);
  const balusters = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.05, 0.07, 1.1, 10), M.woodDark, 60);
  { const m4 = new THREE.Matrix4(); for (let k = 0; k < 60; k++) { const x = -7.3 + k * 0.25; m4.makeTranslation(Math.abs(x) < 1.0 ? 999 : x, 0.6, -72.5); balusters.setMatrixAt(k, m4); } }
  scene.add(balusters);
  for (let r = 0; r < 4; r++) for (const sx of [-1, 1]) { box(5.2, 0.12, 0.7, M.wood, sx * 4.2, 0.85, -66 - r * 1.5); box(5.2, 0.9, 0.1, M.wood, sx * 4.2, 1.3, -65.7 - r * 1.5); }
  box(1.6, 1.4, 1.6, M.wood, 5.9, 0.7, CZ + 2.6); box(1.7, 0.1, 1.7, M.woodDark, 5.9, 1.45, CZ + 2.6);
  spot(0xffd9a0, 420, 26, 0.55, V(0, 10.5, -74), V(0, 2.5, CZ));
  { const L = new THREE.PointLight(0xffc888, 40, 26, 1.6); L.position.set(0, 9, -70); scene.add(L); }
  const seals = [];
  for (let k = 0; k < 5; k++) { const s2 = new THREE.Mesh(new THREE.RingGeometry(0.1, 0.16, 32), new THREE.MeshBasicMaterial({ color: 0xf0c879, transparent: true, opacity: 0 })); s2.rotation.x = -Math.PI / 2; s2.position.set(-2.4 + k * 0.6, 3.13, CZ + 0.7); scene.add(s2); seals.push(s2); }
  const shock = new THREE.Mesh(new THREE.RingGeometry(0.4, 0.55, 96), new THREE.MeshBasicMaterial({ color: 0xffd58a, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
  shock.rotation.x = -Math.PI / 2; shock.position.set(blockPos.x, DESK_TOP + 0.16, blockPos.z); scene.add(shock);
  const flash = new THREE.PointLight(0xffd58a, 0, 14, 1.4); flash.position.set(blockPos.x, 4, blockPos.z + 0.6); scene.add(flash);

  // ---------- people: advocates in black coats and white bands ----------
  const coatMat = new THREE.MeshStandardMaterial({ color: 0x14141a, roughness: 0.6, sheen: 1, sheenColor: new THREE.Color(0x444455) });
  const trouserMat = new THREE.MeshStandardMaterial({ color: 0x2a2b30, roughness: 0.7 });
  const shoeMat = new THREE.MeshStandardMaterial({ color: 0x0b0b0c, roughness: 0.3, metalness: 0.2 });
  const shirtMat = new THREE.MeshStandardMaterial({ color: 0xf3f1ec, roughness: 0.6 });
  function makeAdvocate({ skin = 0x8d5b3d, hair = 0x1b1512, briefcase = false } = {}) {
    const skinM = new THREE.MeshStandardMaterial({ color: skin, roughness: 0.55 });
    const g = new THREE.Group();
    const body = new THREE.Group(); g.add(body);
    const add = (geo, mat, x, y, z, parent = body) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); parent.add(m); return m; };
    const legs = [-1, 1].map((sx) => {
      const hip = new THREE.Group(); hip.position.set(sx * 0.1, 0.94, 0); body.add(hip);
      add(new THREE.CylinderGeometry(0.075, 0.065, 0.88, 12), trouserMat, 0, -0.44, 0, hip);
      add(new THREE.BoxGeometry(0.11, 0.07, 0.26), shoeMat, 0, -0.9, 0.05, hip);
      return hip;
    });
    add(new THREE.CylinderGeometry(0.2, 0.25, 0.42, 20, 1, true), coatMat, 0, 0.86, 0).material.side = THREE.DoubleSide; // coat skirt
    add(new THREE.CylinderGeometry(0.22, 0.2, 0.62, 20), coatMat, 0, 1.33, 0);
    const shoulders = add(new THREE.SphereGeometry(0.25, 20, 12), coatMat, 0, 1.6, 0); shoulders.scale.set(1.05, 0.38, 0.62);
    const shirt = add(new THREE.PlaneGeometry(0.13, 0.32), shirtMat, 0, 1.47, 0.215); shirt.rotation.x = -0.05;
    for (const bx of [-0.022, 0.022]) add(new THREE.BoxGeometry(0.035, 0.12, 0.008), shirtMat, bx, 1.5, 0.226);
    for (const lx of [-1, 1]) { const lap = add(new THREE.BoxGeometry(0.07, 0.34, 0.01), coatMat, lx * 0.085, 1.45, 0.222); lap.rotation.z = lx * 0.25; }
    add(new THREE.CylinderGeometry(0.05, 0.055, 0.09, 12), skinM, 0, 1.7, 0);
    const head = new THREE.Group(); head.position.y = 1.83; body.add(head);
    const hm = add(new THREE.SphereGeometry(0.11, 24, 18), skinM, 0, 0, 0, head); hm.scale.set(0.92, 1.12, 0.98);
    const hr = add(new THREE.SphereGeometry(0.115, 24, 12, 0, Math.PI * 2, 0, Math.PI * 0.45), new THREE.MeshStandardMaterial({ color: hair, roughness: 0.8 }), 0, 0.025, -0.01, head); hr.rotation.x = -0.25;
    const arms = [-1, 1].map((sx) => {
      const sh = new THREE.Group(); sh.position.set(sx * 0.25, 1.58, 0); body.add(sh);
      add(new THREE.CylinderGeometry(0.06, 0.055, 0.32, 12), coatMat, 0, -0.16, 0, sh);
      const el = new THREE.Group(); el.position.y = -0.32; sh.add(el);
      add(new THREE.CylinderGeometry(0.052, 0.045, 0.3, 12), coatMat, 0, -0.15, 0, el);
      add(new THREE.SphereGeometry(0.045, 12, 10), skinM, 0, -0.33, 0, el);
      return { sh, el };
    });
    if (briefcase) {
      const bc = add(new THREE.BoxGeometry(0.1, 0.3, 0.4), new THREE.MeshStandardMaterial({ color: 0x3a2212, roughness: 0.45 }), 0, -0.5, 0, arms[0].el);
      add(new THREE.BoxGeometry(0.02, 0.05, 0.12), M.gold, 0, 0.17, 0, bc);
    }
    g.scale.setScalar(1.4); // larger than life, so the advocates read clearly on screen
    g.userData = { body, legs, arms, head, phase: 0 };
    return g;
  }
  function poseWalk(P, amt) {
    const u = P.userData, sw = Math.sin(u.phase);
    u.arms[1].sh.rotation.z = 0; u.head.rotation.set(0, 0, 0); u.body.rotation.x = 0;
    u.legs[0].rotation.x = sw * 0.55 * amt; u.legs[1].rotation.x = -sw * 0.55 * amt;
    u.arms[0].sh.rotation.x = -sw * 0.35 * amt; u.arms[1].sh.rotation.x = sw * 0.45 * amt;
    u.arms[0].el.rotation.x = -0.1 * amt; u.arms[1].el.rotation.x = -0.25 * amt;
    u.body.position.y = Math.abs(Math.cos(u.phase)) * 0.035 * amt;
  }
  function poseArgue(P, g, time, side) {
    const u = P.userData, wave = Math.sin(time * 3.1 + side) * 0.18;
    u.arms[1].sh.rotation.set(-1.15 * g + wave * g, 0, side * 0.15 * g);
    u.arms[1].el.rotation.x = -0.75 * g + wave * 0.6 * g;
    u.arms[0].sh.rotation.x = -0.25 * g; u.arms[0].el.rotation.x = -0.9 * g;
    u.head.rotation.y = side * 0.2 * g; u.head.rotation.x = -0.08 * g;
    u.body.rotation.x = -0.05 * g;
  }
  // the lawyer who walks through the story
  const walker = makeAdvocate({ briefcase: true }); scene.add(walker);
  const WALK = [ // [s, x, y, z]
    [0.0, 0, -2.4, 24], [0.45, 0, -2.4, 10.4], [0.78, 0, 0, 3.6], [1.0, 0.2, 0, -8.5], [1.4, -0.1, 0, -16.6], [1.55, -0.3, 0, -18.4],
    [2.3, -0.3, 0, -18.4], [2.55, 0.6, 0, -28], [2.95, 0.6, 0, -47.6], [3.35, 0.6, 0, -47.6], [3.6, 0.6, 0, -58], [3.85, 0.0, 0, -71.2],
    [3.92, -0.4, 0, -73.4], [4.05, -3.6, 0, -74.25], [9, -3.6, 0, -74.25],
  ];
  const FACE = { '-18.4': Math.PI, '-47.6': Math.PI - 0.2, '-74.25': Math.PI };
  function walkAt(sv, out) {
    let k = 0; while (k < WALK.length - 2 && WALK[k + 1][0] <= sv) k++;
    const a = WALK[k], b = WALK[k + 1], t = clamp((sv - a[0]) / (b[0] - a[0]));
    let y = lerp(a[2], b[2], t);
    out.set(lerp(a[1], b[1], t), y, lerp(a[3], b[3], t));
    // climb the steps: ground height follows the stair profile between z 9.5 and z 3.5
    if (out.z < 9.8 && out.z > 3.2) out.y = clamp(-2.4 + (9.8 - out.z) / 0.55 * 0.2, -2.4, 0);
    else if (out.z <= 3.2) out.y = 0;
    return a[3] === b[3] && a[1] === b[1] ? a : null;
  }
  const walkPos = V(0, 0, 0), walkPrev = V(0, 0, 0), walkAhead = V(0, 0, 0);
  // the opposing advocate at the prosecution table
  const opponent = makeAdvocate({ skin: 0x9a6a4a, hair: 0x2c2c2c }); opponent.position.set(3.6, 0, -74.25); opponent.rotation.y = Math.PI; scene.add(opponent);

  // dust motes in the light
  const motes = new THREE.BufferGeometry(); const mp = new Float32Array(1400 * 3);
  for (let i = 0; i < 1400; i++) mp.set([(rand() - 0.5) * 14, rand() * 11, 10 - rand() * 100], i * 3);
  motes.setAttribute('position', new THREE.BufferAttribute(mp, 3));
  const motePts = new THREE.Points(motes, new THREE.PointsMaterial({ color: 0xffdca0, size: 0.045, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }));
  scene.add(motePts);

  // ---------- post-processing ----------
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.5, 0.82);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // ---------- HTML labels projected from 3D ----------
  function makeLabel(cls, html) { const el = document.createElement('div'); el.className = `i3-label ${cls}`; el.innerHTML = html; labelLayer.appendChild(el); return el; }
  const simLabels = data.query.top.slice(0, 3).map((idx, j) => makeLabel('sim', `<b>${data.query.sims[j].toFixed(1)}% match</b>${data.categories[data.points[idx][4]]} · bail ${data.points[idx][3] ? 'granted' : 'rejected'}`));
  const balLabels = [makeLabel('bal granted', `<b>${data.counts.granted}</b>bail granted`), makeLabel('bal rejected', `<b>${data.counts.rejected}</b>bail rejected`)];
  const agLabels = [
    makeLabel('agent a0', '<b>Defence Agent</b>argues from granted judgments'),
    makeLabel('agent a1', '<b>Prosecution Agent</b>argues from rejected judgments'),
    makeLabel('agent a2', '<b>Neutral Review Agent</b>verifies every citation'),
  ];
  const tmpV = new THREE.Vector3();
  let W = 1, H = 1;
  function place(el, v, alpha) {
    tmpV.copy(v).project(camera);
    const visible = alpha > 0.02 && tmpV.z < 1 && Math.abs(tmpV.x) < 1.05 && Math.abs(tmpV.y) < 1.05;
    el.style.opacity = visible ? alpha : 0;
    if (visible) el.style.transform = `translate(${(tmpV.x * 0.5 + 0.5) * W}px, ${(-tmpV.y * 0.5 + 0.5) * H}px)`;
  }

  // ---------- camera: one pose per chapter (p/t at the start of a chapter, p2/t2 at its end) ----------
  const CAM = [
    { p: V(0, 1.4, 44), t: V(0, 9, 0), p2: V(0, 1.2, 33), t2: V(0, 8.6, 0), sx: -4.2 },
    { p: V(1.6, 3.6, -4), t: V(-2.5, 3.6, -16), p2: V(1.2, 3.6, -11), t2: V(-3.2, 3.4, -24), sx: -1.0 },
    { p: V(0, 3.9, -14.6), t: V(0, 3.7, -22), p2: V(0, 3.9, -15.4), t2: V(0, 3.7, -22), sx: -2.8 },
    { p: V(0, 5.9, -43.6), t: V(0, 2.2, RZ), p2: V(0, 6.0, -44.2), t2: V(0, 2.25, RZ), sx: -2.2 },
    { p: V(0, 6.0, -62), t: V(0, 2.6, CZ), p2: V(0, 5.6, -65.5), t2: V(0, 2.8, CZ), sx: -2.6 },
    { p: V(-1.6, 4.4, CZ + 5.4), t: V(0.3, 3.55, CZ - 0.4), p2: V(-1.6, 4.4, CZ + 5.4), t2: V(0.3, 3.55, CZ - 0.4), sx: 0 },
  ];
  const FAN_C = V(0, 3.7, -20.8);

  // ---------- state ----------
  let progress = 0, smoothP = 0;
  const mouse = new THREE.Vector2(), mouseS = new THREE.Vector2();
  function resize() {
    W = canvas.clientWidth; H = canvas.clientHeight;
    renderer.setSize(W, H, false); composer.setSize(W, H); bloom.setSize(W, H);
    camera.aspect = W / H;
    camera.fov = W <= 760 ? 72 : 50;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();
  window.addEventListener('pointermove', (e) => { mouse.set(e.clientX / window.innerWidth - 0.5, e.clientY / window.innerHeight - 0.5); }, { passive: true });
  function readScroll() {
    const rect = root.getBoundingClientRect();
    const total = Math.max(1, root.offsetHeight - window.innerHeight);
    progress = clamp(-rect.top / total);
  }
  window.addEventListener('scroll', readScroll, { passive: true });
  readScroll();
  smoothP = progress;
  dots.forEach((d, k) => d.addEventListener('click', () => {
    const total = root.offsetHeight - window.innerHeight;
    window.scrollTo({ top: root.offsetTop + total * (k / ((STAGES - 1) * SPEED)), behavior: 'smooth' });
  }));

  const camPos = V(0, 0, 0), camTgt = V(0, 0, 0), pa = V(0, 0, 0), ta = V(0, 0, 0), pb = V(0, 0, 0), tb = V(0, 0, 0), UP = V(0, 1, 0);
  const clock = new THREE.Clock();
  let running = true;
  new IntersectionObserver(([e]) => { running = e.isIntersecting; if (running) clock.getDelta(); }).observe(root);
  const e3 = new THREE.Euler();
  const pose = (k, hold, outP, outT) => { outP.lerpVectors(CAM[k].p, CAM[k].p2, hold); outT.lerpVectors(CAM[k].t, CAM[k].t2, hold); };
  const panWorld = V(0, 0, 0);

  function render(dt, time) {
    smoothP += (progress - smoothP) * (reduced ? 1 : 1 - Math.exp(-dt * 5));
    mouseS.lerp(mouse, 1 - Math.exp(-dt * 3));

    const s = Math.min(STAGES - 1, smoothP * (STAGES - 1) * SPEED);
    const si = Math.min(STAGES - 2, Math.floor(s));
    const f = clamp(s - si);
    const travel = easeInOut(smooth(0.42, 1.0, f));
    pose(si, smooth(0, 0.42, f), pa, ta);
    pose(si + 1, 0, pb, tb);
    camPos.lerpVectors(pa, pb, travel); camTgt.lerpVectors(ta, tb, travel);
    camPos.y += Math.sin(travel * Math.PI) * (si === 0 ? 1.4 : 0.8);
    // keep the scene clear of the chapter text on wide screens (text sits on the left)
    if (W > 760) {
      const shift = lerp(CAM[si].sx, CAM[si + 1].sx, travel);
      const right = UP.clone().cross(camPos.clone().sub(camTgt)).normalize();
      camPos.addScaledVector(right, shift * 0.9); camTgt.addScaledVector(right, shift * 0.9);
    } else { camPos.y += 0.6; camTgt.y -= 1.4; }

    // chapter 0 → 1: the doors swing open as we climb the steps
    const doorOpen = smooth(0.3, 0.8, s);
    doors[0].rotation.y = doorOpen * 1.75; doors[1].rotation.y = -doorOpen * 1.75;
    doorGlow.material.opacity = 0.9 * (1 - smooth(0.9, 1.05, s)) * (0.25 + 0.75 * doorOpen);
    finial.scale.setScalar(1 + Math.sin(time * 2) * 0.08);

    // chapter 2: the search sweeps the shelves and pulls its matches
    const wS = clamp(1 - Math.abs(s - 2) * 1.3);
    const scanT = smooth(1.3, 1.9, s);
    scan.position.z = lerp(HALL_Z0 + 1, HALL_Z0 - HALL_LEN - 1, scanT);
    scanMat.opacity = 0.18 * Math.sin(scanT * Math.PI);
    const pullT = smooth(1.55, 2.0, s), returnT = smooth(2.4, 2.8, s);
    const n = pulled.length;
    pulled.forEach((P, k) => {
      const from = P.from;
      P.body.material.emissiveIntensity = smooth(1.4, 1.7, s) * (1 - returnT) * (0.55 + 0.45 * Math.sin(time * 4 + k));
      const a = ((k % 2 ? 1 : -1) * Math.ceil(k / 2)) / (n / 2);
      const tx = FAN_C.x + a * 2.7, ty = FAN_C.y - 0.25 + (1 - Math.abs(a)) * 0.45, tz = FAN_C.z - Math.abs(a) * 1.5;
      const d = clamp(pullT * 1.3 - k * 0.025);
      const slide = smooth(0, 0.25, d) * (1 - returnT);
      const fly = smooth(0.2, 1, easeInOut(d)) * (1 - returnT);
      const sxp = from.x - from.side * slide * 0.75;
      P.g.position.set(lerp(sxp, tx, fly), lerp(from.y, ty, fly) + Math.sin(time * 1.5 + k) * 0.04 * fly + Math.sin(fly * Math.PI) * 0.8, lerp(from.z, tz, fly));
      e3.set(Math.sin(fly * Math.PI) * 0.3, fly * (Math.PI * 2 - a * 0.45) , 0);
      P.g.rotation.copy(e3);
      P.page.position.x = smooth(0.75, 1, fly) * 0.2;
    });
    queryCard.material.opacity = smooth(1.45, 1.75, s) * (1 - smooth(2.35, 2.6, s));
    queryCard.position.set(FAN_C.x - 0.2, FAN_C.y + 1.25 + Math.sin(time) * 0.03, FAN_C.z + 0.9);
    queryCard.quaternion.copy(camera.quaternion);

    // chapter 3: the book glows, threads link matching facts, pages turn and the towers of files build up
    const bookA = smooth(2.35, 2.85, s) * (1 - smooth(3.55, 3.8, s));
    threads.forEach((T) => {
      const t = smooth(2.55 + T.r * 0.06, 2.95 + T.r * 0.06, s) * (1 - smooth(3.55, 3.8, s));
      T.m.geometry.setDrawRange(0, Math.floor(T.count * t / 3) * 3);
      T.m.material.opacity = (T.same ? 0.95 : 0.6) * (t > 0 ? 1 : 0) * (0.8 + 0.2 * Math.sin(time * 3 + T.r));
    });
    leaves.forEach((L) => {
      const cyc = (time * 0.18 + L.phase) % 1, u = easeInOut(smooth(0.1, 0.8, cyc));
      L.pivot.rotation.y = -u * Math.PI * 0.985;
      L.leaf.material.opacity = bookA * (1 - smooth(0.85, 1, cyc)) * smooth(0, 0.1, cyc);
      L.leaf.visible = bookA > 0.02;
    });
    const fallT = smooth(2.4, 3.1, s);
    drops.forEach((D) => {
      const t = clamp((fallT - D.delay) / 0.3);
      D.m.position.lerpVectors(D.from, D.to, 1 - Math.pow(1 - t, 3));
      D.m.rotation.set(0, D.rot + D.spin * (1 - t), (1 - t) * 0.6);
      D.m.visible = t > 0;
    });

    // chapter 4: briefs fly from both tables to the bench; seals light as they are verified
    const courtActive = smooth(3.45, 3.9, s);
    // the walking lawyer, and the two advocates arguing in court
    {
      const hold = walkAt(s, walkPos);
      const moved = walkPrev.distanceTo(walkPos);
      walker.userData.phase += moved * 3.2;
      const walking = smooth(0.0005, 0.01, moved) ;
      walker.userData.walkAmt = lerp(walker.userData.walkAmt || 0, walking, 0.2);
      walker.position.copy(walkPos);
      walkAt(Math.min(9, s + 0.02), walkAhead);
      if (walkAhead.distanceToSquared(walkPos) > 1e-4) walker.rotation.y = Math.atan2(walkAhead.x - walkPos.x, walkAhead.z - walkPos.z);
      else { const f = FACE[String(hold ? hold[3] : walkPos.z)]; if (f !== undefined) { const d = ((f - walker.rotation.y + Math.PI * 3) % (Math.PI * 2)) - Math.PI; walker.rotation.y += d * 0.12; } }
      walkPrev.copy(walkPos);
      poseWalk(walker, walker.userData.walkAmt);
      const argue = smooth(4.05, 4.25, s) * (1 - smooth(4.45, 4.6, s));
      const turn = (Math.sin(time * 0.9) + 1) / 2; // the advocates take turns
      if (argue > 0.01) { poseArgue(walker, argue * smooth(0.35, 0.65, 1 - turn), time, -1); }
      poseArgue(opponent, argue * smooth(0.35, 0.65, turn), time, 1);
    }
    seals.forEach((S, k) => { S.material.opacity = courtActive * (0.3 + 0.7 * clamp(Math.sin(time * 1.4 - k * 0.7) * 2)); });
    tables.forEach((T, k) => { T.L.intensity = 14 + 10 * courtActive * (0.75 + 0.25 * Math.sin(time * 3 + k * 2)); });

    // chapter 5: once the camera arrives, the judge lifts the gavel and strikes twice
    if (s > 4.55) { if (!cues.seqOn) { cues.seqOn = true; cues.seqStart = performance.now(); cues.k1 = cues.k2 = false; } cues.seqT = (performance.now() - cues.seqStart) / 1000; }
    else if (s < 4.3) { cues.seqOn = false; cues.seqT = 0; cues.autoDone = false; }
    const T = cues.seqOn ? cues.seqT : 0;
    // keyframes (seconds): lift, first strike at 1.05, small lift, second strike at 1.6
    const lift1 = smooth(0.15, 0.85, T), down1 = smooth(0.95, 1.05, T), lift2 = smooth(1.12, 1.42, T), down2 = smooth(1.5, 1.6, T), settle = smooth(1.9, 2.6, T);
    let pitch = lerp(REST, RAISE, lift1);
    pitch = lerp(pitch, strikePitch, down1);
    pitch = lerp(pitch, strikePitch - 0.9, lift2 * (1 - down2));
    pitch = lerp(pitch, REST, settle);
    shoulder.rotation.x = pitch;
    elbow.rotation.x = ELBOW - 0.35 * lift1 * (1 - down1) - 0.2 * lift2 * (1 - down2);
    headG.rotation.x = 0.12 + Math.sin(time * 0.6) * 0.03 + 0.08 * (down1 - settle);
    torso.rotation.x = -0.04 * lift1 * (1 - down1);
    const hitA = T > 1.05 ? Math.max(0, 1 - (T - 1.05) / 0.9) : 0, hitB = T > 1.6 ? Math.max(0, 1 - (T - 1.6) / 1.1) : 0;
    if (T > 1.05 && !cues.k1) { cues.k1 = true; Sound.gavel(); }
    if (T > 1.6 && !cues.k2) { cues.k2 = true; Sound.gavel(); }
    const ringT = hitB > 0 ? 1 - hitB : 1 - hitA;
    const impact = Math.max(hitA, hitB) > 0 ? 1 : 0;
    shock.scale.setScalar(1 + ringT * 18);
    shock.material.opacity = Math.max(hitA, hitB) * 0.95;
    flash.intensity = Math.pow(Math.max(hitA, hitB), 2) * 110;
    const titleA = smooth(2.0, 2.6, T);
    // the site opens by itself a moment after the title appears
    if (T > 4.6 && !cues.autoDone && smoothP < 0.95) { cues.autoDone = true; document.querySelector('#main-site')?.scrollIntoView({ behavior: 'smooth' }); }

    // final push into the light
    const dive = smooth(0.89, 1.0, smoothP);
    const shake = Math.max(hitA, hitB) * 0.05;
    camPos.x += mouseS.x * 0.6 + (Math.random() - 0.5) * shake; camPos.y += -mouseS.y * 0.35 + (Math.random() - 0.5) * shake;
    camPos.lerp(V(blockPos.x, 3.9, blockPos.z + 1.4), dive * 0.85);
    camera.position.copy(camPos);
    camera.lookAt(camTgt);
    bloom.strength = 0.5 + Math.max(hitA, hitB) * 0.9 + dive * 1.8;
    bloom.threshold = 0.82 - dive * 0.6;
    renderer.toneMappingExposure = 1.05 + dive * 1.6;
    stars.material.opacity = 0.8 * (1 - smooth(0.5, 1, s));

    // HTML overlays
    pulled.slice(0, 3).forEach((P, k) => place(simLabels[k], tmpV.copy(P.g.position).add(V(-0.35, k === 0 ? 0.62 : -0.5, 0)).clone(), smooth(1.85, 2.0, s) * (1 - smooth(2.3, 2.45, s))));
    const bA = smooth(2.8, 3.0, s) * (1 - smooth(3.4, 3.6, s));
    place(balLabels[0], towerTop[0], bA);
    place(balLabels[1], towerTop[1], bA);
    const agA = smooth(3.7, 3.95, s) * (1 - smooth(4.25, 4.45, s));
    place(agLabels[0], V(tables[0].x, 2.5, tables[0].z), agA);
    place(agLabels[1], V(tables[1].x, 2.5, tables[1].z), agA);
    place(agLabels[2], V(0, 5.9, CZ - 1.5), agA);

    chapters.forEach((el, k) => {
      const a = k === STAGES - 1 ? titleA * (1 - smooth(0.92, 0.965, smoothP)) : (k === 0 && s < 0.3 ? 1 : clamp((0.5 - Math.abs(s - k)) / 0.2));
      el.style.opacity = a;
      el.style.transform = `translateY(${(s - k) * -40}px)`;
      const h2 = el.firstElementChild?.nextElementSibling; if (h2) { const b = 1 - smooth(0.35, 0.9, a); h2.style.filter = b > 0.01 ? `blur(${(b * 8).toFixed(1)}px)` : 'none'; h2.style.letterSpacing = `${(-1.5 + b * 5).toFixed(2)}px`; }
      el.style.pointerEvents = a > 0.5 ? 'auto' : 'none';
    });
    const active = Math.round(Math.min(s, STAGES - 1));
    // sound cues follow the scroll, in both directions
    if (active !== cues.chapter) { Sound.whoosh(Math.abs(active - cues.chapter) > 1 ? 1.3 : 1); cues.chapter = active; }
    if (!cues.door && s > 0.35) { cues.door = true; Sound.door(); } else if (s < 0.2) cues.door = false;
    if (!cues.pull && s > 1.62) { cues.pull = true; Sound.chime(); } else if (s < 1.4) cues.pull = false;
    // letterbox bars: present through the story, open up for the finale
    const barK = 1 - titleA;
    bars.forEach((b, k) => { b.style.transform = `translateY(${(k ? 1 : -1) * (1 - barK) * 100}%)`; });
    dots.forEach((d, k) => d.classList.toggle('is-active', k === active));
    hint.style.opacity = 1 - smooth(0.01, 0.05, smoothP);
    fade.style.opacity = smooth(0.95, 1.0, smoothP);

    composer.render();
  }
  function frame() {
    requestAnimationFrame(frame);
    if (!running) return;
    const dt = Math.min(clock.getDelta(), 0.05);
    render(dt, clock.elapsedTime);
  }
  // test hook: render a single frame at a given scroll progress (used for screenshots)
  window.__i3 = { renderAt(p, t = 3) { progress = p; smoothP = p; render(0, t); } };
  frame();
}

main();
