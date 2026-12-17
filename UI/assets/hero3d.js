// PrecedentFinder — gold scales of justice beside the main page title.
// The beam tips toward whichever side the mouse is on, then settles back to level.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const canvas = document.querySelector('#hero-scales');
if (canvas && window.matchMedia('(min-width: 901px)').matches) {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch (e) { renderer = null; }
  if (renderer) start(renderer);
}

function start(renderer) {
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
  camera.position.set(0, 2.4, 17.5);
  camera.lookAt(0, 1.9, 0);

  const gold = new THREE.MeshStandardMaterial({ color: 0xc8963e, metalness: 1, roughness: 0.18 });
  const goldBright = new THREE.MeshStandardMaterial({ color: 0xe8be6a, metalness: 1, roughness: 0.12, emissive: 0x3a2206 });
  const marble = new THREE.MeshStandardMaterial({ color: 0x3d0f1a, roughness: 0.3, metalness: 0.2 });
  const root = new THREE.Group(); scene.add(root);
  const add = (geo, mat, x, y, z, parent = root) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); parent.add(m); return m; };
  add(new THREE.CylinderGeometry(1.7, 1.9, 0.35, 64), marble, 0, -1.6, 0);
  add(new THREE.CylinderGeometry(1.25, 1.55, 0.3, 64), marble, 0, -1.28, 0);
  add(new THREE.CylinderGeometry(0.75, 0.95, 0.25, 48), gold, 0, -1.0, 0);
  add(new THREE.CylinderGeometry(0.09, 0.13, 6.2, 32), gold, 0, 2.0, 0);
  for (const y of [0.2, 3.4]) { const r = add(new THREE.TorusGeometry(0.17, 0.05, 12, 32), goldBright, 0, y, 0); r.rotation.x = Math.PI / 2; }
  add(new THREE.SphereGeometry(0.28, 32, 24), goldBright, 0, 5.35, 0);
  const pivot = new THREE.Group(); pivot.position.y = 4.85; root.add(pivot);
  const bar = add(new THREE.CylinderGeometry(0.075, 0.075, 6.4, 24), gold, 0, 0, 0, pivot); bar.rotation.z = Math.PI / 2;
  for (const sx of [-1, 1]) {
    add(new THREE.SphereGeometry(0.13, 20, 16), goldBright, sx * 3.2, 0, 0, pivot);
  }
  const link = new THREE.TorusGeometry(0.055, 0.015, 6, 12);
  const pans = [-1, 1].map((sx) => {
    const hang = new THREE.Group(); hang.position.x = sx * 3.2; pivot.add(hang);
    for (let c = 0; c < 3; c++) {
      const a = c * (Math.PI * 2 / 3) + 0.5, end = new THREE.Vector3(Math.cos(a) * 1.05, -2.9, Math.sin(a) * 1.05);
      for (let l = 0; l < 18; l++) { const m = add(link, gold, 0, 0, 0, hang); m.position.copy(end).multiplyScalar((l + 0.5) / 18); m.lookAt(end); if (l % 2) m.rotateZ(Math.PI / 2); }
    }
    add(new THREE.SphereGeometry(1.2, 64, 16, 0, Math.PI * 2, Math.PI * 0.62, Math.PI * 0.38), new THREE.MeshStandardMaterial({ color: 0xd2a04a, metalness: 1, roughness: 0.16, side: THREE.DoubleSide }), 0, -1.85, 0, hang);
    const rim = add(new THREE.TorusGeometry(1.12, 0.045, 10, 64), goldBright, 0, -2.9, 0, hang); rim.rotation.x = Math.PI / 2;
    return hang;
  });
  scene.add(new THREE.HemisphereLight(0xfff3dd, 0x6b4a2a, 0.9));
  const key = new THREE.DirectionalLight(0xffe2b0, 2.2); key.position.set(4, 8, 6); scene.add(key);
  const rim = new THREE.DirectionalLight(0xb26a7a, 1.2); rim.position.set(-6, 3, -4); scene.add(rim);

  // gold dust
  const N = 160, pos = new Float32Array(N * 3), seed = [];
  for (let i = 0; i < N; i++) { seed.push([Math.random() * Math.PI * 2, 2.5 + Math.random() * 3.5, Math.random() * 7 - 1.5, 0.1 + Math.random() * 0.25]); }
  const dustGeo = new THREE.BufferGeometry(); dustGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ color: 0xc8963e, size: 0.06, transparent: true, opacity: 0.8 }));
  scene.add(dust);

  function resize() { const w = canvas.clientWidth, h = canvas.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
  window.addEventListener('resize', resize); resize();
  let mx = 0, my = 0, tilt = 0, visible = true;
  window.addEventListener('pointermove', (e) => { mx = e.clientX / window.innerWidth - 0.5; my = e.clientY / window.innerHeight - 0.5; }, { passive: true });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
  const clock = new THREE.Clock();
  (function loop() {
    requestAnimationFrame(loop);
    if (!visible) return;
    const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime;
    // the beam leans toward the side the mouse is on, like weighing an argument
    tilt += ((-mx * 0.35) - tilt) * (1 - Math.exp(-dt * 2.5));
    pivot.rotation.z = tilt + Math.sin(t * 0.9) * 0.01;
    pans.forEach((h) => { h.rotation.z = -pivot.rotation.z; });
    root.rotation.y = Math.sin(t * 0.25) * 0.35 + mx * 0.4;
    root.rotation.x = my * 0.12;
    root.position.y = Math.sin(t * 0.8) * 0.08;
    for (let i = 0; i < N; i++) { const [a, r, y, sp] = seed[i]; const ang = a + t * sp; pos.set([Math.cos(ang) * r, y + Math.sin(t * sp * 2 + a) * 0.3, Math.sin(ang) * r], i * 3); }
    dustGeo.attributes.position.needsUpdate = true;
    renderer.render(scene, camera);
  })();
}
