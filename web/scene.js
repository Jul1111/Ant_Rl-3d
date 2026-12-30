// The 3D view. Units are metres and Z is up, as in the physics engine.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const COLORS = { sky: 0xdce5e4, abyss: 0x2f5560, deck: "#f3f5f0", ink: "#12323a", grid: "#c9d4d2",
  hazard: "#f2b705", ant: 0xa3341f, feet: 0x4a1c14, target: 0x2447d8 };
const EDGE = 1;            // width of the striped border: targets are never placed there
const THICKNESS = 0.6;
const TRAIL_POINTS = 240;

function deckTexture(size) {
  const px = Math.min(128, Math.floor(2048 / size));
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size * px;
  const c = canvas.getContext("2d");
  const full = canvas.width, edge = EDGE * px;
  c.fillStyle = COLORS.hazard;
  c.fillRect(0, 0, full, full);
  c.strokeStyle = COLORS.ink;
  c.lineWidth = px * 0.28;
  for (let x = -full; x < full; x += px * 0.8) {
    c.beginPath(); c.moveTo(x, full); c.lineTo(x + full, 0); c.stroke();
  }
  c.fillStyle = COLORS.deck;
  c.fillRect(edge, edge, full - 2 * edge, full - 2 * edge);
  c.strokeStyle = COLORS.grid;
  c.lineWidth = 2;
  for (let i = 2; i < size - 1; i++) {
    c.beginPath();
    c.moveTo(i * px, edge); c.lineTo(i * px, full - edge);
    c.moveTo(edge, i * px); c.lineTo(full - edge, i * px);
    c.stroke();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function shapeOf({ shape, size }) {
  if (shape === "SPHERE") return new THREE.SphereGeometry(size[0], 32, 20);
  // MuJoCo capsules lie along Z, Three.js ones along Y.
  if (shape === "CAPSULE") return new THREE.CapsuleGeometry(size[0], size[1] * 2, 8, 18).rotateX(Math.PI / 2);
  throw new Error(`No drawing for shape ${shape}`);
}

// MuJoCo quaternions are w, x, y, z.
const quaternion = (q, i = 0) => new THREE.Quaternion(q[i + 1], q[i + 2], q[i + 3], q[i]);

export class ArenaView {
  constructor(canvas, onPlatformClick) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(COLORS.sky, 30, 90);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 300);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-7.5, -9, 6.5);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 45;
    this.follow = true;
    this.inset = { right: 0, bottom: 0 };
    this.frames = [];
    this.bodies = [];

    this.scene.add(this.#backdrop(), new THREE.HemisphereLight(0xffffff, 0x7d9a9e, 1.7));
    this.sun = new THREE.DirectionalLight(0xfff3dd, 1.9);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 40 });
    this.sun.shadow.normalBias = 0.03;
    this.scene.add(this.sun, this.sun.target);

    this.platform = new THREE.Group();
    this.ant = new THREE.Group();
    this.marker = this.#targetMarker();
    this.trail = this.#trailLine();
    this.scene.add(this.platform, this.ant, this.marker, this.trail);

    this.#listenForClicks(canvas, onPlatformClick);
    addEventListener("resize", () => this.resize());
    this.resize();
    this.renderer.setAnimationLoop(() => this.#draw());
  }

  // Pale at the horizon and dark underneath, so that the void reads as depth.
  #backdrop() {
    const material = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      uniforms: { sky: { value: new THREE.Color(COLORS.sky) }, abyss: { value: new THREE.Color(COLORS.abyss) } },
      vertexShader: "varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
      fragmentShader: `uniform vec3 sky; uniform vec3 abyss; varying vec3 d;
        void main(){ gl_FragColor = vec4(mix(sky, abyss, smoothstep(0.02, -0.75, normalize(d).z)), 1.);
        #include <colorspace_fragment>
        }`,
    });
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(150, 32, 24), material);
    return this.sky;
  }

  #targetMarker() {
    const group = new THREE.Group();
    const paint = new THREE.MeshBasicMaterial({ color: COLORS.target });
    this.ring = new THREE.Mesh(new THREE.RingGeometry(0.88, 1, 64), paint);
    this.ring.position.z = 0.012;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.7).rotateX(Math.PI / 2), paint);
    pole.position.z = 0.85;
    const flagShape = new THREE.Shape([[0, 0], [0.62, -0.21], [0, -0.42]].map(([x, y]) => new THREE.Vector2(x, y)));
    const flag = new THREE.Mesh(new THREE.ShapeGeometry(flagShape).rotateX(Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: COLORS.target, side: THREE.DoubleSide }));
    flag.position.z = 1.7;
    group.add(this.ring, pole, flag);
    return group;
  }

  #trailLine() {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3));
    geometry.setDrawRange(0, 0);
    const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: COLORS.ant }));
    line.frustumCulled = false;
    return line;
  }

  #listenForClicks(canvas, onPlatformClick) {
    let start = null;
    const ray = new THREE.Raycaster();
    const ground = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    canvas.addEventListener("pointerdown", (e) => { start = e.button === 0 ? [e.clientX, e.clientY] : null; });
    canvas.addEventListener("pointerup", (e) => {
      if (!start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 5) return; // it was a drag
      ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), this.camera);
      const hit = ray.ray.intersectPlane(ground, new THREE.Vector3());
      if (hit && Math.max(Math.abs(hit.x), Math.abs(hit.y)) < this.size / 2) onPlatformClick(hit.x, hit.y);
    });
  }

  setWorld({ size, geoms, targetRadius, dt }) {
    this.size = size;
    this.dt = dt * 1000;
    for (const group of [this.platform, this.ant]) {
      group.traverse((o) => { o.geometry?.dispose(); [o.material].flat().forEach((m) => { m?.map?.dispose(); m?.dispose(); }); });
      group.clear();
    }

    const side = new THREE.MeshLambertMaterial({ color: COLORS.abyss });
    const top = new THREE.MeshLambertMaterial({ map: deckTexture(size) });
    const deck = new THREE.Mesh(new THREE.BoxGeometry(size, size, THICKNESS), [side, side, side, side, top, side]);
    deck.position.z = -THICKNESS / 2;
    deck.receiveShadow = true;
    const column = new THREE.Mesh(new THREE.CylinderGeometry(size * 0.16, size * 0.1, 70, 4).rotateX(Math.PI / 2).rotateZ(Math.PI / 4), side);
    column.position.z = -THICKNESS - 35;
    this.platform.add(deck, column);

    this.ring.scale.setScalar(targetRadius);
    this.bodies = [];
    for (const geom of geoms) {
      const body = (this.bodies[geom.body] ??= new THREE.Group());
      const isFoot = geom.shape === "CAPSULE" && geom.size[1] > 0.2 * geoms[1].size[1] / 0.1414;
      const mesh = new THREE.Mesh(shapeOf(geom), new THREE.MeshStandardMaterial({ color: isFoot ? COLORS.feet : COLORS.ant, roughness: 0.45 }));
      mesh.position.fromArray(geom.position);
      mesh.quaternion.copy(quaternion(geom.rotation));
      mesh.castShadow = true;
      body.add(mesh);
    }
    this.bodies.forEach((body) => this.ant.add(body));
    this.frames = [];
  }

  addFrame(frame, speed) {
    const now = performance.now();
    this.interval = this.dt / speed;
    if (frame.jumped) { this.frames = []; this.trailPoints = []; }
    this.frames.push({ time: now, bodies: frame.bodies });
    if (this.frames.length > 2) this.frames.shift();
    this.marker.position.set(...frame.target, 0);

    const [x, y, z] = frame.bodies;
    this.trailPoints = [...(this.trailPoints ?? []), [x, y, z > 0 ? 0.015 : z]].slice(-TRAIL_POINTS);
    const { geometry } = this.trail;
    geometry.attributes.position.array.set(this.trailPoints.flat());
    geometry.attributes.position.needsUpdate = true;
    geometry.setDrawRange(0, this.trailPoints.length);
  }

  // The physics runs at 20 frames per second: blend between the last two for smooth motion.
  #poseAnt() {
    const [a, b = a] = this.frames;
    if (!a) return;
    const t = Math.min((performance.now() - b.time) / this.interval, 1);
    this.bodies.forEach((body, n) => {
      const i = n * 7;
      body.position.fromArray(a.bodies, i).lerp(new THREE.Vector3().fromArray(b.bodies, i), t);
      body.quaternion.copy(quaternion(a.bodies, i + 3)).slerp(quaternion(b.bodies, i + 3), t);
    });
  }

  #draw() {
    this.#poseAnt();
    const torso = this.bodies[0]?.position;
    if (torso) {
      const goal = this.follow ? torso.clone().setZ(Math.max(torso.z, -1.5)) : new THREE.Vector3();
      const move = goal.sub(this.controls.target).multiplyScalar(0.08);
      this.controls.target.add(move);
      this.camera.position.add(move);
      this.sun.target.position.copy(torso);
      this.sun.position.copy(torso).add(new THREE.Vector3(-6, 4, 14));
    }
    this.controls.update();
    this.sky.position.copy(this.camera.position);
    this.renderer.render(this.scene, this.camera);
  }

  // Centres the view in the part of the window that panels leave free.
  setInset(right, bottom) {
    this.inset = { right, bottom };
    this.resize();
  }

  resize() {
    const { right, bottom } = this.inset;
    this.renderer.setSize(innerWidth, innerHeight, false);
    this.camera.aspect = innerWidth / innerHeight;
    this.camera.setViewOffset(innerWidth, innerHeight, right / 2, bottom / 2, innerWidth, innerHeight);
    this.camera.updateProjectionMatrix();
  }
}
