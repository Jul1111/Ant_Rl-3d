// The 3D view. Units are metres and Z is up, as in the physics engine.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const COLORS = { sky: 0xdce5e4, abyss: 0x2f5560, deck: "#f3f5f0", ice: "#bfe0ea", prop: 0x7fa0a4, ink: "#12323a", grid: "#c9d4d2",
  hazard: "#f2b705", ant: 0xa3341f, feet: 0x4a1c14, target: 0x2447d8 };
const EDGE = 1;            // width of the striped border: targets are never placed there
const THICKNESS = 0.6;
const TRAIL_POINTS = 240;
const GAP = 5;             // void between two platforms

function deckTexture([width, depth], color) {
  const px = Math.min(128, Math.floor(2048 / Math.max(width, depth)));
  const canvas = document.createElement("canvas");
  const w = canvas.width = Math.round(width * px), h = canvas.height = Math.round(depth * px);
  const c = canvas.getContext("2d");
  const edge = Math.min(EDGE, Math.min(width, depth) / 8) * px;
  c.fillStyle = COLORS.hazard;
  c.fillRect(0, 0, w, h);
  c.strokeStyle = COLORS.ink;
  c.lineWidth = px * 0.28;
  for (let x = -h; x < w; x += px * 0.8) {
    c.beginPath(); c.moveTo(x, h); c.lineTo(x + h, 0); c.stroke();
  }
  c.fillStyle = color;
  c.fillRect(edge, edge, w - 2 * edge, h - 2 * edge);
  c.strokeStyle = COLORS.grid;
  c.lineWidth = 2;
  c.beginPath();
  for (let x = px; x < w - edge; x += px) if (x > edge) { c.moveTo(x, edge); c.lineTo(x, h - edge); }
  for (let y = px; y < h - edge; y += px) if (y > edge) { c.moveTo(edge, y); c.lineTo(w - edge, y); }
  c.stroke();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function shapeOf({ shape, size }) {
  if (shape === "SPHERE") return new THREE.SphereGeometry(size[0], 32, 20);
  // MuJoCo capsules lie along Z, Three.js ones along Y.
  if (shape === "CAPSULE") return new THREE.CapsuleGeometry(size[0], size[1] * 2, 8, 18).rotateX(Math.PI / 2);
  if (shape === "BOX") return new THREE.BoxGeometry(size[0] * 2, size[1] * 2, size[2] * 2);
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
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 600);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-7.5, -9, 6.5);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 45;
    this.follow = true;
    this.inset = { left: 0, right: 0, bottom: 0 };
    this.arenas = [];
    this.followed = 0;

    this.scene.add(this.#backdrop(), new THREE.HemisphereLight(0xffffff, 0x7d9a9e, 1.7));
    this.sun = new THREE.DirectionalLight(0xfff3dd, 1.9);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.normalBias = 0.03;
    this.scene.add(this.sun, this.sun.target);

    this.world = new THREE.Group();
    this.scene.add(this.world);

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

  #targetMarker(radius) {
    const group = new THREE.Group();
    const paint = new THREE.MeshBasicMaterial({ color: COLORS.target });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.88, 1, 64).scale(radius, radius, 1), paint);
    ring.position.z = 0.012;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.7).rotateX(Math.PI / 2), paint);
    pole.position.z = 0.85;
    const flagShape = new THREE.Shape([[0, 0], [0.62, -0.21], [0, -0.42]].map(([x, y]) => new THREE.Vector2(x, y)));
    const flag = new THREE.Mesh(new THREE.ShapeGeometry(flagShape).rotateX(Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: COLORS.target, side: THREE.DoubleSide }));
    flag.position.z = 1.7;
    group.add(ring, pole, flag);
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
      if (!hit) return;
      this.arenas.forEach(({ group: { position } }, i) => {
        const x = hit.x - position.x, y = hit.y - position.y;
        if (Math.abs(x) > this.size[0] / 2 || Math.abs(y) > this.size[1] / 2) return;
        this.followed = i;
        onPlatformClick(i, x, y);
      });
    });
  }

  setWorld({ ants, course, size, geoms, props, targetRadius, dt }) {
    const layout = `${ants} ${course}`;
    const sameLayout = layout === this.layout;
    this.layout = layout;
    this.size = size;
    this.dt = dt * 1000;
    this.world.traverse((o) => {
      o.geometry?.dispose();
      [o.material].flat().forEach((m) => { m?.map?.dispose(); m?.dispose(); });
    });
    this.world.clear();

    // Every arena shares these, so twenty cost little more than one.
    const side = new THREE.MeshLambertMaterial({ color: COLORS.abyss });
    const top = new THREE.MeshLambertMaterial({ map: deckTexture(size, course === "ice" ? COLORS.ice : COLORS.deck) });
    const deckShape = new THREE.BoxGeometry(...size, THICKNESS);
    const columnShape = new THREE.CylinderGeometry(Math.min(...size) * 0.16, Math.min(...size) * 0.1, 240, 4)
      .rotateX(Math.PI / 2).rotateZ(Math.PI / 4);
    const skin = new THREE.MeshStandardMaterial({ color: COLORS.ant, roughness: 0.45 });
    const feet = new THREE.MeshStandardMaterial({ color: COLORS.feet, roughness: 0.45 });
    const longest = Math.max(...geoms.map((g) => (g.shape === "CAPSULE" ? g.size[1] : 0)));
    const parts = geoms.map((geom) => ({
      geom, shape: shapeOf(geom), material: geom.size[1] > longest * 0.9 ? feet : skin,
    }));

    const propPaint = new THREE.MeshLambertMaterial({ color: COLORS.prop });
    const obstacles = props.map((geom) => ({ geom, shape: shapeOf(geom) }));

    // A block of platforms as close to square as possible, whatever the shape of one.
    const [pitchX, pitchY] = size.map((side) => side + GAP);
    const columns = Math.min(ants, Math.ceil(Math.sqrt(ants * pitchY / pitchX)));
    const rows = Math.ceil(ants / columns);
    this.arenas = Array.from({ length: ants }, (_, i) => {
      const group = new THREE.Group();
      group.position.set((i % columns - (columns - 1) / 2) * pitchX, (Math.floor(i / columns) - (rows - 1) / 2) * pitchY, 0);
      const deck = new THREE.Mesh(deckShape, [side, side, side, side, top, side]);
      deck.position.z = -THICKNESS / 2;
      deck.receiveShadow = true;
      const column = new THREE.Mesh(columnShape, side);
      column.position.z = -THICKNESS - 120;
      for (const { geom, shape } of obstacles) {
        const mesh = new THREE.Mesh(shape, propPaint);
        mesh.position.fromArray(geom.position);
        mesh.quaternion.copy(quaternion(geom.rotation));
        mesh.castShadow = mesh.receiveShadow = true;
        group.add(mesh);
      }
      const marker = this.#targetMarker(targetRadius);
      const trail = this.#trailLine();
      const bodies = [];
      for (const { geom, shape, material } of parts) {
        const body = (bodies[geom.body] ??= new THREE.Group());
        const mesh = new THREE.Mesh(shape, material);
        mesh.position.fromArray(geom.position);
        mesh.quaternion.copy(quaternion(geom.rotation));
        mesh.castShadow = true;
        body.add(mesh);
      }
      group.add(deck, column, marker, trail, ...bodies.filter(Boolean));
      this.world.add(group);
      return { group, marker, trail, bodies, frames: [], trailPoints: [] };
    });

    this.span = Math.max(columns * pitchX, rows * pitchY);
    this.controls.maxDistance = Math.max(45, this.span * 2);
    this.scene.fog.near = Math.max(30, this.span * 1.6);
    this.scene.fog.far = this.scene.fog.near * 3;
    if (!sameLayout) {
      this.followed = 0;
      this.setFollow(ants === 1);
      this.reframe();
    } else {
      this.setFollow(this.follow);
    }
  }

  // Follows one ant (the last one clicked), or shows every platform.
  setFollow(follow) {
    this.follow = follow;
    // Shadows cover what is in view: sharp around one ant, wider over all of them.
    const reach = follow ? 5 : this.span * 0.75;
    const { camera } = this.sun.shadow;
    Object.assign(camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: reach * 4 + 30 });
    camera.updateProjectionMatrix();
    this.sunHeight = reach * 2 + 6;
  }

  // Moves the camera to a good distance for what is being watched.
  reframe() {
    const distance = this.follow ? 13 : Math.max(this.span * 1.45, 24);
    const focus = this.#focus();
    this.controls.target.copy(focus);
    this.camera.position.copy(focus).add(new THREE.Vector3(-0.56, -0.67, 0.6).setLength(distance));
  }

  #focus() {
    const arena = this.arenas[this.followed];
    if (!this.follow || !arena) return new THREE.Vector3();
    const torso = arena.bodies[0].position.clone().add(arena.group.position);
    return torso.setZ(Math.max(torso.z, -1.5));
  }

  addFrame({ ants }, speed) {
    if (ants.length !== this.arenas.length) return; // sent just before the number changed
    this.interval = this.dt / speed;
    const now = performance.now();
    ants.forEach(({ bodies, target, jumped }, i) => {
      const arena = this.arenas[i];
      if (jumped) { arena.frames = []; arena.trailPoints = []; }
      arena.frames.push({ time: now, bodies });
      if (arena.frames.length > 2) arena.frames.shift();
      arena.marker.position.set(...target, 0);

      const [x, y, z] = bodies;
      arena.trailPoints.push([x, y, z > 0 ? 0.015 : z]);
      if (arena.trailPoints.length > TRAIL_POINTS) arena.trailPoints.shift();
      const { geometry } = arena.trail;
      geometry.attributes.position.array.set(arena.trailPoints.flat());
      geometry.attributes.position.needsUpdate = true;
      geometry.setDrawRange(0, arena.trailPoints.length);
    });
  }

  // The physics runs at 20 frames per second: blend between the last two for smooth motion.
  #pose({ frames: [a, b = a], bodies }) {
    if (!a) return;
    const t = Math.min((performance.now() - b.time) / this.interval, 1);
    bodies.forEach((body, n) => {
      const i = n * 7;
      body.position.fromArray(a.bodies, i).lerp(new THREE.Vector3().fromArray(b.bodies, i), t);
      body.quaternion.copy(quaternion(a.bodies, i + 3)).slerp(quaternion(b.bodies, i + 3), t);
    });
  }

  #draw() {
    this.arenas.forEach((arena) => this.#pose(arena));
    if (this.arenas.length) {
      const focus = this.#focus();
      const move = focus.clone().sub(this.controls.target).multiplyScalar(0.08);
      this.controls.target.add(move);
      this.camera.position.add(move);
      this.sun.target.position.copy(focus);
      this.sun.position.copy(focus).add(new THREE.Vector3(-0.4, 0.27, 1).multiplyScalar(this.sunHeight));
    }
    this.controls.update();
    this.sky.position.copy(this.camera.position);
    this.renderer.render(this.scene, this.camera);
  }

  // Centres the view in the part of the window that panels leave free.
  setInset(left, right, bottom) {
    this.inset = { left, right, bottom };
    this.resize();
  }

  resize() {
    const { left, right, bottom } = this.inset;
    this.renderer.setSize(innerWidth, innerHeight, false);
    this.camera.aspect = innerWidth / innerHeight;
    this.camera.setViewOffset(innerWidth, innerHeight, (right - left) / 2, bottom / 2, innerWidth, innerHeight);
    this.camera.updateProjectionMatrix();
  }
}
