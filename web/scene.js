// The 3D view. Units are metres and Z is up, as in the physics engine.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { paint } from "./palette.js";

const EDGE = 1;            // width of the tinted border: targets are never placed there
const THICKNESS = 0.6;
const TRAIL_POINTS = 240;
const TOOLBAR = 60;        // height of the buttons over the bottom of the view, in pixels

function deckTexture([width, depth], color) {
  const px = Math.min(128, Math.floor(2048 / Math.max(width, depth)));
  const canvas = document.createElement("canvas");
  const w = canvas.width = Math.round(width * px), h = canvas.height = Math.round(depth * px);
  const c = canvas.getContext("2d");
  const edge = Math.min(EDGE, Math.min(width, depth) / 8) * px;
  c.fillStyle = paint("margin");
  c.fillRect(0, 0, w, h);
  c.fillStyle = color;
  c.beginPath();
  c.roundRect(edge, edge, w - 2 * edge, h - 2 * edge, edge * 0.6);
  c.fill();
  // One dot per metre, to judge speed and distance.
  c.fillStyle = paint("deck-dots");
  for (let x = w / 2 % px; x < w; x += px) {
    for (let y = h / 2 % px; y < h; y += px) {
      if (Math.min(x, w - x) < edge * 1.3 || Math.min(y, h - y) < edge * 1.3) continue;
      c.beginPath(); c.arc(x, y, px * 0.05, 0, 2 * Math.PI); c.fill();
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

// The target is a leaf on a stem: a pointed oval, folded along its middle.
function leafShape(length, width) {
  const half = new THREE.Shape();
  half.moveTo(0, 0);
  half.bezierCurveTo(length * 0.2, width, length * 0.7, width * 0.9, length, 0);
  half.lineTo(0, 0);
  const side = new THREE.ShapeGeometry(half, 16);
  return [side.clone().rotateX(0.45), side.rotateX(Math.PI - 0.45)];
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
  constructor(canvas, onPlatformClick, onAntClick) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(paint("sky"), 30, 90);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 600);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-7.5, -9, 6.5);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 3;
    this.controls.maxDistance = 45;
    this.follow = true;
    this.ants = [];
    this.followed = 0;

    this.scene.add(this.#backdrop(), new THREE.HemisphereLight(0xffffff, 0xc9c6dc, 2));
    this.sun = new THREE.DirectionalLight(0xffffff, 1.8);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.normalBias = 0.03;
    this.scene.add(this.sun, this.sun.target);

    this.world = new THREE.Group();
    this.scene.add(this.world);

    this.#listenForClicks(canvas, onPlatformClick, onAntClick);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.renderer.setAnimationLoop(() => this.#draw());
  }

  // Pale at the horizon and dark underneath, so that the void reads as depth.
  #backdrop() {
    const material = new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false,
      uniforms: { sky: { value: new THREE.Color(paint("sky")) }, abyss: { value: new THREE.Color(paint("abyss")) } },
      vertexShader: "varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
      fragmentShader: `uniform vec3 sky; uniform vec3 abyss; varying vec3 d;
        void main(){ gl_FragColor = vec4(mix(sky, abyss, smoothstep(0.02, -0.75, normalize(d).z)), 1.);
        #include <colorspace_fragment>
        }`,
    });
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(150, 32, 24), material);
    return this.sky;
  }

  #targetMarker(radius, color) {
    const group = new THREE.Group();
    const solid = new THREE.MeshBasicMaterial({ color });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 64).scale(radius, radius, 1), solid);
    ring.position.z = 0.012;
    const disc = new THREE.Mesh(new THREE.CircleGeometry(radius * 0.9, 64),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, depthWrite: false }));
    disc.position.z = 0.01;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.4).rotateX(Math.PI / 2), solid);
    pole.position.z = 0.7;
    const leaf = new THREE.Group();
    const skin = new THREE.MeshStandardMaterial({ color, roughness: 0.6, side: THREE.DoubleSide });
    for (const side of leafShape(0.95, 0.42)) {
      const mesh = new THREE.Mesh(side, skin);
      mesh.castShadow = true;
      leaf.add(mesh);
    }
    leaf.position.z = 1.38;
    leaf.rotation.set(0, -0.6, -0.75, "ZYX"); // rises to the right of the opening view
    group.add(ring, disc, pole, leaf);
    return group;
  }

  #trailLine(color) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3));
    geometry.setDrawRange(0, 0);
    const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color }));
    line.frustumCulled = false;
    return line;
  }

  #listenForClicks(canvas, onPlatformClick, onAntClick) {
    let start = null;
    const ray = new THREE.Raycaster();
    const ground = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    canvas.addEventListener("pointerdown", (e) => { start = e.button === 0 ? [e.clientX, e.clientY] : null; });
    canvas.addEventListener("pointerup", (e) => {
      if (!start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 5) return; // it was a drag
      const { left, top, width, height } = canvas.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2((e.clientX - left) / width * 2 - 1, 1 - (e.clientY - top) / height * 2), this.camera);
      const touched = this.ants.findIndex(({ bodies }) =>
        ray.ray.distanceToPoint(bodies[0].getWorldPosition(new THREE.Vector3())) < 0.45);
      if (touched >= 0 && this.ants.length > 1) {
        this.followed = touched;
        onAntClick();
        return;
      }
      const hit = ray.ray.intersectPlane(ground, new THREE.Vector3());
      if (hit && Math.abs(hit.x) < this.size[0] / 2 && Math.abs(hit.y) < this.size[1] / 2) onPlatformClick(hit.x, hit.y);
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

    const side = new THREE.MeshLambertMaterial({ color: paint("deck-side") });
    const top = new THREE.MeshLambertMaterial({ map: deckTexture(size, paint(course === "ice" ? "ice" : "deck")) });
    const deck = new THREE.Mesh(new THREE.BoxGeometry(...size, THICKNESS), [side, side, side, side, top, side]);
    deck.position.z = -THICKNESS / 2;
    deck.receiveShadow = true;
    this.world.add(deck);

    const propSkin = new THREE.MeshLambertMaterial({ color: paint("block") });
    for (const geom of props) {
      const mesh = new THREE.Mesh(shapeOf(geom), propSkin);
      mesh.position.fromArray(geom.position);
      mesh.quaternion.copy(quaternion(geom.rotation));
      mesh.castShadow = mesh.receiveShadow = true;
      this.world.add(mesh);
    }

    // Shapes are shared, so twenty ants cost little more than one.
    const longest = Math.max(...geoms.map((g) => (g.shape === "CAPSULE" ? g.size[1] : 0)));
    const parts = geoms.map((geom) => ({ geom, shape: shapeOf(geom), isFoot: geom.size[1] > longest * 0.9 }));
    const feet = new THREE.MeshStandardMaterial({ color: paint("feet"), roughness: 0.35 });
    this.ants = Array.from({ length: ants }, (_, i) => {
      // With several ants, each one wears the colour of its own target.
      const color = ants === 1 ? paint("cherry") : new THREE.Color().setHSL((i * 0.382 + 0.96) % 1, 0.8, 0.42);
      const skin = new THREE.MeshStandardMaterial({ color, roughness: 0.35 });
      const marker = this.#targetMarker(targetRadius, ants === 1 ? paint("leaf") : color);
      const trail = this.#trailLine(color);
      const bodies = [];
      for (const { geom, shape, isFoot } of parts) {
        const body = (bodies[geom.body] ??= new THREE.Group());
        const mesh = new THREE.Mesh(shape, isFoot ? feet : skin);
        mesh.position.fromArray(geom.position);
        mesh.quaternion.copy(quaternion(geom.rotation));
        mesh.castShadow = true;
        body.add(mesh);
      }
      this.world.add(marker, trail, ...bodies.filter(Boolean));
      return { marker, trail, bodies, frames: [], trailPoints: [] };
    });

    this.span = Math.max(...size);
    this.controls.maxDistance = Math.max(45, this.span * 2.5);
    if (!sameLayout) {
      this.followed = 0;
      this.setFollow(ants === 1);
      this.reframe();
    } else {
      this.setFollow(this.follow);
    }
  }

  // Follows one ant (the last one clicked), or shows the whole platform.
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
    const distance = this.follow ? 13 : this.span * 1.65;
    const focus = this.#focus();
    this.controls.target.copy(focus);
    this.camera.position.copy(focus).add(new THREE.Vector3(-0.56, -0.67, 0.6).setLength(distance));
  }

  #focus() {
    const ant = this.ants[this.followed];
    if (!this.follow || !ant) return new THREE.Vector3();
    const torso = ant.bodies[0].position.clone();
    return torso.setZ(Math.max(torso.z, -1.5));
  }

  addFrame({ ants }, speed) {
    if (ants.length !== this.ants.length) return; // sent just before the number changed
    this.interval = this.dt / speed;
    const now = performance.now();
    ants.forEach(({ bodies, target, jumped }, i) => {
      const ant = this.ants[i];
      if (jumped) { ant.frames = []; ant.trailPoints = []; }
      ant.frames.push({ time: now, bodies });
      if (ant.frames.length > 2) ant.frames.shift();
      ant.marker.position.set(...target, 0);

      const [x, y, z] = bodies;
      ant.trailPoints.push([x, y, z > 0 ? 0.015 : z]);
      if (ant.trailPoints.length > TRAIL_POINTS) ant.trailPoints.shift();
      const { geometry } = ant.trail;
      geometry.attributes.position.array.set(ant.trailPoints.flat());
      geometry.attributes.position.needsUpdate = true;
      geometry.setDrawRange(0, ant.trailPoints.length);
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
    this.ants.forEach((ant) => this.#pose(ant));
    if (this.ants.length) {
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

  resize() {
    const { clientWidth: width, clientHeight: height } = this.renderer.domElement;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.setViewOffset(width, height, 0, TOOLBAR / 2, width, height); // centred above the toolbar
    this.camera.updateProjectionMatrix();
    this.renderer.render(this.scene, this.camera); // resizing clears the canvas
  }
}
