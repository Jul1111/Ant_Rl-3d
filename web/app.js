import { Curve } from "./curve.js";
import { Panel } from "./panel.js";
import { ArenaView } from "./scene.js";

const $ = (id) => document.getElementById(id);
let socket, status, latest;

const send = (message) => {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
};
const view = new ArenaView($("scene"), (ant, x, y) => send({ type: "target", ant, x, y }));
const panel = new Panel($("panel"), (values) => send({ type: "settings", values }));
const curve = new Curve($("curve"));

// Messages from the server

const handlers = {
  controls: ({ controls }) => panel.build(controls),
  world: (world) => { view.setWorld(world); showFollow(); },
  metrics: ({ rows, reset }) => {
    curve.add(rows, reset);
    latest = curve.rows.at(-1);
    $("curve-label").textContent = latest ? `Targets reached per episode, highest ${curve.best.toFixed(1)}` : "";
  },
  frame: (frame) => view.addFrame(frame, status?.speed ?? 1),
  status: showStatus,
  problem: ({ text }) => notice(text, 7000),
};

const steps = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million steps` : `${n.toLocaleString("en")} steps`);

function summary({ training, snapshots }) {
  if (!snapshots.length) {
    return training ? "Training is starting…" : "This ant knows nothing yet. Start training to teach it to walk.";
  }
  const state = training ? "Training now." : "Training is paused.";
  if (!latest) return `${state} First results arrive after a few seconds.`;
  const percent = (share) => `${Math.round(share * 100)}%`;
  return `${state} Reaches ${latest.targets.toFixed(1)} targets per episode. ` +
    `Falls off in ${percent(latest.falls)} of them, flips over in ${percent(latest.flips)}.`;
}

function showStatus(next) {
  status = next;
  const { run, runs, training, snapshots, shown, pinned, speed, ants, settings } = next;
  const names = [...new Set([run, ...runs])];
  if (names.join() !== [...$("runs").options].map((o) => o.value).join()) {
    $("runs").replaceChildren(...names.map((name) => new Option(name, name)));
  }
  $("runs").value = run;
  setText("summary", summary(next));
  setText("train", training ? "Pause training" : snapshots.length ? "Resume training" : "Start training");
  $("train").disabled = false;
  document.querySelectorAll("[data-speed]").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.speed === speed));
  document.querySelectorAll("[data-ants]").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.ants === ants));
  const who = ants > 1 ? `${ants} ants` : "the ant";
  panel.update(settings);

  const end = Math.max(snapshots.at(-1) ?? 0, latest?.step ?? 0, 1);
  curve.setEnd(end);
  const scrub = $("scrub");
  scrub.max = end;
  scrub.disabled = snapshots.length < 2;
  if (!scrubbing) scrub.value = pinned ? shown : end;
  setText("watching", shown === null ? "No training yet"
    : shown === 0 ? `Watching ${who} before any training`
    : pinned ? `Watching ${who} after ${steps(shown)}`
    : training ? `Live: ${who} at ${shown.toLocaleString("en")} steps`
    : `Watching ${who} after ${steps(shown)}`);
  $("newest").hidden = !pinned;
}

function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text; // keeps screen readers quiet
}

let noticeTimer;
function notice(text, duration) {
  clearTimeout(noticeTimer);
  $("notice").textContent = text;
  $("notice").hidden = false;
  if (duration) noticeTimer = setTimeout(() => { $("notice").hidden = true; }, duration);
}

let lost = false;
function connect() {
  socket = new WebSocket(`ws://${location.host}/ws`);
  socket.onopen = () => { if (lost) $("notice").hidden = true; lost = false; };
  socket.onmessage = ({ data }) => { const message = JSON.parse(data); handlers[message.type](message); };
  socket.onclose = () => {
    lost = true;
    notice("The app has stopped. Start it again in the terminal: uv run app.py");
    setTimeout(connect, 1500);
  };
}

// Controls

$("train").addEventListener("click", () => {
  $("train").disabled = true; // until the next status, to avoid a double start
  send({ type: status.training ? "pause" : "train" });
});
$("push").addEventListener("click", () => send({ type: "push" }));
$("restart").addEventListener("click", () => send({ type: "restart" }));
const showFollow = () => $("follow").setAttribute("aria-pressed", view.follow);
$("follow").addEventListener("click", () => { view.setFollow(!view.follow); view.reframe(); showFollow(); });
document.querySelectorAll("[data-ants]").forEach((button) =>
  button.addEventListener("click", () => send({ type: "ants", count: +button.dataset.ants })));
document.querySelectorAll("[data-speed]").forEach((button) =>
  button.addEventListener("click", () => send({ type: "speed", value: +button.dataset.speed })));

let scrubbing = false;
const nearest = (step) => status.snapshots.reduce((a, b) => (Math.abs(b - step) < Math.abs(a - step) ? b : a));
$("scrub").addEventListener("input", () => {
  scrubbing = true;
  const step = nearest($("scrub").valueAsNumber);
  setText("watching", step ? `Watch the ant after ${steps(step)}` : "Watch the untrained ant");
});
$("scrub").addEventListener("change", () => {
  scrubbing = false;
  send({ type: "watch", step: nearest($("scrub").valueAsNumber) });
});
$("scrub").addEventListener("keydown", (event) => {
  const move = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
  if (!move) return;
  event.preventDefault(); // one snapshot at a time, not one training step
  // From the live network, going back means the newest snapshot.
  const index = (status.pinned ? status.snapshots.indexOf(status.shown) : status.snapshots.length) + move;
  if (status.snapshots[index] !== undefined) send({ type: "watch", step: status.snapshots[index] });
});
$("newest").addEventListener("click", () => send({ type: "watch", step: null }));

$("runs").addEventListener("change", () => send({ type: "open_run", name: $("runs").value }));
$("new-run").addEventListener("click", () => { $("run-name").value = ""; $("run-dialog").showModal(); });
$("run-cancel").addEventListener("click", () => $("run-dialog").close());
$("run-dialog").addEventListener("close", () => {
  if ($("run-dialog").returnValue === "create") send({ type: "new_run", name: $("run-name").value });
  $("run-dialog").returnValue = "";
});

function showPanel(open) {
  $("panel").hidden = !open;
  $("panel-toggle").setAttribute("aria-expanded", open);
  $("panel-toggle").textContent = open ? "Hide settings" : "Show settings";
  layout();
}
const layout = () => view.setInset(
  $("panel").hidden || innerWidth <= 760 ? 0 : $("panel").offsetWidth,
  document.querySelector(".timeline").offsetHeight);
$("panel-toggle").addEventListener("click", () => showPanel($("panel").hidden));
addEventListener("resize", layout);

showPanel(innerWidth > 760);
connect();
