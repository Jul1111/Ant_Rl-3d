import { CourseList } from "./courses.js";
import { Curve } from "./curve.js";
import { Panel } from "./panel.js";
import { ArenaView } from "./scene.js";

const EVERY = "all"; // trains on every course, a random one for each try
const STEP_SECONDS = 0.05; // simulated time between two decisions of an ant
const $ = (id) => document.getElementById(id);
let socket, status, latest, courses = {};

const send = (message) => {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
};
const view = new ArenaView($("scene"),
  (x, y) => send({ type: "target", x, y }),
  () => followAnt(true));
const panel = new Panel($("settings"), (values) => send({ type: "settings", values }), (changed) => {
  setText("changes", changed ? `${plural(changed, "setting")} changed from the default.` : "Every setting is at its default.");
  $("reset-all").hidden = !changed;
});
const courseList = new CourseList($("course-list"), (name) => send({ type: "course", name }));
const curve = new Curve($("curve"), practice);

// Wording

const plural = (n, one, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
const steps = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million steps` : plural(n, "step"));
const percent = (share) => `${Math.round(share * 100)}%`;
function practice(n) {
  const minutes = n * STEP_SECONDS / 60;
  return minutes < 90 ? plural(Math.round(minutes), "minute") : plural(Math.round(minutes / 60), "hour");
}

const placeName = (course) => (course === EVERY ? "every course" : courses[course]?.label.toLowerCase());
const hasTrained = (snapshots) => (snapshots.at(-1) ?? 0) > 0;

function lesson({ trainedOn, training, snapshots, parent, parentStep }) {
  const place = placeName(trainedOn);
  const age = parentStep ? ` after ${practice(parentStep)}` : "";
  const origin = parent ? `, from a copy of ${parent}${age}` : "";
  if (training) return `Training on ${place}${origin}`;
  return `${hasTrained(snapshots) ? "Trained" : "Will train"} on ${place}${origin}`;
}

function showResults({ training, snapshots }) {
  $("results").hidden = !latest;
  $("summary").hidden = !!latest;
  if (latest) {
    setText("result-targets", latest.targets.toFixed(1));
    setText("result-flips", percent(latest.flips));
    setText("result-falls", percent(latest.falls));
  } else {
    setText("summary", training ? "The first results arrive in a few seconds."
      : snapshots.length ? "Ready to train." : "None yet. They appear here once training starts.");
  }
}

// Shown over the stage until there is something to watch.
function showWelcome({ shown, training, run, snapshots }) {
  $("welcome").hidden = shown !== null || snapshots.length > 0; // a trained brain takes a moment to load
  $("welcome-train").hidden = training;
  setText("welcome-title", training ? "Training has started" : `Teach ${run} to walk`);
  setText("welcome-text", training ? "The ants start moving in a few seconds, clumsily at first."
    : "This brain knows nothing yet. Start training and watch it improve. You can pause whenever you like.");
}

function watching({ shown, pinned, training, ants }) {
  if (shown === null) return "Nothing to watch yet";
  const who = ants > 1 ? `${ants} ants` : "the ant";
  if (shown === 0) return `Watching ${who} before training`;
  return `${training && !pinned ? "Live" : "Watching"}: ${who} after ${practice(shown)} of practice (${steps(shown)})`;
}

function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text; // keeps screen readers quiet
}

// Messages from the server

const handlers = {
  controls: (message) => {
    courses = message.courses;
    panel.build(message.controls);
    courseList.build(courses);
    $("run-course").replaceChildren(
      ...Object.entries(courses).map(([name, { label }]) => new Option(label, name)),
      new Option("Every course, a random one each try", EVERY));
  },
  world: (world) => { view.setWorld(world); showFollow(); },
  metrics: ({ rows, reset }) => {
    curve.add(rows, reset);
    latest = curve.rows.at(-1);
    setText("curve-label", latest ? `Targets per try, best ${curve.best.toFixed(1)}. Drag to go back in time` : "");
  },
  frame: (frame) => view.addFrame(frame, status?.speed ?? 1),
  status: showStatus,
  problem: ({ text }) => notice(text, 7000),
};

function showStatus(next) {
  status = next;
  const { run, runs, training, snapshots, shown, pinned, speed, ants, settings } = next;
  const names = [...new Set([run, ...runs])].sort();
  if (names.join() !== [...$("runs").options].map((o) => o.value).join()) {
    $("runs").replaceChildren(...names.map((name) => new Option(name, name)));
  }
  $("runs").value = run;
  setText("lesson", lesson(next));
  $("lesson").title = lesson(next); // the bar may cut it short
  showResults(next);
  showWelcome(next);
  setText("train", training ? "Pause training" : hasTrained(snapshots) ? "Resume training" : "Start training");
  $("train").disabled = false;
  press("[data-speed]", (b) => +b.dataset.speed === speed);
  press("[data-ants]", (b) => +b.dataset.ants === ants);
  panel.update(settings);
  showCourses(next);
  showDelete(next);

  const end = Math.max(snapshots.at(-1) ?? 0, latest?.step ?? 0, 1);
  curve.setEnd(end);
  const scrub = $("scrub");
  scrub.max = end;
  scrub.disabled = snapshots.length < 2;
  if (!scrubbing) {
    scrub.value = pinned ? shown : end;
    curve.setHead(scrub.valueAsNumber);
    setText("watching", watching(next));
  }
  setText("newest", training ? "Back to live" : "Back to newest");
  $("newest").hidden = !pinned;
}

function showDelete({ run, saved, training, testing }) {
  $("delete-run").hidden = !saved;
  $("delete-run").disabled = training || testing;
  $("delete-run").title = training ? "Pause training first" : testing ? "Wait for the test to finish" : `Delete ${run}`;
}

function showCourses({ course, trainedOn, run, scores, testing, tally, snapshots, shown, pinned }) {
  courseList.update(course, scores);
  const away = course !== trainedOn && trainedOn !== EVERY && snapshots.length > 0;
  $("elsewhere").hidden = !away;
  if (away) {
    setText("elsewhere-text", `${run} learned on ${placeName(trainedOn)}, not here. ` +
      `A copy of it, ${moment({ pinned, shown })}, can learn this course. The original will not change.`);
  }
  $("test").disabled = testing || !snapshots.length;
  setText("test", testing ? "Testing…" : pinned ? "Test this moment on every course" : "Test on every course");
  const tested = Object.values(scores)[0];
  setText("test-note", testing ? "Takes about half a minute. Scores appear as they come in."
    : tested ? `Average targets over 16 tries, tested after ${practice(tested.step)} of practice.`
    : "Gives this brain a score on each course.");
  $("tally").hidden = !shown;
  if (shown) {
    setText("tally", `On screen so far: ${plural(tally.targets, "target")}, ` +
      `${plural(tally.falls, "fall")}, ${plural(tally.flips, "flip")}`);
  }
}

const press = (selector, isOn) =>
  document.querySelectorAll(selector).forEach((b) => b.setAttribute("aria-pressed", isOn(b)));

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
  // After a restart the server may be a newer version than this page.
  socket.onopen = () => { if (lost) location.reload(); };
  socket.onmessage = ({ data }) => { const message = JSON.parse(data); handlers[message.type](message); };
  socket.onclose = () => {
    lost = true;
    notice("The app has stopped. Start it again in the terminal: uv run app.py");
    setTimeout(connect, 1500);
  };
}

// Brain

for (const id of ["train", "welcome-train"]) $(id).addEventListener("click", () => {
  $("train").disabled = true; // until the next status, to avoid a double start
  send({ type: status.training ? "pause" : "train" });
});
$("runs").addEventListener("change", () => send({ type: "open_run", name: $("runs").value }));

// Tests and copies use the moment picked on the curve.
const moment = ({ pinned, shown }) => (pinned ? `after ${practice(shown)} of practice` : "as it is now");
let copyStep = null;

function askForBrain(parent, course) {
  copyStep = status.pinned ? status.shown : null;
  const starts = [new Option("Knowing nothing", "")];
  if (status.snapshots.length) starts.push(new Option(`As a copy of ${status.run}, ${moment(status)}`, status.run));
  $("run-parent").replaceChildren(...starts);
  $("run-parent").value = parent;
  $("run-course").value = course;
  $("run-name").value = parent ? `${parent}-${course}`.slice(0, 40) : "";
  $("run-dialog").showModal();
  $("run-name").select();
}
$("new-run").addEventListener("click", () => askForBrain("", "open"));
$("copy-here").addEventListener("click", () => askForBrain(status.run, status.course));
$("run-cancel").addEventListener("click", () => $("run-dialog").close());
$("run-dialog").addEventListener("close", () => {
  if ($("run-dialog").returnValue === "create") {
    send({ type: "new_run", name: $("run-name").value, course: $("run-course").value, parent: $("run-parent").value || null, step: copyStep });
  }
  $("run-dialog").returnValue = "";
});

let doomed = null; // the brain named in the dialog, whatever is opened meanwhile
$("delete-run").addEventListener("click", () => {
  doomed = status.run;
  const trained = status.snapshots.at(-1) ?? 0;
  setText("delete-title", `Delete ${doomed}?`);
  setText("delete-text", (trained ? `Its ${practice(trained)} of practice, settings and scores will be lost. ` : "It has not been trained yet. ") +
    "Copies made from it are kept. This cannot be undone.");
  $("delete-dialog").returnValue = "";
  $("delete-dialog").showModal();
});
$("delete-dialog").addEventListener("close", () => {
  if ($("delete-dialog").returnValue === "delete") send({ type: "delete_run", name: doomed });
});

// View

$("test").addEventListener("click", () => { $("test").disabled = true; send({ type: "test" }); });
$("push").addEventListener("click", () => send({ type: "push" }));
$("restart").addEventListener("click", () => send({ type: "restart" }));
const showFollow = () => $("follow").setAttribute("aria-pressed", view.follow);
function followAnt(on) {
  view.setFollow(on);
  view.reframe();
  showFollow();
}
$("follow").addEventListener("click", () => followAnt(!view.follow));
document.querySelectorAll("[data-ants]").forEach((button) =>
  button.addEventListener("click", () => send({ type: "ants", count: +button.dataset.ants })));
document.querySelectorAll("[data-speed]").forEach((button) =>
  button.addEventListener("click", () => send({ type: "speed", value: +button.dataset.speed })));

// Timeline

let scrubbing = false;
const nearest = (step) => status.snapshots.reduce((a, b) => (Math.abs(b - step) < Math.abs(a - step) ? b : a));
$("scrub").addEventListener("input", () => {
  scrubbing = true;
  curve.setHead($("scrub").valueAsNumber);
  const step = nearest($("scrub").valueAsNumber);
  setText("watching", step ? `Go to ${practice(step)} of practice (${steps(step)})` : "Go to before training");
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

// The value under the pointer
$("scrub").addEventListener("pointermove", ({ offsetX }) => {
  const row = curve.rowAt(offsetX);
  $("curve-tip").hidden = !row;
  if (!row) return;
  setText("curve-tip", `${plural(+row.targets.toFixed(1), "target")} after ${practice(row.step)}`);
  const half = $("curve-tip").offsetWidth / 2;
  $("curve-tip").style.left = `${Math.min(Math.max(offsetX, half), $("scrub").offsetWidth - half)}px`;
});
$("scrub").addEventListener("pointerleave", () => { $("curve-tip").hidden = true; });
$("newest").addEventListener("click", () => send({ type: "watch", step: null }));

// Panel

const TABS = { courses: "courses", settings: "settings-tab" }; // tab: its content
function showTab(name) {
  for (const [tab, content] of Object.entries(TABS)) {
    $(content).hidden = tab !== name;
    $(`tab-${tab}`).setAttribute("aria-selected", tab === name);
    $(`tab-${tab}`).tabIndex = tab === name ? 0 : -1;
  }
  // Back to the top of the new tab, without moving the brain if it is in view.
  const top = $(TABS[name]).offsetTop - document.querySelector(".tabs").offsetHeight;
  if ($("side").scrollTop > top) $("side").scrollTop = top;
}
for (const tab of Object.keys(TABS)) {
  $(`tab-${tab}`).addEventListener("click", () => showTab(tab));
  $(`tab-${tab}`).addEventListener("keydown", ({ key }) => {
    if (key !== "ArrowLeft" && key !== "ArrowRight") return;
    const other = Object.keys(TABS).find((name) => name !== tab);
    showTab(other);
    $(`tab-${other}`).focus();
  });
}

function showPanel(open) {
  $("side").hidden = !open;
  document.body.classList.toggle("wide", !open);
  $("panel-toggle").setAttribute("aria-expanded", open);
  $("panel-toggle").title = open ? "Hide the side panel" : "Show the side panel";
}
$("panel-toggle").addEventListener("click", () => showPanel($("side").hidden));
$("reset-all").addEventListener("click", () => { panel.resetAll(); $("tab-settings").focus(); });

// Help and shortcuts

$("help").addEventListener("click", () => $("help-dialog").showModal());
const SHORTCUTS = { f: "follow", p: "push", r: "restart" };
addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
  if (event.target.closest?.("select, dialog, input:not([type=range])")) return;
  $(SHORTCUTS[event.key.toLowerCase()])?.click();
});

connect();
