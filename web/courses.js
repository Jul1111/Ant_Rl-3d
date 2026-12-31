// The course picker: a plan of each course, and how the brain scored there.
import { paint } from "./palette.js";

const SVG = "http://www.w3.org/2000/svg";

function plan({ half, pillars, pillarRadius, slabs }, name) {
  const reach = Math.max(...half) + 0.5;
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `${-reach} ${-reach} ${reach * 2} ${reach * 2}`);
  svg.setAttribute("aria-hidden", "true");
  const draw = (tag, attributes) => {
    const shape = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) shape.setAttribute(key, value);
    svg.append(shape);
  };
  draw("rect", { x: -half[0], y: -half[1], width: half[0] * 2, height: half[1] * 2, rx: reach * 0.14,
    fill: paint(name === "ice" ? "ice" : "deck"), stroke: paint("faint"), "stroke-width": reach * 0.09 });
  // Three.js looks along +Y, SVG draws Y downwards.
  for (const [x, y, angle, a, b] of slabs) {
    draw("rect", { x: -a, y: -b, width: a * 2, height: b * 2, fill: paint("block"),
      transform: `translate(${x} ${-y}) rotate(${-angle * 180 / Math.PI})` });
  }
  for (const [x, y] of pillars) draw("circle", { cx: x, cy: -y, r: pillarRadius * 1.4, fill: paint("ink") });
  if (name === "chase") {
    draw("path", { d: "M-4 2 H2 M0 0 L2.4 2 L0 4", fill: "none", stroke: paint("leaf"), "stroke-width": 0.9,
      "stroke-linecap": "round", "stroke-linejoin": "round" });
    draw("circle", { cx: 4.4, cy: 2, r: 1.1, fill: paint("leaf") });
  }
  return svg;
}

const text = (tag, className, content) =>
  Object.assign(document.createElement(tag), { className, textContent: content });

export class CourseList {
  constructor(root, onPick) {
    this.root = root;
    this.onPick = onPick;
    this.rows = {};
  }

  build(courses) {
    this.root.replaceChildren();
    for (const [name, course] of Object.entries(courses)) {
      const button = text("button", "course", "");
      const score = text("span", "score", "");
      button.append(plan(course, name), text("span", "name", course.label), text("small", "", course.help), score);
      button.addEventListener("click", () => this.onPick(name));
      this.root.append(button);
      this.rows[name] = { button, score };
    }
  }

  update(current, scores) {
    for (const [name, { button, score }] of Object.entries(this.rows)) {
      button.setAttribute("aria-pressed", name === current);
      const result = scores[name];
      const shown = result ? result.targets.toFixed(1) : "";
      if (score.dataset.shown === shown) continue;
      score.dataset.shown = shown;
      score.replaceChildren(...(result ? [shown, text("small", "", "targets")] : []));
    }
  }
}
