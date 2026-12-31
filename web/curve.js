// The learning curve along the bottom: targets reached per episode, by training step.
import { paint } from "./palette.js";

const HANDLE = 14; // width of the slider thumb in style.css
const AXIS = 20; // room for the times under the curve

export class Curve {
  constructor(canvas, label) {
    this.canvas = canvas;
    this.label = label; // words for a training step
    this.rows = [];
    this.end = 1;
    this.head = 1; // the moment being watched
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  add(rows, reset) {
    this.rows = reset ? rows : [...this.rows, ...rows];
    this.draw();
  }

  setEnd(step) {
    if (step === this.end) return;
    this.end = step;
    this.draw();
  }

  setHead(step) {
    if (step === this.head) return;
    this.head = step;
    this.draw();
  }

  get best() { return Math.max(0, ...this.rows.map((r) => r.targets)); }

  // Horizontal position of a step, at the centre of the slider thumb.
  #x(step) {
    return HANDLE / 2 + Math.min(step / this.end, 1) * (this.canvas.clientWidth - HANDLE);
  }

  rowAt(x) {
    if (!this.rows.length) return null;
    const away = (row) => Math.abs(this.#x(row.step) - x);
    return this.rows.reduce((a, b) => (away(b) < away(a) ? b : a));
  }

  draw() {
    const { clientWidth: w, clientHeight } = this.canvas;
    const h = clientHeight - AXIS;
    const ratio = devicePixelRatio;
    this.canvas.width = w * ratio;
    this.canvas.height = clientHeight * ratio;
    const c = this.canvas.getContext("2d");
    c.scale(ratio, ratio);
    c.fillStyle = paint("line");
    c.fillRect(0, h, w, 1);
    if (!this.rows.length) return;
    const x = (step) => this.#x(step);
    const top = Math.max(this.best, 0.5); // early noise should not fill the whole height
    const y = (targets) => h - 1 - targets / top * (h - 6);
    const line = new Path2D();
    for (const row of this.rows) line.lineTo(x(row.step), y(row.targets));
    const area = new Path2D(line);
    area.lineTo(x(this.rows.at(-1).step), h);
    area.lineTo(x(this.rows[0].step), h);

    // Strong up to the moment being watched, pale after it.
    const draw = (from, to, fill, stroke) => {
      c.save();
      c.beginPath();
      c.rect(from, 0, to - from, h);
      c.clip();
      c.fillStyle = paint(fill);
      c.fill(area);
      c.strokeStyle = paint(stroke);
      c.lineWidth = 2;
      c.lineJoin = "round";
      c.stroke(line);
      c.restore();
    };
    draw(0, x(this.head), "mint", "leaf");
    draw(x(this.head), w, "mist", "faint");

    c.fillStyle = paint("ink-soft");
    c.font = '12px "Funnel Sans", sans-serif';
    const parts = w < 600 ? 2 : 4;
    for (let i = 0; i <= parts; i++) {
      c.textAlign = i === 0 ? "left" : i === parts ? "right" : "center";
      c.fillText(i ? this.label(this.end * i / parts) : "Start", i === 0 ? 0 : i === parts ? w : x(this.end * i / parts), h + 15);
    }
  }
}
