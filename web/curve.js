// The learning curve along the bottom: targets reached per episode, by training step.
const css = getComputedStyle(document.documentElement);

export class Curve {
  constructor(canvas) {
    this.canvas = canvas;
    this.rows = [];
    this.end = 1;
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

  get best() { return Math.max(0, ...this.rows.map((r) => r.targets)); }

  draw() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const ratio = devicePixelRatio;
    this.canvas.width = w * ratio;
    this.canvas.height = h * ratio;
    const c = this.canvas.getContext("2d");
    c.scale(ratio, ratio);
    if (!this.rows.length) return;
    // Matches the centre of the 4px slider thumb at both ends.
    const x = (step) => 2 + Math.min(step / this.end, 1) * (w - 4);
    const top = Math.max(this.best, 0.5); // early noise should not fill the whole height
    const y = (targets) => h - 3 - targets / top * (h - 12);
    c.beginPath();
    c.moveTo(x(this.rows[0].step), h);
    for (const row of this.rows) c.lineTo(x(row.step), y(row.targets));
    c.lineTo(x(this.rows.at(-1).step), h);
    c.closePath();
    c.fillStyle = css.getPropertyValue("--abyss");
    c.fill();
    c.beginPath();
    for (const row of this.rows) c.lineTo(x(row.step), y(row.targets));
    c.strokeStyle = css.getPropertyValue("--haze");
    c.lineWidth = 2;
    c.stroke();
  }
}
