// The settings panel, built from the list the server sends.
const NOTES = {
  "Rewards": "What the ant is paid for. Changes apply to training within seconds.",
  "Learning": "For experiments. The defaults suit most brains.",
  "Body and world": "The ant must relearn how to walk after a change here.",
};

const show = (value) => (Math.abs(value) < 0.01 && value !== 0 ? value.toExponential(1) : String(+value.toFixed(3)));

export class Panel {
  constructor(root, onChange, onCount) {
    this.root = root;
    this.onChange = onChange;
    this.onCount = onCount; // told how many settings differ from their default
    this.rows = {};
  }

  build(controls) {
    this.root.replaceChildren();
    this.rows = {};
    const groups = {};
    for (const [name, control] of Object.entries(controls)) {
      const { group } = control;
      groups[group] ??= this.#group(group, Object.keys(groups).length === 0);
      groups[group].append(this.#row(name, control));
    }
  }

  #group(name, open) {
    const details = Object.assign(document.createElement("details"), { open });
    details.append(Object.assign(document.createElement("summary"), { textContent: name }));
    if (NOTES[name]) {
      details.append(Object.assign(document.createElement("p"), { className: "note", textContent: NOTES[name] }));
    }
    this.root.append(details);
    return details;
  }

  #row(name, control) {
    const row = document.createElement("div");
    row.className = "setting";
    const id = `setting-${name}`;
    const label = Object.assign(document.createElement("label"), { htmlFor: id, textContent: control.label });
    const output = Object.assign(document.createElement("output"), { htmlFor: id });
    const input = Object.assign(document.createElement("input"), {
      id, type: "range", min: control.low, max: control.high, step: control.step,
    });
    const help = Object.assign(document.createElement("small"), { id: `${id}-help`, textContent: control.help });
    input.setAttribute("aria-describedby", help.id);
    const reset = Object.assign(document.createElement("button"), {
      className: "link", textContent: "Reset", title: `Back to ${show(control.default)}`,
    });
    reset.setAttribute("aria-label", `Reset ${control.label}`);
    row.append(label, output, input, help, reset);

    const entry = { row, input, output, reset, control };
    input.addEventListener("input", () => { entry.editing = true; this.#display(entry, input.valueAsNumber); });
    input.addEventListener("change", () => { entry.editing = false; this.onChange({ [name]: input.valueAsNumber }); });
    reset.addEventListener("click", () => { input.focus(); this.onChange({ [name]: control.default }); });
    this.rows[name] = entry;
    return row;
  }

  resetAll() {
    const changed = Object.entries(this.rows).filter(([, { row }]) => row.classList.contains("changed"));
    this.onChange(Object.fromEntries(changed.map(([name, { control }]) => [name, control.default])));
  }

  #display({ row, output, reset, control }, value) {
    output.textContent = show(value);
    const changed = Math.abs(value - control.default) > control.step / 2;
    row.classList.toggle("changed", changed);
    reset.hidden = !changed;
  }

  update(values) {
    for (const [name, value] of Object.entries(values)) {
      const entry = this.rows[name];
      if (!entry || entry.editing) continue; // never move a slider under the pointer
      entry.input.value = value;
      this.#display(entry, value);
    }
    this.onCount(Object.values(this.rows).filter(({ row }) => row.classList.contains("changed")).length);
  }
}
