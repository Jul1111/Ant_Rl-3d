// The colours live in style.css. The 3D scene and the drawings read them from there.
const css = getComputedStyle(document.documentElement);
export const paint = (name) => css.getPropertyValue(`--${name}`).trim();
