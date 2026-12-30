// The canvas below the globe's interactive SVG. Both layers project
// points with the same orientation, centre and radius.
import { HUES, type Wash } from "../viz/scene.js";
import { rotate, type Quat, type Vec3 } from "../viz/sphere.js";

/** The drawing's own units: a square, the ball in its middle. */
export const SIZE = 420;
export const C = SIZE / 2;
export const R = 160;
/** The side of the territories' picture, in its own pixels: it is drawn small and smoothed up. */
const WASH = 240;

type Rgb = [number, number, number];

/** A colour written as `#rgb` or `#rrggbb`, as numbers; mid grey for anything else. */
export function rgbOf(text: string): Rgb {
  const t = text.trim();
  const long = /^#([0-9a-f]{6})$/i.exec(t);
  if (long) return [0, 2, 4].map((i) => parseInt(long[1].slice(i, i + 2), 16)) as Rgb;
  const short = /^#([0-9a-f]{3})$/i.exec(t);
  if (short) return [0, 1, 2].map((i) => parseInt(short[1][i] + short[1][i], 16)) as Rgb;
  return [128, 128, 128];
}

/** Where a point of the globe is on the page, and whether it is on the near side. */
export function projectPoint(view: Quat, p: Vec3): { x: number; y: number; z: number } {
  const v = rotate(view, p);
  return { x: C + R * v[0], y: C - R * v[1], z: v[2] };
}

interface Palette {
  hues: Rgb[];
  none: Rgb;
  ink: Rgb;
  panel: Rgb;
  dark: boolean;
}

/** The territories as a small picture: each place takes each site's colour in its share. */
function territories(wash: HTMLCanvasElement, view: Quat, w: Wash, c: Palette): void {
  const ctx = wash.getContext("2d");
  if (!ctx) return;
  const image = ctx.createImageData(WASH, WASH);
  const sites = w.sites.map((site) => ({ at: rotate(view, site.at), rgb: site.hue < 0 ? c.none : c.hues[site.hue % HUES] }));
  const cos = new Array<number>(sites.length);
  const alpha = 255 * w.opacity;
  // The colour has run out `reach` radians from each site, with a soft front.
  const [reach, front] = [w.spread * 3.6, 0.42];
  const pool = w.pool ?? 0;
  for (let j = 0; j < WASH; j++) {
    const y = 1 - ((j + 0.5) / WASH) * 2;
    for (let i = 0; i < WASH; i++) {
      const x = ((i + 0.5) / WASH) * 2 - 1;
      const r2 = x * x + y * y;
      if (r2 > 1) continue;
      const z = Math.sqrt(1 - r2);
      let [top, second] = [-2, -2];
      for (let k = 0; k < sites.length; k++) {
        const at = sites[k].at;
        const v = x * at[0] + y * at[1] + z * at[2];
        cos[k] = v;
        if (v > top) [top, second] = [v, top];
        else if (v > second) second = v;
      }
      let [r, g, b, sum] = [0, 0, 0, 0];
      for (let k = 0; k < sites.length; k++) {
        const share = Math.exp(w.sharp * (cos[k] - top));
        sum += share;
        r += share * sites[k].rgb[0];
        g += share * sites[k].rgb[1];
        b += share * sites[k].rgb[2];
      }
      // The border itself, where two sites are equally near, is a pale seam: no setting moves it. Pools have no border.
      const seam = sites.length > 1 && !pool ? Math.max(0, 1 - (top - second) / 0.014) : 0;
      const pale = c.dark ? 30 : 255;
      const at = (j * WASH + i) * 4;
      image.data[at] = (r / sum) * (1 - seam * 0.6) + pale * seam * 0.6;
      image.data[at + 1] = (g / sum) * (1 - seam * 0.6) + pale * seam * 0.6;
      image.data[at + 2] = (b / sum) * (1 - seam * 0.6) + pale * seam * 0.6;
      const far = Math.acos(Math.min(1, top));
      const lit = pool ? Math.exp(-(far * far) / (pool * pool)) : 1;
      image.data[at + 3] = lit * (w.spread >= 1 ? alpha : alpha * Math.min(1, Math.max(0, (reach - far) / front)));
    }
  }
  ctx.putImageData(image, 0, 0);
}

/** Keep the theme listener only while the globe has a place on the page.
 * Run can replace a whole figure without closing its lesson. */
export function globeSurface(root: HTMLElement, canvas: HTMLCanvasElement, redraw: () => void): (view: Quat, layer: Wash) => void {
  const wash = document.createElement("canvas");
  wash.width = wash.height = WASH;

  let palette: Palette | null = null;
  const colours = (): Palette => {
    if (palette) return palette;
    const css = getComputedStyle(root);
    const read = (name: string): Rgb => rgbOf(css.getPropertyValue(name));
    const page = read("--page");
    const made = {
      hues: Array.from({ length: HUES }, (_, i) => read(`--hue-${i}`)),
      none: read("--hue-none"),
      ink: read("--ink"),
      panel: read("--panel"),
      dark: page[0] + page[1] + page[2] < 384,
    };
    // Off the page the stylesheet's colours are not there to read yet, so nothing is kept.
    if (root.isConnected) palette = made;
    return made;
  };

  const scheme = matchMedia("(prefers-color-scheme: dark)");
  const recolour = (): void => {
    palette = null;
    if (root.isConnected) redraw();
  };
  let fitted = false;
  new ResizeObserver(() => {
    const side = Math.round(root.clientWidth * Math.min(2, devicePixelRatio || 1));
    if (!side) {
      scheme.removeEventListener("change", recolour);
      fitted = false;
      palette = null;
      return;
    }
    if (fitted && canvas.width === side) return;
    if (!fitted) scheme.addEventListener("change", recolour);
    fitted = true;
    canvas.width = canvas.height = side;
    redraw();
  }).observe(root);

  return (view, layer) => {
    const ctx = canvas.getContext("2d");
    if (!ctx || !canvas.width) return;
    const c = colours();
    const rgba = (rgb: Rgb, a: number): string => `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a})`;
    const unit = canvas.width / SIZE;
    ctx.setTransform(unit, 0, 0, unit, 0, 0);
    ctx.clearRect(0, 0, SIZE, SIZE);
    // The shadow the ball stands on.
    ctx.save();
    ctx.translate(C, C + R + 18);
    ctx.scale(1, 0.1);
    const shade = ctx.createRadialGradient(0, 0, 0, 0, 0, R * 0.95);
    shade.addColorStop(0, `rgba(0, 0, 0, ${c.dark ? 0.5 : 0.22})`);
    shade.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = shade;
    ctx.beginPath();
    ctx.arc(0, 0, R * 0.95, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    // A thin glow round the ball.
    const glow = ctx.createRadialGradient(C, C, R - 2, C, C, R + 16);
    glow.addColorStop(0, rgba(c.hues[4], c.dark ? 0.32 : 0.3));
    glow.addColorStop(1, rgba(c.hues[4], 0));
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(C, C, R + 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.save();
    ctx.beginPath();
    ctx.arc(C, C, R, 0, Math.PI * 2);
    ctx.clip();
    const sky = 0.08;
    ctx.fillStyle = rgba([0, 1, 2].map((i) => Math.round(c.panel[i] * (1 - sky) + c.hues[4][i] * sky)) as Rgb, 1);
    ctx.fillRect(C - R, C - R, 2 * R, 2 * R);
    if (layer.opacity > 0.004 && layer.sites.length) {
      territories(wash, view, layer, c);
      ctx.globalAlpha = c.dark ? 0.62 : 0.5;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(wash, C - R, C - R, 2 * R, 2 * R);
      ctx.globalAlpha = 1;
    }
    // The grid: lines every 30 degrees, on the near side.
    ctx.strokeStyle = rgba(c.ink, c.dark ? 0.13 : 0.1);
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    const line = (at: (t: number) => Vec3): void => {
      let down = false;
      for (let i = 0; i <= 72; i++) {
        const p = projectPoint(view, at((i / 72) * Math.PI * 2));
        if (p.z < 0) down = false;
        else if (down) ctx.lineTo(p.x, p.y);
        else {
          ctx.moveTo(p.x, p.y);
          down = true;
        }
      }
    };
    for (let lat = -60; lat <= 60; lat += 30) {
      const [h, w] = [Math.sin((lat * Math.PI) / 180), Math.cos((lat * Math.PI) / 180)];
      line((t) => [w * Math.cos(t), h, w * Math.sin(t)]);
    }
    for (let lon = 0; lon < 180; lon += 30) {
      const [cx, sx] = [Math.cos((lon * Math.PI) / 180), Math.sin((lon * Math.PI) / 180)];
      line((t) => [Math.cos(t) * cx, Math.sin(t), Math.cos(t) * sx]);
    }
    ctx.stroke();
    // Light from the upper left, and a darker edge: a ball, not a disc.
    const light = ctx.createRadialGradient(C - R * 0.42, C - R * 0.46, R * 0.04, C - R * 0.1, C - R * 0.1, R * 1.12);
    light.addColorStop(0, `rgba(255, 255, 255, ${c.dark ? 0.26 : 0.7})`);
    light.addColorStop(0.32, `rgba(255, 255, 255, ${c.dark ? 0.05 : 0.14})`);
    light.addColorStop(0.72, "rgba(0, 0, 0, 0)");
    light.addColorStop(1, `rgba(0, 0, 0, ${c.dark ? 0.5 : 0.2})`);
    ctx.fillStyle = light;
    ctx.fillRect(C - R, C - R, 2 * R, 2 * R);
    ctx.restore();
    ctx.strokeStyle = rgba(c.ink, c.dark ? 0.35 : 0.28);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(C, C, R, 0, Math.PI * 2);
    ctx.stroke();
  };
}
