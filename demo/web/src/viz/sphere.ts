// The geometry of the globe the centroid figures draw on, kept apart
// from the drawing so it is tested with no page: the three directions a
// globe keeps of a model's many, where a vector lands on it, turning it
// to face the reader, and the shortest path over its surface.
//
// A vector of length 1 is a point on a sphere, in as many dimensions as
// the model has. A page can draw three. `frame` picks the three, and
// `place` says where a vector lands when the rest are dropped.

export type Vec3 = [number, number, number];
/** A rotation as a unit quaternion: x, y, z, w. */
export type Quat = [number, number, number, number];

export function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

/** `a` at length 1; a vector too short to have a direction becomes `or`. */
export function unit3(a: Vec3, or: Vec3 = [0, 0, 1]): Vec3 {
  const n = Math.hypot(a[0], a[1], a[2]);
  return n > 1e-12 && Number.isFinite(n) ? [a[0] / n, a[1] / n, a[2] / n] : or;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * The eigenvalues and eigenvectors of the symmetric matrix `m`, largest
 * eigenvalue first, by Jacobi rotations. `vectors[i]` belongs to
 * `values[i]`. Each eigenvector's sign is fixed so its largest
 * component is positive: the same matrix always gives the same answer.
 */
export function eigen(m: number[][]): { values: number[]; vectors: number[][] } {
  const n = m.length;
  const a = m.map((row) => row.slice());
  const v: number[][] = a.map((_, i) => a.map((_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 64; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const [akp, akq] = [a[k][p], a[k][q]];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const [apk, aqk] = [a[p][k], a[q][k]];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const [vkp, vkq] = [v[k][p], v[k][q]];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = a.map((_, i) => i).sort((i, j) => a[j][j] - a[i][i] || i - j);
  return {
    values: order.map((i) => a[i][i]),
    vectors: order.map((i) => {
      const col = v.map((row) => row[i]);
      let big = 0;
      for (let k = 1; k < n; k++) if (Math.abs(col[k]) > Math.abs(col[big]) + 1e-12) big = k;
      return col[big] < 0 ? col.map((x) => -x) : col;
    }),
  };
}

/** How many rows a frame is worked out from: the Gram matrix of more would hold the page up. */
export const FRAME_ROWS = 256;

/**
 * Up to `want` directions of length 1, at right angles to each other,
 * that keep the most of `rows`: the main directions of the rows as they
 * stand, not moved to their middle, since a direction on a sphere is
 * measured from its centre. A direction that carries nothing is left
 * out, so fewer than `want` may come back.
 */
export function directions(rows: number[][], want: number): number[][] {
  const used = rows.slice(0, FRAME_ROWS);
  if (!used.length || want < 1) return [];
  const gram = used.map((a) => used.map((b) => dot(a, b)));
  const { values, vectors } = eigen(gram);
  const out: number[][] = [];
  for (let i = 0; i < values.length && out.length < want; i++) {
    if (!(values[i] > 1e-9 * Math.max(values[0], 1e-300))) break;
    const dir = new Array<number>(used[0].length).fill(0);
    for (let r = 0; r < used.length; r++) for (let d = 0; d < dir.length; d++) dir[d] += vectors[i][r] * used[r][d];
    const norm = Math.sqrt(values[i]);
    out.push(dir.map((x) => x / norm));
  }
  return out;
}

/** `rows` with what lies along each of `dirs` taken away. */
function residual(rows: number[][], dirs: number[][]): number[][] {
  return rows.map((row) => {
    const left = row.slice();
    for (const dir of dirs) {
      const along = dot(row, dir);
      for (let d = 0; d < left.length; d++) left[d] -= along * dir[d];
    }
    return left;
  });
}

/** The three directions a globe keeps, and whether they hold every anchor whole. */
export interface Frame {
  /** Up to three directions of length 1, at right angles. */
  axes: number[][];
  /**
   * Whether every anchor lies in the three directions. Then the anchor
   * nearest a vector by cosine is also the nearest to where the vector
   * lands on the globe: the picture's territories are the true ones.
   */
  exact: boolean;
}

/**
 * The globe for `anchors` (centroids, say) among `rows`: the main
 * directions of the anchors, and when they span fewer than three, the
 * main directions of what is left of the rows. Three anchors or fewer
 * fit whole; four or more do not, and the frame says so.
 */
export function frame(anchors: number[][], rows: number[][]): Frame {
  const axes = directions(anchors, 3);
  const left = residual(anchors, axes);
  const exact = left.every((r) => dot(r, r) < 1e-9);
  if (axes.length < 3) axes.push(...directions(residual(rows, axes), 3 - axes.length));
  return { axes, exact };
}

/** Where `v` lands on the globe of `axes`, and how much of it the globe keeps. */
export interface Placed {
  /** The direction on the globe: what `v` is along the three axes, at length 1. */
  at: Vec3;
  /** The length of that part, of `v`'s own: 1 when the globe keeps all of `v`, near 0 when `v` points almost wholly elsewhere. */
  kept: number;
}

export function place(v: number[], axes: number[][]): Placed {
  const p: Vec3 = [axes[0] ? dot(v, axes[0]) : 0, axes[1] ? dot(v, axes[1]) : 0, axes[2] ? dot(v, axes[2]) : 0];
  const own = Math.sqrt(dot(v, v));
  const kept = own > 0 ? Math.hypot(p[0], p[1], p[2]) / own : 0;
  return { at: unit3(p), kept };
}

export function qmul(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

function qunit(q: Quat): Quat {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

/** The rotation by `angle` radians about `axis`. */
export function turn(axis: Vec3, angle: number): Quat {
  const a = unit3(axis);
  const s = Math.sin(angle / 2);
  return [a[0] * s, a[1] * s, a[2] * s, Math.cos(angle / 2)];
}

/** `v` turned by `q`. */
export function rotate(q: Quat, v: Vec3): Vec3 {
  const u: Vec3 = [q[0], q[1], q[2]];
  const t = scale3(cross(u, v), 2);
  return add3(add3(v, scale3(t, q[3])), cross(u, t));
}

/**
 * The rotation that brings `face` to point at the reader (+z) with `up`
 * as near the top of the page (+y) as it can be. With an `up` along
 * `face`, any upright will do and one is chosen.
 */
export function facing(face: Vec3, up: Vec3): Quat {
  const f = unit3(face);
  let r = cross(up, f);
  if (Math.hypot(r[0], r[1], r[2]) < 1e-6) r = cross(Math.abs(f[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], f);
  r = unit3(r);
  const u = cross(f, r);
  // The rotation matrix with rows r, u, f, as a quaternion.
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = [r[0], r[1], r[2], u[0], u[1], u[2], f[0], f[1], f[2]];
  const trace = m00 + m11 + m22;
  let q: Quat;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    q = [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4];
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    q = [s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    q = [(m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s];
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    q = [(m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s];
  }
  return qunit(q);
}

/** The rotation a share `t` of the way from `a` to `b`, the short way round. */
export function qslerp(a: Quat, b: Quat, t: number): Quat {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const to: Quat = d < 0 ? [-b[0], -b[1], -b[2], -b[3]] : b;
  d = Math.abs(d);
  if (d > 0.9995) return qunit([a[0] + (to[0] - a[0]) * t, a[1] + (to[1] - a[1]) * t, a[2] + (to[2] - a[2]) * t, a[3] + (to[3] - a[3]) * t]);
  const angle = Math.acos(d);
  const [wa, wb] = [Math.sin((1 - t) * angle) / Math.sin(angle), Math.sin(t * angle) / Math.sin(angle)];
  return [a[0] * wa + to[0] * wb, a[1] * wa + to[1] * wb, a[2] * wa + to[2] * wb, a[3] * wa + to[3] * wb];
}

/**
 * The point a share `t` of the way from `a` to `b` over the surface,
 * both of length 1. Two points opposite each other have no one shortest
 * way: the path then leaves `a` along an upright chosen for it.
 */
export function slerp(a: Vec3, b: Vec3, t: number): Vec3 {
  const d = Math.min(1, Math.max(-1, dot3(a, b)));
  if (d > 0.9995) return unit3(add3(scale3(a, 1 - t), scale3(b, t)), a);
  if (d < -0.9995) {
    const side = unit3(cross(a, Math.abs(a[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
    return add3(scale3(a, Math.cos(Math.PI * t)), scale3(side, Math.sin(Math.PI * t)));
  }
  const angle = Math.acos(d);
  return add3(scale3(a, Math.sin((1 - t) * angle) / Math.sin(angle)), scale3(b, Math.sin(t * angle) / Math.sin(angle)));
}

/** The angle between two directions of length 1, in degrees. */
export function degrees(a: Vec3, b: Vec3): number {
  return (Math.acos(Math.min(1, Math.max(-1, dot3(a, b)))) * 180) / Math.PI;
}
