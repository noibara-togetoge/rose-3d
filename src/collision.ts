import * as THREE from 'three';

export interface CollisionStats {
  petalAdjustments: number;
  petalMaxPush: number;
  sepalAdjustments: number;
  sepalMaxPush: number;
  stamenClamped: number;
  leafAdjustments: number;
}

const TWO_PI = Math.PI * 2;
const HALF_PI = Math.PI * 0.5;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Dual-mode radial shell buffer in flower-head space:
 *
 * - Cylindrical mode (theta, y) -> radial distance r from the Y axis:
 *   Ideal for tight buds through half-open roses (bloom 0..0.60) where petals stand
 *   nearly vertical. A petal's claw (y ~ 0.05) and an inner petal's tip (y ~ 0.95)
 *   land in completely separate height bins, eliminating the polar singularity bug
 *   that otherwise rips claws upward off the receptacle.
 *
 * - Spherical mode (theta, alpha) -> radial distance rho from (0, pivotY, 0):
 *   Ideal for wide-open / reflexed blooms (bloom 0.60..1.00) where petals flare
 *   horizontally and overlap monotonically in elevation from inner core to outer guard.
 *
 * Both modes use strictly anchored claw weights (`j=0` stays seated on the receptacle)
 * and smooth neighborhood feathering so velvet petals flex naturally without creases.
 */
export type ShellMode = 'cylindrical' | 'spherical';

export class SphericalShellBuffer {
  readonly nTheta: number;
  readonly nAlpha: number;
  readonly pivotY: number;
  readonly yMin: number;
  readonly yMax: number;
  readonly maxRho: Float32Array;
  readonly minRho: Float32Array;
  private mode: ShellMode = 'cylindrical';

  constructor(pivotY = -0.18, nTheta = 160, nAlpha = 128, yMin = -0.45, yMax = 1.45) {
    this.pivotY = pivotY;
    this.nTheta = nTheta;
    this.nAlpha = nAlpha;
    this.yMin = yMin;
    this.yMax = yMax;
    this.maxRho = new Float32Array(nTheta * nAlpha);
    this.minRho = new Float32Array(nTheta * nAlpha);
    this.clear();
  }

  setMode(mode: ShellMode): void {
    this.mode = mode;
  }

  getMode(): ShellMode {
    return this.mode;
  }

  clear(): void {
    this.maxRho.fill(0);
    this.minRho.fill(1e6);
  }

  private writeMax(ix: number, iy: number, rad: number): void {
    const cx = ((ix % this.nTheta) + this.nTheta) % this.nTheta;
    const cy = clamp(iy, 0, this.nAlpha - 1);
    const idx = cy * this.nTheta + cx;
    if (rad > this.maxRho[idx]) this.maxRho[idx] = rad;
  }

  private writeMin(ix: number, iy: number, rad: number): void {
    const cx = ((ix % this.nTheta) + this.nTheta) % this.nTheta;
    const cy = clamp(iy, 0, this.nAlpha - 1);
    const idx = cy * this.nTheta + cx;
    if (rad < this.minRho[idx]) this.minRho[idx] = rad;
  }

  /**
   * Projects a point in flowerHead local space into (thetaBinF, sliceBinF, radius).
   * In cylindrical mode: slice = height y, radius = horizontal r = hypot(x, z).
   * In spherical mode: slice = elevation alpha around (0, pivotY, 0), radius = rho.
   */
  private project(x: number, y: number, z: number): [number, number, number] {
    const theta = Math.atan2(x, z); // -PI..PI
    const u = ((theta + Math.PI) / TWO_PI) * this.nTheta;
    const horizSq = x * x + z * z;
    if (this.mode === 'cylindrical') {
      const r = Math.sqrt(horizSq);
      const v = ((y - this.yMin) / (this.yMax - this.yMin)) * (this.nAlpha - 1);
      return [u, v, r];
    }
    const dy = y - this.pivotY;
    const horiz = Math.sqrt(horizSq);
    const rho = Math.sqrt(horizSq + dy * dy);
    const alpha = Math.atan2(dy, horiz); // -PI/2..PI/2
    const v = ((alpha + HALF_PI) / Math.PI) * (this.nAlpha - 1);
    return [u, v, rho];
  }

  /**
   * Adds a rotated mesh's surface triangles (rotation only around Y by `rotY` around flowerHead origin)
   * conservatively into the max/min shell buffers.
   */
  addPetalMeshTriangles(
    positions: Float32Array,
    indices: Uint16Array | Uint32Array | number[],
    rotY: number,
    writeToMax: boolean,
    writeToMin: boolean,
    inflation = 0
  ): void {
    const cosY = Math.cos(rotY);
    const sinY = Math.sin(rotY);
    const triCount = Math.floor(indices.length / 3);

    for (let t = 0; t < triCount; t++) {
      const i0 = indices[t * 3] * 3;
      const i1 = indices[t * 3 + 1] * 3;
      const i2 = indices[t * 3 + 2] * 3;

      const x0l = positions[i0],
        y0 = positions[i0 + 1],
        z0l = positions[i0 + 2];
      const x1l = positions[i1],
        y1 = positions[i1 + 1],
        z1l = positions[i1 + 2];
      const x2l = positions[i2],
        y2 = positions[i2 + 1],
        z2l = positions[i2 + 2];

      const x0 = x0l * cosY + z0l * sinY;
      const z0 = -x0l * sinY + z0l * cosY;
      const x1 = x1l * cosY + z1l * sinY;
      const z1 = -x1l * sinY + z1l * cosY;
      const x2 = x2l * cosY + z2l * sinY;
      const z2 = -x2l * sinY + z2l * cosY;

      const p0 = this.project(x0, y0, z0);
      const p1 = this.project(x1, y1, z1);
      const p2 = this.project(x2, y2, z2);

      const dTheta = (a: number, b: number) => {
        let d = Math.abs(a - b);
        if (d > this.nTheta * 0.5) d = this.nTheta - d;
        return d;
      };
      const spanU = Math.max(dTheta(p0[0], p1[0]), dTheta(p1[0], p2[0]), dTheta(p2[0], p0[0]));
      const spanV = Math.max(
        Math.abs(p0[1] - p1[1]),
        Math.abs(p1[1] - p2[1]),
        Math.abs(p2[1] - p0[1])
      );
      const steps = clamp(Math.ceil(Math.max(spanU, spanV) * 1.15), 1, 6);

      for (let a = 0; a <= steps; a++) {
        const wa = a / steps;
        for (let b = 0; b <= steps - a; b++) {
          const wb = b / steps;
          const wc = 1 - wa - wb;
          const sx = x0 * wa + x1 * wb + x2 * wc;
          const sy = y0 * wa + y1 * wb + y2 * wc;
          const sz = z0 * wa + z1 * wb + z2 * wc;
          const [u, v, rad] = this.project(sx, sy, sz);
          const ix = Math.round(u);
          const iy = Math.round(v);
          if (writeToMax) this.writeMax(ix, iy, rad + inflation);
          if (writeToMin) this.writeMin(ix, iy, Math.max(0.01, rad - inflation));
        }
      }
    }
  }

  /**
   * Adds a rotationally symmetric receptacle profile (radius r, height y) into the max shell.
   */
  addLatheReceptacle(points: THREE.Vector2[], inflation = 0.012): void {
    for (let s = 0; s < points.length - 1; s++) {
      const r0 = points[s].x;
      const y0 = points[s].y;
      const r1 = points[s + 1].x;
      const y1 = points[s + 1].y;
      const subSteps = 6;
      for (let k = 0; k <= subSteps; k++) {
        const f = k / subSteps;
        const r = r0 + (r1 - r0) * f + inflation;
        const y = y0 + (y1 - y0) * f;
        const [, v, rad] = this.project(r, y, 0);
        const iy = Math.round(v);
        for (let ix = 0; ix < this.nTheta; ix++) {
          this.writeMax(ix, iy, rad);
        }
      }
    }
  }

  /**
   * Samples maximum inner-surface radius around `(x, y, z)` using a neighborhood kernel.
   */
  sampleMaxRho(x: number, y: number, z: number, pad = 1): number {
    const [u, v] = this.project(x, y, z);
    const ix0 = Math.round(u);
    const iy0 = Math.round(v);
    let maxVal = 0;
    for (let dy = -pad; dy <= pad; dy++) {
      const iy = clamp(iy0 + dy, 0, this.nAlpha - 1);
      const rowOffset = iy * this.nTheta;
      for (let dx = -pad; dx <= pad; dx++) {
        const ix = ((ix0 + dx) % this.nTheta + this.nTheta) % this.nTheta;
        const val = this.maxRho[rowOffset + ix];
        if (val > maxVal) maxVal = val;
      }
    }
    return maxVal;
  }

  /**
   * Samples minimum inner-petal radius around `(x, y, z)` for stamen containment.
   * Returns `1e6` if no petal covers that bin.
   */
  sampleMinRho(x: number, y: number, z: number, pad = 1): number {
    const [u, v] = this.project(x, y, z);
    const ix0 = Math.round(u);
    const iy0 = Math.round(v);
    let minVal = 1e6;
    for (let dy = -pad; dy <= pad; dy++) {
      const iy = clamp(iy0 + dy, 0, this.nAlpha - 1);
      const rowOffset = iy * this.nTheta;
      for (let dx = -pad; dx <= pad; dx++) {
        const ix = ((ix0 + dx) % this.nTheta + this.nTheta) % this.nTheta;
        const val = this.minRho[rowOffset + ix];
        if (val < minVal) minVal = val;
      }
    }
    return minVal;
  }

  /** Computes radial measure of a point in the active mode. */
  getPointRadius(x: number, y: number, z: number): number {
    if (this.mode === 'cylindrical') {
      return Math.hypot(x, z);
    }
    const dy = y - this.pivotY;
    return Math.sqrt(x * x + z * z + dy * dy);
  }

  /**
   * Ensures an outer petal or sepal mesh clears every surface already written to `maxRho`.
   * Base rows (`j < anchorBaseRows`) stay strictly pinned on the receptacle/calyx so claws
   * never rip off or float in mid-air; push smoothly feathers upward so tissue bows cleanly.
   */
  enforceOuterClearance(
    positions: Float32Array,
    cols: number,
    rows: number,
    rotY: number,
    clearance: number,
    maxPerPassPush = 0.42,
    pad = 1,
    anchorBaseRows = 1
  ): { adjusted: number; maxPush: number } {
    const cosY = Math.cos(rotY);
    const sinY = Math.sin(rotY);
    const total = cols * rows;
    const rawPush = new Float32Array(total);
    const smoothPush = new Float32Array(total);
    const temp = new Float32Array(total);
    const featherEnd = anchorBaseRows + 3;

    let anyHit = false;
    for (let j = 0; j < rows; j++) {
      // Strictly keep claw base pinned on the receptacle, smoothly feathering push outward
      let vWeight = 1.0;
      if (j < anchorBaseRows) {
        continue;
      } else if (j < featherEnd) {
        const t = (j - anchorBaseRows + 1) / (featherEnd - anchorBaseRows + 1);
        vWeight = t * t * (3 - 2 * t);
      }

      for (let i = 0; i < cols; i++) {
        const k = j * cols + i;
        const xl = positions[k * 3];
        const y = positions[k * 3 + 1];
        const zl = positions[k * 3 + 2];
        const x = xl * cosY + zl * sinY;
        const z = -xl * sinY + zl * cosY;

        const shellRad = this.sampleMaxRho(x, y, z, pad);
        if (shellRad <= 0) continue;

        const rad = this.getPointRadius(x, y, z);
        const needed = shellRad + clearance - rad;
        if (needed > 0) {
          rawPush[k] = Math.min(maxPerPassPush, needed) * vWeight;
          anyHit = true;
        }
      }
    }

    if (!anyHit) return { adjusted: 0, maxPush: 0 };

    // Smooth the displacement field so velvet tissue bows gracefully without creases
    smoothPush.set(rawPush);
    const smoothPasses = 7;
    for (let p = 0; p < smoothPasses; p++) {
      for (let j = 0; j < rows; j++) {
        // Keep base row strictly anchored during smoothing too
        if (j < anchorBaseRows) {
          for (let i = 0; i < cols; i++) {
            temp[j * cols + i] = 0;
          }
          continue;
        }
        const t = j < featherEnd ? (j - anchorBaseRows + 1) / (featherEnd - anchorBaseRows + 1) : 1;
        const rowCap = t * t * (3 - 2 * t);
        for (let i = 0; i < cols; i++) {
          let sum = 0;
          let wt = 0;
          for (let dj = -1; dj <= 1; dj++) {
            const nj = clamp(j + dj, 0, rows - 1);
            for (let di = -1; di <= 1; di++) {
              const ni = clamp(i + di, 0, cols - 1);
              const w = dj === 0 && di === 0 ? 1.8 : dj === 0 || di === 0 ? 1.2 : 0.9;
              sum += smoothPush[nj * cols + ni] * w;
              wt += w;
            }
          }
          const k = j * cols + i;
          temp[k] = Math.max(rawPush[k], (sum / wt) * rowCap);
        }
      }
      smoothPush.set(temp);
    }

    // Apply push outward along the active mode's radial direction
    let adjusted = 0;
    let maxPush = 0;
    const isCyl = this.mode === 'cylindrical';

    for (let j = anchorBaseRows; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const k = j * cols + i;
        const push = smoothPush[k];
        if (push <= 1e-5) continue;

        const xl = positions[k * 3];
        const y = positions[k * 3 + 1];
        const zl = positions[k * 3 + 2];

        if (isCyl) {
          const r = Math.hypot(xl, zl);
          if (r < 1e-5) continue;
          const scale = (r + push) / r;
          positions[k * 3] = xl * scale;
          positions[k * 3 + 2] = zl * scale;
        } else {
          const dy = y - this.pivotY;
          const rho = Math.sqrt(xl * xl + zl * zl + dy * dy);
          if (rho < 1e-5) continue;
          const scale = (rho + push) / rho;
          positions[k * 3] = xl * scale;
          positions[k * 3 + 1] = this.pivotY + dy * scale;
          positions[k * 3 + 2] = zl * scale;
        }

        adjusted++;
        if (push > maxPush) maxPush = push;
      }
    }

    return { adjusted, maxPush };
  }
}

export interface LeafCollisionNode {
  group: THREE.Group;
  basePitch: number;
  baseAzimuth: number;
  leaflets: THREE.Mesh[];
}

/**
 * Resolves compound-leaf collisions against:
 *  1) Flower head underside (petals + sepals world-space bounding envelope)
 *  2) Main stem tube (keeps leaflets clear of the stem cylinder)
 *  3) Other already-placed compound leaves (bounding spheres + sampled vertex clearance)
 *
 * Adjusts each leaf node's pitch smoothly downward (or slight azimuth offset) so leaves
 * look gracefully poised without clipping through petals, sepals, stem, or each other.
 */
export function resolveLeafCollisions(
  leafNodes: LeafCollisionNode[],
  stemCurve: THREE.CatmullRomCurve3,
  stemRadius: number,
  flowerHead: THREE.Group,
  flowerMeshes: THREE.Mesh[]
): number {
  let totalAdjustments = 0;

  // Sample stem points once
  const stemSamples: THREE.Vector3[] = [];
  for (let i = 0; i <= 32; i++) {
    stemSamples.push(stemCurve.getPoint(i / 32));
  }

  // Compute flower head underside clearance profile (max radius vs y bins in root space)
  flowerHead.updateMatrixWorld(true);
  const flowerPoints: THREE.Vector3[] = [];
  const tmpV = new THREE.Vector3();
  const invRoot = flowerHead.parent
    ? new THREE.Matrix4().copy(flowerHead.parent.matrixWorld).invert()
    : new THREE.Matrix4();
  const toRoot = new THREE.Matrix4();

  let flowerMinY = Infinity;
  let flowerMaxR = 0;
  for (const m of flowerMeshes) {
    toRoot.multiplyMatrices(invRoot, m.matrixWorld);
    const pos = m.geometry.getAttribute('position') as THREE.BufferAttribute;
    const step = Math.max(1, Math.floor(pos.count / 180));
    for (let i = 0; i < pos.count; i += step) {
      tmpV.fromBufferAttribute(pos, i).applyMatrix4(toRoot);
      flowerPoints.push(tmpV.clone());
      if (tmpV.y < flowerMinY) flowerMinY = tmpV.y;
      const r = Math.hypot(tmpV.x, tmpV.z);
      if (r > flowerMaxR) flowerMaxR = r;
    }
  }

  // Track placed leaflet bounding spheres + representative world points
  interface PlacedLeaflet {
    center: THREE.Vector3;
    radius: number;
    pts: THREE.Vector3[];
  }
  const placedLeaflets: PlacedLeaflet[] = [];

  const sampleLeafletWorldPoints = (leafGroup: THREE.Group, leaflets: THREE.Mesh[]) => {
    leafGroup.updateMatrixWorld(true);
    const results: PlacedLeaflet[] = [];
    for (const lm of leaflets) {
      const m = new THREE.Matrix4().multiplyMatrices(invRoot, lm.matrixWorld);
      const pos = lm.geometry.getAttribute('position') as THREE.BufferAttribute;
      const box = new THREE.Box3();
      const pts: THREE.Vector3[] = [];
      const stride = Math.max(1, Math.floor(pos.count / 24));
      for (let i = 0; i < pos.count; i += stride) {
        const p = new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(m);
        box.expandByPoint(p);
        pts.push(p);
      }
      const sphere = new THREE.Sphere();
      box.getBoundingSphere(sphere);
      results.push({ center: sphere.center, radius: sphere.radius, pts });
    }
    return results;
  };

  for (let idx = 0; idx < leafNodes.length; idx++) {
    const node = leafNodes[idx];
    let pitch = node.basePitch;
    let azimuth = node.baseAzimuth;
    const leafRootPos = node.group.position;

    // Iteratively nudge pitch gently downward if any leaflet penetrates flower, stem, or higher leaves
    for (let iter = 0; iter < 14; iter++) {
      node.group.rotation.order = 'YXZ';
      node.group.rotation.y = azimuth;
      node.group.rotation.x = pitch;

      const currentLeaflets = sampleLeafletWorldPoints(node.group, node.leaflets);
      let collidedFlower = false;
      let collidedLeaf = false;
      let collidedStem = false;

      for (const cl of currentLeaflets) {
        // 1) Flower head (petals + sepals) collision
        if (cl.center.y + cl.radius > flowerMinY - 0.1) {
          for (const p of cl.pts) {
            for (let fi = 0; fi < flowerPoints.length; fi += 2) {
              if (p.distanceToSquared(flowerPoints[fi]) < 0.018) {
                collidedFlower = true;
                break;
              }
            }
            if (collidedFlower) break;
          }
        }
        if (collidedFlower) break;

        // 2) Stem clearance (ignore vertices right at the petiole attachment point)
        for (const p of cl.pts) {
          if (p.distanceToSquared(leafRootPos) < 0.18 * 0.18) continue;
          for (let si = 0; si < stemSamples.length; si++) {
            const d2 = p.distanceToSquared(stemSamples[si]);
            const minD = stemRadius + 0.065;
            if (d2 < minD * minD) {
              collidedStem = true;
              break;
            }
          }
          if (collidedStem) break;
        }
        if (collidedStem) break;

        // 3) Leaf-to-leaf clearance against previously resolved leaves
        for (const pl of placedLeaflets) {
          const sumR = cl.radius + pl.radius + 0.03;
          if (cl.center.distanceToSquared(pl.center) > sumR * sumR) continue;
          for (const p of cl.pts) {
            for (const q of pl.pts) {
              if (p.distanceToSquared(q) < 0.1 * 0.1) {
                collidedLeaf = true;
                break;
              }
            }
            if (collidedLeaf) break;
          }
          if (collidedLeaf) break;
        }
        if (collidedLeaf) break;
      }

      if (!collidedFlower && !collidedLeaf && !collidedStem) {
        placedLeaflets.push(...currentLeaflets);
        break;
      }

      totalAdjustments++;
      if (collidedFlower) {
        pitch += 0.085; // +X rotation tilts +Z leaf downward away from opening petals/sepals
      } else if (collidedStem) {
        azimuth += idx % 2 === 0 ? 0.09 : -0.09;
        pitch += 0.03;
      } else if (collidedLeaf) {
        pitch += 0.07;
        azimuth += idx % 2 === 0 ? 0.1 : -0.1;
      }

      // Clamp to natural botanical pitch bounds (-0.5 upward .. +0.85 gracefully drooping)
      pitch = clamp(pitch, -0.5, 0.85);

      if (iter === 13) {
        placedLeaflets.push(...currentLeaflets);
      }
    }
  }

  return totalAdjustments;
}
