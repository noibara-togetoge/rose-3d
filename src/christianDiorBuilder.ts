import * as THREE from 'three';
import {
  createChristianDiorLeafTextures,
  createChristianDiorPetalTextures,
} from './christianDiorTextures';
import { createSepalTextures, createStemTextures, ProceduralTextureSet } from './textures';
import {
  CollisionStats,
  LeafCollisionNode,
  resolveLeafCollisions,
  SphericalShellBuffer,
} from './collision';
import type { RoseAssembly } from './roseBuilder';
import {
  compileFlowerHeadStage,
  CultivarPottedKit,
  FlowerHeadStage,
} from './flowerPrototype';

interface DiorPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (tall classic high-center spiral core) -> 1 (broad reflexed outer exhibition petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  tipPointiness: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
  cupJitter: number;
  segsU: number;
  segsV: number;
}

interface SepalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  angle: number;
  lengthScale: number;
  widthScale: number;
  curlJitter: number;
  segsU: number;
  segsV: number;
}

interface StamenSpec {
  angle: number;
  ringFrac: number;
  height: number;
  leanJitter: number;
  swayJitter: number;
  antherScale: number;
  colorShade: number;
}

interface PistilSpec {
  angle: number;
  radius: number;
  height: number;
  lean: number;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 54; // Authentic Christian Dior heavy double (~50-60 petals!)

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Classic Meilland 'Christian Dior' (クリスチャン・ディオール) exhibition HT petal profile:
 * - Substantial, wide, rounded-shouldered haute-couture petals
 * - Inner ~22 petals stay plush & smoothly arched to build a tall, immaculately spiraled high center
 * - Mid-to-outer petals broaden generously and converge into crisp, aristocratic triangular 剣弁 points
 *   as their upper margins roll cleanly backward!
 */
function diorPetalWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  const starFactor = smoothstep(0.32, 0.9, t);
  const peakV = lerp(0.68, 0.6, starFactor);
  const claw = lerp(0.19, 0.24, starFactor) * Math.pow(1 - vv, 2.2);

  if (vv <= peakV) {
    const f = vv / peakV;
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), lerp(0.44, 0.52, starFactor));
    return Math.max(0, claw + roundedRise * lerp(0.98, 1.08, starFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  const power = lerp(0.4, 0.8, starFactor);
  const flank = Math.pow(1 - f, power);
  const crispTip = 1 - Math.pow(f, 3.0) * lerp(0.0, 0.06, starFactor);
  return Math.max(0, flank * crispTip * lerp(0.98, 1.08, starFactor));
}

/**
 * Creates a BufferGeometry with luminous crimson vertex colors tailored for Christian Dior's
 * 54-petal sculptural high-centered spiral:
 * - Deep velvety ruby depth inside the tight spiral folds (keeps spiral layers clearly legible!)
 * - Brilliant scarlet-crimson glow across open exhibition faces & rolled 剣弁 points
 */
function createDiorPetalGeometry(t: number, segsU: number, segsV: number): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  const innerZone = 1 - smoothstep(0.04, 0.42, t);
  const outerZone = smoothstep(0.66, 1.0, t);
  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const idx = j * cols + i;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;

      // Rich architectural AO in deep claw while keeping crimson deeply saturated & regal
      const vLift = smoothstep(0.06, 0.62, v);
      const baseAO = lerp(0.46, 0.76, t);

      let r = lerp(baseAO, 0.96, vLift);
      let g = lerp(baseAO * 0.64, 0.9, vLift);
      let b = lerp(baseAO * 0.74, 0.93, vLift);

      // Deeper royal-crimson velvet inside the tight high-center spiral
      const coreDepth = innerZone * (1 - smoothstep(0.62, 0.98, v) * 0.52);
      r = lerp(r, r * 0.86, coreDepth * 0.42);
      g = lerp(g, g * 0.7, coreDepth * 0.42);
      b = lerp(b, b * 0.82, coreDepth * 0.36);

      // Refined ruby-crimson velvet catch along rolled 剣弁 rims
      const edgeCatch = smoothstep(0.7, 1.0, Math.max(v, absS * 0.92)) * lerp(0.2, 0.36, outerZone);
      r = Math.min(1.0, r + edgeCatch * 0.06);
      g = Math.min(1.0, g + edgeCatch * 0.025);
      b = Math.min(1.0, b + edgeCatch * 0.035);

      tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colors[idx * 3] = tmpColor.r;
      colors[idx * 3 + 1] = tmpColor.g;
      colors[idx * 3 + 2] = tmpColor.b;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      // Winding order: +Z outward (abaxial/reverse face = gl_FrontFacing),
      // -Z inward (adaxial/crimson inner face = !gl_FrontFacing).
      indices.push(a, b, d, a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  return geo;
}

/**
 * Updates a Meilland 'Christian Dior' grand exhibition Hybrid Tea petal (巨大輪・重弁剣弁高芯咲き):
 *
 * Signature choreography across 54 heavy petals:
 * - bloom = 0.0: Tall, aristocratically pointed scarlet-crimson ovoid bud.
 * - bloom = 0.58: World-famous show-winning high-centered spiral!
 *     * Inner ~22 petals spiral tightly into a tall, clean, architectural central cone.
 *     * Mid ~18 petals open into broad poised cups with sharply rolled-back 剣弁 triangular corners.
 *     * Outer ~14 petals sweep grandly outward to span a monumental 12-15 cm exhibition silhouette.
 * - bloom = 1.0: Heavy double petals unfurl majestically while retaining stately structure,
 *     gently unveiling warm golden stamens at full maturity.
 */
function updateDiorPetalGeometry(petal: DiorPetalData, bloom: number): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    tipPointiness,
    twistOffset,
    rufflePhase,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    cupJitter,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  // Classic 3-tier exhibition structure across 54 petals
  const coneFactor = 1 - smoothstep(0.22, 0.54, t);
  const skirtFactor = smoothstep(0.38, 0.8, t);
  const starFactor = smoothstep(0.32, 0.88, t);
  const outerFactor = Math.pow(t, 1.0);

  // Christian Dior holds its iconic high center exceptionally long (famous lasting form!)
  const skirtOpen = Math.pow(bloom, 0.82);
  const coneOpen = smoothstep(0.72, 1.0, bloom);
  const openBlend = lerp(coneOpen, skirtOpen, smoothstep(0.18, 0.62, t));

  // Grand monumental exhibition proportions (tall high center + broad majestic outer petals)
  const height =
    lerp(1.08, 1.3, Math.pow(t, 0.86)) * heightScale * lerp(0.92, 1.06, bloom);
  const maxHalfWidth = lerp(0.38, 0.86, Math.pow(t, 0.62)) * widthScale;

  // Generous receptacle ring to seat 54 heavy petals cleanly without crowding
  const budRBase = lerp(0.036, 0.275, Math.pow(t, 1.16));
  const openRBase = lerp(0.17, 0.345, Math.pow(t, 1.02));
  const rBase =
    lerp(budRBase, openRBase, lerp(coneOpen, bloom, smoothstep(0.0, 0.52, t))) + radialJitter;

  // Proud elevated spire rising well above the outer sweeping skirt
  const yBase =
    lerp(0.18, -0.055, Math.pow(t, 0.84)) -
    coneOpen * coneFactor * 0.088 -
    smoothstep(0.68, 1.0, bloom) * outerFactor * 0.034;

  // === Spine Tilt & Curvature (Stately High-Centered Spiral + Crisp Reflexed 剣弁 Skirt) ===
  const budTilt = lerp(0.05, 0.32, Math.pow(t, 1.28));
  const exhibitionTilt =
    lerp(0.06, 0.54, smoothstep(0.0, 0.54, t)) +
    skirtFactor * lerp(0.32, 0.94, smoothstep(0.44, 1.0, t));
  const fullOpenTilt = lerp(0.68, 1.56, Math.pow(t, 0.82));

  const tiltStage1 = lerp(budTilt, exhibitionTilt, smoothstep(0.0, 0.64, bloom));
  const tilt =
    lerp(tiltStage1, fullOpenTilt, smoothstep(0.62, 1.0, bloom)) +
    tiltJitter * (0.28 + 0.72 * bloom);

  const bellyBulgeAngle = lerp(0.24, 0.14, skirtFactor) * lerp(1.0, 0.66, openBlend);
  const upperCupAngle = lerp(0.56, 0.15, skirtFactor) * lerp(1.08, 0.45, openBlend);
  const baseLipCurl =
    lerp(0.1, 0.84, Math.pow(t, 1.12)) * lerp(0.14, 1.02, openBlend) +
    coneFactor * lerp(0.03, 0.14, smoothstep(0.28, 0.78, bloom));

  const baseCupRadius =
    lerp(0.21, 0.92, Math.pow(t, 0.94)) * lerp(0.86, 1.34, openBlend);

  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.1, 0.68, vv);
    const lipPhase = Math.pow(smoothstep(0.54, 1.0, vv), 1.56);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.86) +
      baseLipCurl * lipPhase
    );
  };

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    phiArr[j] = evalPhi(v);
    sy[j] = curY;
    sz[j] = curZ;
    if (j < segsV) {
      const phiMid = evalPhi(v + dv * 0.5);
      curY += Math.cos(phiMid) * segLen;
      curZ += Math.sin(phiMid) * segLen;
    }
  }

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const widthNorm = diorPetalWidthProfile(v, t);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    const cupRadius = baseCupRadius + v * lerp(0.08, 0.34, t) * lerp(0.54, 1.34, openBlend);
    const maxWrapAngle = lerp(1.58, 0.66, outerFactor) * lerp(1.06, 0.68, openBlend);

    // Aristocratic rolled-back upper flanks sculpting crisp classic 剣弁 exhibition points!
    const shoulderCurlV = Math.pow(smoothstep(0.42, 0.98, v), 1.48);
    const shoulderCurlStrength =
      lerp(0.045, 0.26, Math.pow(t, 0.88)) * lerp(0.24, 1.04, openBlend) * height;

    const apexMask = Math.pow(smoothstep(0.56, 1.0, v), 1.36);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;
      const smoothAbsS = Math.sqrt(s2 + 0.08) - Math.sqrt(0.08);

      const tipDome = Math.max(0, 1 - smoothAbsS * 1.12);
      const tipLift = apexMask * tipDome * tipPointiness * lerp(0.014, 0.04, starFactor) * height;

      const arc = s * halfW;
      const wrapScale = (0.76 + 0.24 * Math.sin(v * Math.PI * 0.9)) * (0.94 + cupJitter * 0.12);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, starFactor * 0.38 * lerp(0.32, 1.0, openBlend));

      const cupDepth = -(1 - Math.cos(thetaWrap)) * cupRadius * lerp(0.92, 0.42, outerFactor);

      // Immaculate sculpted central cone hug
      const conePinch = smoothstep(0.4, 1.0, v) * coneFactor * lerp(0.3, 0.03, coneOpen);
      px *= 1 - conePinch;

      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.5), starFactor * 0.62);
      const curlAngle =
        marginRollBlend * shoulderCurlV * lerp(0.26, 0.98, t) * lerp(0.24, 1.02, openBlend);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.64;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.74;

      const tipOutward =
        Math.pow(smoothstep(0.7, 1.0, v), 1.58) *
        tipDome *
        lerp(0.008, 0.03, starFactor) *
        openBlend *
        height;

      // Very subtle organic contour (keeps classic tailored couture precision!)
      const edgeMask = Math.pow(v, 1.6) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 2.6 + rufflePhase + v * 1.6) *
        ruffleAmp *
        edgeMask *
        (0.4 + 0.6 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipOutward + ripple;
      const tangentOffset = tipLift - flankBack * 0.36;

      let finalX = px * (1 - curlAngle * 0.075 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Iconic high-center spiral nesting twist
      const spiralTwist =
        twistOffset * v * lerp(0.94, 0.34, coneOpen) * (0.68 + 0.32 * coneFactor);
      const cosTw = Math.cos(spiralTwist);
      const sinTw = Math.sin(spiralTwist);
      const tx = finalX * cosTw - finalZ * sinTw;
      const tz = finalX * sinTw + finalZ * cosTw;
      finalX = tx;
      finalZ = tz;

      const idx = (j * cols + i) * 3;
      arr[idx] = finalX;
      arr[idx + 1] = finalY + yBase;
      arr[idx + 2] = finalZ + rBase;
    }
  }

  posAttr.needsUpdate = true;
}

function getDiorReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.074, -0.8),
    new THREE.Vector2(0.096, -0.62),
    new THREE.Vector2(0.152, -0.46),
    new THREE.Vector2(0.268, -0.29),
    new THREE.Vector2(0.338, -0.155),
    new THREE.Vector2(0.316, -0.056),
    new THREE.Vector2(0.238, -0.005),
    new THREE.Vector2(0.085, 0.005),
    new THREE.Vector2(0.0, 0.0),
  ];
}

function createSepalGeometry(segsU: number, segsV: number): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const idx = j * cols + i;
      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }
  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

function updateSepalGeometry(sepal: SepalData, bloom: number): void {
  const { mesh, lengthScale, widthScale, curlJitter, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const length = 1.44 * lengthScale;
  const maxHalfW = 0.154 * widthScale;

  const baseTilt = lerp(0.2, 2.04, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.24, 1.22, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.068, 2)) * 0.22;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.05 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.336, 0.344, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.24, bloom);
    const spineY =
      lerp(-0.165, -0.138, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.32, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.022 * (1 - v * 0.6);
      const cup = -s * s * 0.038 * (1 - v * 0.45);
      const pz = spineR + cup - keel;
      const py = spineY;

      const idx = (j * cols + i) * 3;
      arr[idx] = px;
      arr[idx + 1] = py;
      arr[idx + 2] = pz;
    }
  }

  posAttr.needsUpdate = true;
}

function createDiorLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 20;
  const segsV = 44;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  const teethCount = 11 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.028;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.82) * Math.PI), 0.72);
    const tipSharp = 1 - Math.pow(smoothstep(0.74, 1.0, v), 1.9) * 0.15;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.88, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.74 ? Math.pow(frac / 0.74, 0.9) : (1 - frac) / 0.26;
    const serration = 1 + (saw - 0.35) * 0.11 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.72) * length * 0.2 + Math.sin(v * Math.PI) * length * 0.04;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.34;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.04 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.5 + seed) * width * 0.012 * toothMask;
      const cushion = Math.sin(v * teethCount * Math.PI) * (1 - absS) * absS * width * 0.01;

      const py = archY + vFold + marginDroop + edgeWave + cushion;
      const pz = zCoord;

      const idx = j * cols + i;
      positions[idx * 3] = px;
      positions[idx * 3 + 1] = py;
      positions[idx * 3 + 2] = pz;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, c, d, a, d, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function createCompoundLeaf(
  leafletCount: 3 | 5,
  scale: number,
  leafMat: THREE.MeshPhysicalMaterial,
  stemMat: THREE.MeshPhysicalMaterial,
  seed: number,
  disposables: THREE.BufferGeometry[]
): { group: THREE.Group; leaflets: THREE.Mesh[] } {
  const leafGroup = new THREE.Group();
  const leaflets: THREE.Mesh[] = [];
  const rng = mulberry32(seed);

  const rachisLen = (leafletCount === 5 ? 1.56 : 1.06) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.14 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.12 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.024 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createDiorLeafletGeometry(0.28 * scale, 0.08 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.025 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createDiorLeafletGeometry(1.0 * scale, 0.64 * scale, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.22 + (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.08, 0);
  termLeaflet.castShadow = true;
  termLeaflet.receiveShadow = true;
  leafGroup.add(termLeaflet);
  leaflets.push(termLeaflet);

  const pairs = leafletCount === 5 ? [0.42, 0.72] : [0.58];
  pairs.forEach((p, pairIdx) => {
    const pt = rachisCurve.getPoint(p);
    const latScale = pairIdx === 0 && leafletCount === 5 ? 0.78 : 0.92;
    for (const side of [-1, 1]) {
      const lGeo = createDiorLeafletGeometry(
        0.76 * scale * latScale,
        0.5 * scale * latScale,
        seed + 20 + pairIdx * 10 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.025 * scale, pt.y, pt.z);
      leaflet.rotation.order = 'YXZ';
      leaflet.rotation.y = side * (1.06 + (rng() - 0.5) * 0.14);
      leaflet.rotation.x = 0.2 + (rng() - 0.5) * 0.08;
      leaflet.rotation.z = side * -0.14;
      leaflet.castShadow = true;
      leaflet.receiveShadow = true;
      leafGroup.add(leaflet);
      leaflets.push(leaflet);
    }
  });

  return { group: leafGroup, leaflets };
}

function createThornGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 11;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.38);
    const radY = 0.068 * radiusFactor;
    const radZ = 0.026 * radiusFactor;
    const cx = v * 0.132;
    const cy = -Math.pow(v, 2.02) * 0.088;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const a = u * Math.PI * 2;
      const idx = j * cols + i;
      positions[idx * 3] = cx;
      positions[idx * 3 + 1] = cy + Math.sin(a) * radY;
      positions[idx * 3 + 2] = Math.cos(a) * radZ;
      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

interface DiorMaterials {
  petalMaterial: THREE.MeshPhysicalMaterial;
  leafMaterial: THREE.MeshPhysicalMaterial;
  youngLeafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  sepalMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  filamentMat: THREE.MeshPhysicalMaterial;
  antherMat: THREE.MeshPhysicalMaterial;
  pistilStyleMat: THREE.MeshPhysicalMaterial;
  pistilStigmaMat: THREE.MeshPhysicalMaterial;
  discMat: THREE.MeshStandardMaterial;
  dispose: () => void;
}

function createDiorMaterials(maxAnisotropy: number): DiorMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createChristianDiorPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createChristianDiorLeafTextures(maxAnisotropy, 0.0);
  const youngLeafTextures = createChristianDiorLeafTextures(maxAnisotropy, 0.55);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, youngLeafTextures, stemTextures);

  // === Classic Haute-Couture Deep Crimson Velvet Material (Christian Dior) ===
  // Opposite reverse contrast to Hommage à Barbara:
  // - Inner face (!gl_FrontFacing): deep, saturated royal crimson velvet
  // - Outer reverse face (gl_FrontFacing): subtly lighter deep ruby-crimson satin
  //   creating iconic 3D sculptural depth on rolled 剣弁 high-center spirals without pink washout!
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.019,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    sheen: 0.95,
    sheenColor: new THREE.Color('#b8122b'),
    sheenRoughness: 0.52,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  petalMaterial.customProgramCacheKey = () => 'christian-dior-deep-crimson-velvet-v2';
  petalMaterial.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `#include <color_fragment>
      if ( gl_FrontFacing ) {
        // Outer reverse face: subtly lighter deep crimson-ruby undertone (in linear space)
        diffuseColor.rgb = diffuseColor.rgb * vec3( 1.04, 0.88, 1.00 ) + vec3( 0.022, 0.0018, 0.0045 );
      } else {
        // Inner face: deep, rich haute-couture crimson velvet
        diffuseColor.rgb *= vec3( 0.84, 0.60, 0.72 );
      }`
    );
  };
  materials.push(petalMaterial);

  // Glossy leathery dark-green Meilland HT foliage
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8f2de'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.34,
    clearcoatRoughness: 0.28,
    specularIntensity: 0.52,
    specularColor: new THREE.Color('#d8ead0'),
    reflectivity: 0.42,
    sheen: 0.14,
    sheenColor: new THREE.Color('#528040'),
    sheenRoughness: 0.68,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  // Coppery reddish-purple young upper foliage (signature Christian Dior new growth!)
  const youngLeafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eedad8'),
    map: youngLeafTextures.map,
    bumpMap: youngLeafTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: youngLeafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.38,
    clearcoatRoughness: 0.24,
    specularIntensity: 0.55,
    specularColor: new THREE.Color('#e6ccd0'),
    reflectivity: 0.45,
    sheen: 0.18,
    sheenColor: new THREE.Color('#8e3e4c'),
    sheenRoughness: 0.62,
    side: THREE.DoubleSide,
  });
  materials.push(youngLeafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6eed6'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.56,
    reflectivity: 0.24,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6eed8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.66,
    reflectivity: 0.18,
    sheen: 0.28,
    sheenColor: new THREE.Color('#cedac2'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#743230'),
    roughness: 0.45,
    metalness: 0.02,
    clearcoat: 0.18,
    clearcoatRoughness: 0.4,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f0b024'),
    emissive: new THREE.Color('#4c2600'),
    emissiveIntensity: 0.3,
    roughness: 0.54,
    metalness: 0.04,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#643200'),
    emissiveIntensity: 0.46,
    roughness: 0.8,
    metalness: 0.0,
    sheen: 0.75,
    sheenColor: new THREE.Color('#ffe066'),
    sheenRoughness: 0.54,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dfd896'),
    emissive: new THREE.Color('#2a2004'),
    emissiveIntensity: 0.18,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f5c43a'),
    emissive: new THREE.Color('#482800'),
    emissiveIntensity: 0.34,
    roughness: 0.42,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#34080c'),
    roughness: 0.94,
    metalness: 0.0,
  });
  materials.push(discMat);

  return {
    petalMaterial,
    leafMaterial,
    youngLeafMaterial,
    stemMaterial,
    sepalMaterial,
    thornMaterial,
    filamentMat,
    antherMat,
    pistilStyleMat,
    pistilStigmaMat,
    discMat,
    dispose: () => {
      materials.forEach((m) => m.dispose());
      textureSets.forEach((t) => t.dispose());
    },
  };
}

interface DiorHeadLod {
  petalCount: number;
  segsU: number;
  segsV: number;
  sepalSegsU: number;
  sepalSegsV: number;
  stamenCount: number;
  pistilCount: number;
  shellCols: number;
  shellRows: number;
  lowPolyStamen: boolean;
}

function buildChristianDiorFlowerHead(mats: DiorMaterials, lod: DiorHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'ChristianDiorFlowerHead';

  const rng = mulberry32(1958); // Francis Meilland 1958
  const petals: DiorPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < petalCount; i++) {
    const t = i / (petalCount - 1);
    const angle = i * GOLDEN_ANGLE;
    const geo = createDiorPetalGeometry(t, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `ChristianDiorPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.95 + rng() * 0.1,
      heightScale: 0.96 + rng() * 0.08,
      tipPointiness: 0.92 + t * 0.46 + rng() * 0.14,
      twistOffset: 0.18 * (1 - t) + 0.025 + (rng() - 0.5) * 0.036,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.004 + rng() * 0.006,
      tiltJitter: (rng() - 0.5) * 0.024,
      radialJitter: (rng() - 0.5) * 0.007,
      cupJitter: (rng() - 0.5) * 0.04,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getDiorReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 32);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.268, 0.2, 0.09, lod.lowPolyStamen ? 14 : 26);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, 0.012, 0);
  flowerHead.add(discMesh);

  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.12,
      ringFrac: frac,
      height: lerp(0.22, 0.36, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.14,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.88 + rng() * 0.34,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0042,
    0.007,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.017, 0)
    : new THREE.CapsuleGeometry(0.0145, 0.017, 5, 8);
  antherGeo.scale(1.16, 0.82, 0.95);
  geometries.push(antherGeo);

  const filamentInst = new THREE.InstancedMesh(filamentGeo, mats.filamentMat, STAMEN_COUNT);
  filamentInst.name = 'StamenFilaments';
  stamenGroup.add(filamentInst);

  const antherInst = new THREE.InstancedMesh(antherGeo, mats.antherMat, STAMEN_COUNT);
  antherInst.name = 'StamenAnthers';

  const tmpColor = new THREE.Color();
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const s = stamenSpecs[i].colorShade;
    tmpColor.setRGB(
      lerp(0.95, 1.0, s),
      lerp(0.68, 0.86, s),
      lerp(0.08, 0.24, s),
      THREE.SRGBColorSpace
    );
    antherInst.setColorAt(i, tmpColor);
  }
  if (antherInst.instanceColor) antherInst.instanceColor.needsUpdate = true;
  stamenGroup.add(antherInst);

  const PISTIL_COUNT = lod.pistilCount;
  const pistilSpecs: PistilSpec[] = [];
  for (let i = 0; i < PISTIL_COUNT; i++) {
    const f = i / Math.max(1, PISTIL_COUNT);
    pistilSpecs.push({
      angle: i * GOLDEN_ANGLE * 1.05,
      radius: Math.sqrt(f) * 0.056,
      height: lerp(0.19, 0.25, rng()),
      lean: Math.sqrt(f) * 0.16 + (rng() - 0.5) * 0.05,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0044,
    0.0066,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.011, 0)
    : new THREE.SphereGeometry(0.011, 8, 6);
  stigmaGeo.scale(1.1, 0.72, 1.1);
  geometries.push(stigmaGeo);

  const styleInst = new THREE.InstancedMesh(styleGeo, mats.pistilStyleMat, PISTIL_COUNT);
  styleInst.name = 'PistilStyles';
  stamenGroup.add(styleInst);

  const stigmaInst = new THREE.InstancedMesh(stigmaGeo, mats.pistilStigmaMat, PISTIL_COUNT);
  stigmaInst.name = 'PistilStigmas';
  stamenGroup.add(stigmaInst);

  const sepals: SepalData[] = [];
  for (let i = 0; i < 5; i++) {
    const angle = (i / 5) * Math.PI * 2 + 0.3;
    const sGeo = createSepalGeometry(sepalSegsU, sepalSegsV);
    geometries.push(sGeo);
    const sMesh = new THREE.Mesh(sGeo, mats.sepalMaterial);
    sMesh.name = `Sepal_${i}`;
    sMesh.rotation.y = angle;
    sMesh.castShadow = true;
    sMesh.receiveShadow = true;
    flowerHead.add(sMesh);
    sepals.push({
      mesh: sMesh,
      angle,
      lengthScale: 0.94 + rng() * 0.14,
      widthScale: 0.92 + rng() * 0.16,
      curlJitter: (rng() - 0.5) * 0.18,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.18, lod.shellCols, lod.shellRows, -0.45, 1.55);
  const flowerCollisionMeshes: THREE.Mesh[] = [
    receptacleMesh,
    ...petals.map((p) => p.mesh),
    ...sepals.map((s) => s.mesh),
  ];

  const dummyPos = new THREE.Vector3();
  const dummyDir = new THREE.Vector3();
  const dummyTip = new THREE.Vector3();
  const dummyQuat = new THREE.Quaternion();
  const dummyScale = new THREE.Vector3();
  const dummyMat = new THREE.Matrix4();
  const yUp = new THREE.Vector3(0, 1, 0);

  function updateStamensAndPistils(bloom: number, buffer: SphericalShellBuffer): number {
    const stamenSpread = smoothstep(0.64, 1.0, bloom);
    const heightScale = lerp(0.6, 1.02, smoothstep(0.5, 0.96, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.48;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.026, lerp(0.056, 0.128, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

      const lean =
        lerp(0.05, lerp(0.16, 0.48, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
      const dirAngle = sp.angle + sp.swayJitter;
      dummyDir
        .set(
          Math.sin(lean) * Math.sin(dirAngle),
          Math.cos(lean),
          Math.sin(lean) * Math.cos(dirAngle)
        )
        .normalize();

      let len = sp.height * heightScale;
      dummyTip.set(bx + dummyDir.x * len, by + dummyDir.y * len, bz + dummyDir.z * len);

      const innerBound = buffer.sampleMinRho(dummyTip.x, dummyTip.y, dummyTip.z, 1);
      if (innerBound < 1e5) {
        const tipRad = buffer.getPointRadius(dummyTip.x, dummyTip.y, dummyTip.z);
        const maxAllowed = Math.max(0.03, innerBound - 0.032);
        if (tipRad > maxAllowed) {
          const shrink = Math.max(0.22, maxAllowed / tipRad);
          len *= shrink;
          dummyTip.set(bx + dummyDir.x * len, by + dummyDir.y * len, bz + dummyDir.z * len);
          clampedCount++;
        }
      }

      dummyPos.set(bx, by, bz);
      dummyQuat.setFromUnitVectors(yUp, dummyDir);
      dummyScale.set(1, len, 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      filamentInst.setMatrixAt(i, dummyMat);

      dummyScale.setScalar(sp.antherScale * lerp(0.5, 1.04, smoothstep(0.56, 0.94, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.58, 0.98, smoothstep(0.52, 0.96, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const by = 0.055;
      const lean = ps.lean * lerp(0.32, 1.0, stamenSpread);

      dummyDir
        .set(
          Math.sin(lean) * Math.sin(ps.angle),
          Math.cos(lean),
          Math.sin(lean) * Math.cos(ps.angle)
        )
        .normalize();

      const len = ps.height * pistilScale;
      dummyPos.set(bx, by, bz);
      dummyQuat.setFromUnitVectors(yUp, dummyDir);
      dummyScale.set(1, len, 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      styleInst.setMatrixAt(i, dummyMat);

      dummyTip.set(bx + dummyDir.x * len, by + dummyDir.y * len, bz + dummyDir.z * len);
      dummyScale.setScalar(lerp(0.55, 1.0, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateDiorPetalGeometry(p, b);

      const posAttr = p.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      const cols = p.segsU + 1;
      const rows = p.segsV + 1;

      if (i > 0) {
        const res = shellBuffer.enforceOuterClearance(
          arr,
          cols,
          rows,
          p.angle,
          0.0085,
          b < 0.78 ? 0.26 : 0.16,
          1,
          1
        );
        petalAdjustments += res.adjusted;
        if (res.maxPush > petalMaxPush) petalMaxPush = res.maxPush;
        if (res.adjusted > 0) posAttr.needsUpdate = true;
      }

      p.mesh.geometry.computeVertexNormals();

      const idxAttr = p.mesh.geometry.getIndex();
      if (idxAttr) {
        shellBuffer.addPetalMeshTriangles(
          arr,
          idxAttr.array as Uint16Array | Uint32Array,
          p.angle,
          true,
          i < 16,
          0.0
        );
      }
    }

    const stamenClamped = updateStamensAndPistils(b, shellBuffer);

    let sepalAdjustments = 0;
    let sepalMaxPush = 0;
    for (let i = 0; i < sepals.length; i++) {
      const s = sepals[i];
      updateSepalGeometry(s, b);

      const posAttr = s.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      const cols = s.segsU + 1;
      const rows = s.segsV + 1;

      const res = shellBuffer.enforceOuterClearance(
        arr,
        cols,
        rows,
        s.angle,
        0.02,
        0.48,
        1,
        1
      );
      sepalAdjustments += res.adjusted;
      if (res.maxPush > sepalMaxPush) sepalMaxPush = res.maxPush;
      if (res.adjusted > 0) posAttr.needsUpdate = true;
      s.mesh.geometry.computeVertexNormals();
    }

    return {
      petalAdjustments,
      petalMaxPush,
      sepalAdjustments,
      sepalMaxPush,
      stamenClamped,
    };
  }

  return {
    flowerHead,
    flowerCollisionMeshes,
    updateHead,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
    },
  };
}

export function createChristianDiorPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createDiorMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildChristianDiorFlowerHead(mats, {
        petalCount: 44, // Heavy exhibition double while keeping potted vertex budget crisp!
        segsU: 13,
        segsV: 11,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 28,
        pistilCount: 8,
        shellCols: 96,
        shellRows: 76,
        lowPolyStamen: true,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.74
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Meilland 'Christian Dior' (クリスチャン・ディオール, 1958)
 * grand solitary exhibition cut-flower Hybrid Tea rose:
 * - Monumental 12-13 cm high-centered exhibition spiral with 54 luminous bright crimson-scarlet
 *   velvet petals (subtly lighter rose-crimson satin reverse!)
 * - Long, straight, aristocratic HT stem with sparse, manageable thorns
 * - Thick glossy dark-green 5-leaflet foliage with coppery-reddish-purple young upper 3-leaflet growth
 */
export function buildChristianDiorRose(maxAnisotropy = 8, initialBloom = 0.58): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'ChristianDiorRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createDiorMaterials(maxAnisotropy);
  const { leafMaterial, youngLeafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildChristianDiorFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 22,
    segsV: 22,
    sepalSegsU: 7,
    sepalSegsV: 14,
    stamenCount: 72,
    pistilCount: 20,
    shellCols: 160,
    shellRows: 128,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.4, 0);
  group.add(flowerHead);

  // Regal upright exhibition Hybrid-Tea poise
  flowerHead.rotation.x = 0.06;
  flowerHead.rotation.z = -0.028;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.74, 0).applyMatrix4(flowerHead.matrix);

  // === Long, Straight, Aristocratic HT Cutting Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.02, -1.3, receptacleJoin.z - 0.02),
    new THREE.Vector3(-0.04, -2.45, 0.03),
    new THREE.Vector3(-0.12, -3.7, 0.08),
    new THREE.Vector3(-0.16, -4.65, 0.1),
  ]);
  const stemRadius = 0.076;
  const stemGeo = new THREE.TubeGeometry(stemCurve, 56, stemRadius, 16, false);
  geometries.push(stemGeo);
  const stemMesh = new THREE.Mesh(stemGeo, stemMaterial);
  stemMesh.name = 'Stem';
  stemMesh.castShadow = true;
  stemMesh.receiveShadow = true;
  group.add(stemMesh);

  const bottomPt = stemCurve.getPoint(1);
  const bottomTan = stemCurve.getTangent(1);
  const capGeo = new THREE.CircleGeometry(stemRadius * 0.98, 16);
  geometries.push(capGeo);
  const capMat = new THREE.MeshStandardMaterial({ color: '#9aa874', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Sparse, Manageable Thorns (Christian Dior is notably fewer-thorned for a red HT!) ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.28, angle: 0.8, scale: 0.84 },
    { t: 0.48, angle: 2.95, scale: 0.92 },
    { t: 0.68, angle: -1.1, scale: 0.96 },
    { t: 0.85, angle: 1.65, scale: 0.88 },
  ];

  const upRef = new THREE.Vector3(0, 1, 0);
  thornPlacements.forEach((tp, idx) => {
    const pt = stemCurve.getPoint(tp.t);
    const tangent = stemCurve.getTangent(tp.t).normalize();
    const axis = tangent.clone().negate();
    const ref =
      Math.abs(axis.dot(upRef)) > 0.98 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
    const ortho1 = new THREE.Vector3().crossVectors(axis, ref).normalize();
    const ortho2 = new THREE.Vector3().crossVectors(axis, ortho1).normalize();
    const radialDir = ortho1
      .clone()
      .multiplyScalar(Math.cos(tp.angle))
      .addScaledVector(ortho2, Math.sin(tp.angle))
      .normalize();
    const zAxis = new THREE.Vector3().crossVectors(radialDir, axis).normalize();

    const thorn = new THREE.Mesh(thornGeo, thornMaterial);
    thorn.name = `Thorn_${idx}`;
    thorn.position.copy(pt).addScaledVector(radialDir, stemRadius * 0.9);
    const basis = new THREE.Matrix4().makeBasis(radialDir, axis, zAxis);
    thorn.quaternion.setFromRotationMatrix(basis);
    thorn.scale.setScalar(tp.scale);
    thorn.castShadow = true;
    thorn.receiveShadow = true;
    group.add(thorn);
  });

  // === Glossy Dark-Green Foliage + Coppery-Reddish-Purple Young Upper Leaf ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    isYoung: boolean;
    seed: number;
  }[] = [
    { t: 0.27, azimuth: 1.05, pitch: -0.22, scale: 0.9, leaflets: 3, isYoung: true, seed: 19581 },
    { t: 0.5, azimuth: 2.86, pitch: -0.2, scale: 1.08, leaflets: 5, isYoung: false, seed: 19582 },
    { t: 0.74, azimuth: -1.32, pitch: -0.18, scale: 1.0, leaflets: 5, isYoung: false, seed: 19583 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createCompoundLeaf(
      node.leaflets,
      node.scale,
      node.isYoung ? youngLeafMaterial : leafMaterial,
      stemMaterial,
      node.seed,
      geometries
    );
    built.group.name = `CompoundLeaf_${idx}`;
    built.group.position.copy(pt);
    built.group.rotation.order = 'YXZ';
    built.group.rotation.y = node.azimuth;
    built.group.rotation.x = node.pitch;
    group.add(built.group);

    leafCollisionNodes.push({
      group: built.group,
      basePitch: node.pitch,
      baseAzimuth: node.azimuth,
      leaflets: built.leaflets,
    });
  });

  let lastStats: CollisionStats = {
    petalAdjustments: 0,
    petalMaxPush: 0,
    sepalAdjustments: 0,
    sepalMaxPush: 0,
    stamenClamped: 0,
    leafAdjustments: 0,
  };

  let currentBloom = clamp01(initialBloom);

  function setBloom(bloom: number): void {
    currentBloom = clamp01(bloom);
    const headStats = head.updateHead(currentBloom);

    group.updateMatrixWorld(true);
    const leafAdjustments = resolveLeafCollisions(
      leafCollisionNodes,
      stemCurve,
      stemRadius,
      flowerHead,
      flowerCollisionMeshes
    );

    lastStats = {
      ...headStats,
      leafAdjustments,
    };
  }

  setBloom(currentBloom);

  return {
    group,
    setBloom,
    getBloom: () => currentBloom,
    getCollisionStats: () => ({ ...lastStats }),
    dispose: () => {
      head.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
