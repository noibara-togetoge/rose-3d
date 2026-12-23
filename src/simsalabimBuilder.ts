import * as THREE from 'three';
import {
  createSimsalabimLeafTextures,
  createSimsalabimPetalTextures,
} from './simsalabimTextures';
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

interface SimsalabimPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  isInner: boolean;
  layerOrder: number; // 0 (innermost) -> 1 (outermost)
  angle: number;
  widthScale: number;
  heightScale: number;
  notchStrength: number;
  twistSign: number;
  rufflePhase: number;
  ruffleFreq: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
  asymBias: number;
  mirrorU: boolean;
  blushAffinity: number; // how much soft pink tone emerges at late bloom (photo 3)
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

interface StigmaSpec {
  angle: number;
  radius: number;
  domeY: number;
  scale: number;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const SPINE_SAMPLES = 44;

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
 * Broadly obovate, gently ruffled single-to-semi-double petal silhouette for
 * Kordes 'Simsalabim!' (シムサラビン！):
 * - Slender white-eyed basal claw expanding rapidly into full, airy rounded cheeks
 * - Soft organic wavy upper margin with a subtle shallow central dimple (photos 1, 2 & 3)
 */
function evalSimsalabimPetalCoords(
  s: number,
  v: number,
  notchStrength: number,
  rufflePhase: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.495));
  const notchDip = Math.exp(-s2 * 13.5) * notchStrength;
  const edgeScallop =
    (Math.sin(s * Math.PI * 2.8 + rufflePhase) * 0.026 +
      Math.cos(s * Math.PI * 4.9 - rufflePhase * 0.6) * 0.014) *
    (1 - s2 * 0.55);

  const rimY = Math.max(
    0.15,
    0.15 + 0.85 * Math.pow(cosTerm, 0.54) - notchDip + edgeScallop
  );
  const lobeProfile = Math.sin(s * Math.PI * 0.65) / Math.sin(Math.PI * 0.65);
  const rimX = lobeProfile * (0.87 + 0.13 * Math.cos(s * Math.PI * 0.48));

  const vEff = v * rimY;
  const topRound = 1 - Math.pow(smoothstep(0.74, 1.0, v), 1.8) * 0.1 * s2;
  const xNorm = lerp(s * 0.25, rimX * topRound, Math.pow(v, 0.55));
  return { xNorm, vEff };
}

function createSimsalabimPetalGeometry(
  notchStrength: number,
  rufflePhase: number,
  mirrorU: boolean,
  segsU: number,
  segsV: number
): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const { xNorm, vEff } = evalSimsalabimPetalCoords(s, v, notchStrength, rufflePhase);
      const idx = j * cols + i;
      const rawU = 0.5 + xNorm * 0.48;
      uvs[idx * 2] = clamp01(mirrorU ? 1 - rawU : rawU);
      uvs[idx * 2 + 1] = clamp01(vEff);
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
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  return geo;
}

const spineYBuf = new Float32Array(SPINE_SAMPLES + 1);
const spineZBuf = new Float32Array(SPINE_SAMPLES + 1);
const spinePhiBuf = new Float32Array(SPINE_SAMPLES + 1);
const _tmpColor = new THREE.Color();

/**
 * Updates one of Kordes 'Simsalabim!' (シムサラビン！) wavy single-to-semi-double petals:
 * - bloom = 0.00..0.15: Plump, charming ovoid striped red-and-white bud tucked inside slender
 *   pointed green sepals (photo 2 lower-center buds!).
 * - bloom = 0.35..0.55: Cupped red-and-white striped goblet unfolding around the snowy white eye
 *   and bright golden stamen cluster (photo 2 right & left!).
 * - bloom = 0.70..0.85: Classic wide airy ruffled saucer (6-7 cm medium bloom) showing off its
 *   magic irregular crimson-and-white brushstrokes & white center eye (photo 1!).
 * - bloom = 0.90..1.00: Wide buoyant full bloom where white zones warm softly toward cheerful
 *   candy-blush pink with crimson splashes (photo 3!).
 */
function updateSimsalabimPetalGeometryAndColor(petal: SimsalabimPetalData, bloom: number): void {
  const {
    mesh,
    isInner,
    layerOrder,
    widthScale,
    heightScale,
    notchStrength,
    twistSign,
    rufflePhase,
    ruffleFreq,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    asymBias,
    blushAffinity,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const colAttr = mesh.geometry.getAttribute('color') as THREE.BufferAttribute;
  const posArr = posAttr.array as Float32Array;
  const colArr = colAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const openCurve = smoothstep(0.0, 0.72, bloom);
  const wideFlare = smoothstep(0.64, 1.0, bloom);
  const latePinkShift = smoothstep(0.76, 1.0, bloom) * blushAffinity;

  // Calibrated to ~6.5 cm medium bloom (rawDiam ~1.92 world units at scale 1.0)
  // Inner semi-double accent petals are delightfully smaller & more buoyant (photo 1 & 2!)
  const innerHeightMul = isInner ? 0.76 : 1.0;
  const innerWidthMul = isInner ? 0.72 : 1.0;
  const height = 0.9 * innerHeightMul * heightScale * lerp(0.72, 1.03, Math.pow(bloom, 0.64));
  const maxHalfWidth =
    0.58 * innerWidthMul * widthScale * lerp(0.68, 1.02, Math.pow(bloom, 0.58));

  // Imbricate radial & vertical staggering prevents Z-fighting while keeping the snowy white eye
  // completely seamless around the stamen crown (zero green receptacle gap showing through!)
  const rBase =
    lerp(0.068, isInner ? 0.088 : 0.112, openCurve) +
    layerOrder * lerp(0.026, 0.014, openCurve) +
    radialJitter;
  const yBase =
    lerp(0.048, isInner ? 0.046 : 0.028, openCurve) -
    layerOrder * lerp(0.008, 0.015, openCurve);

  // Spine tilt:
  // Inner semi-double accent petals tilt slightly more upright & playfully cupped than outer 5!
  const budTilt = 0.11 + layerOrder * 0.055;
  const saucerTilt = isInner ? 0.96 : 1.28;
  const fullTilt = isInner ? 1.24 : 1.56;
  const tilt =
    lerp(lerp(budTilt, saucerTilt, openCurve), fullTilt, wideFlare) +
    tiltJitter * (0.25 + 0.75 * bloom);

  const bellyBulgeAngle = lerp(0.3, 0.05, openCurve);
  const upperInwardCup =
    lerp(1.1, isInner ? 0.42 : 0.24, Math.pow(bloom, 0.62)) * (1 - wideFlare * 0.6);
  const baseLipCurl = lerp(0.0, isInner ? 0.12 : 0.18, openCurve) + wideFlare * 0.22;

  const baseCupRadius =
    lerp(0.22, isInner ? 0.92 : 1.38, Math.pow(bloom, 0.72)) + wideFlare * 0.45;

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.08, 0.94, vv), 1.08);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.56, 1.0, vv), 1.45);
    return tilt + belly - cupIn + lipOut;
  };

  for (let k = 0; k <= SPINE_SAMPLES; k++) {
    const vv = k * dv;
    spinePhiBuf[k] = evalPhi(vv);
    spineYBuf[k] = curY;
    spineZBuf[k] = curZ;
    if (k < SPINE_SAMPLES) {
      const phiMid = evalPhi(vv + dv * 0.5);
      curY += Math.cos(phiMid) * segLen;
      curZ += Math.sin(phiMid) * segLen;
    }
  }

  const maxWrapAngle = lerp(1.28, 0.52, openCurve);
  const spiralBudTwist = 0.36 * twistSign * (1 - smoothstep(0.0, 0.56, bloom));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const { xNorm, vEff } = evalSimsalabimPetalCoords(s, v, notchStrength, rufflePhase);

      const fIdx = clamp01(vEff) * SPINE_SAMPLES;
      const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
      const frac = fIdx - k0;
      const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
      const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
      const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

      const normY = -Math.sin(phi);
      const normZ = Math.cos(phi);

      const cupRadius = baseCupRadius + vEff * lerp(0.04, 0.44, openCurve);
      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.86 + 0.14 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = lerp(Math.sin(thetaWrap) * cupRadius, arc, openCurve * 0.38);

      const cupVertFade = smoothstep(0.05, 0.34, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.95, isInner ? 0.42 : 0.28, openCurve) *
        cupVertFade;

      // Neat rounded ovoid bud closure at bloom = 0
      const budDomeHug = Math.pow(smoothstep(0.28, 1.0, vEff), 1.05) * (1 - openCurve) * 0.62;
      px *= 1 - budDomeHug;

      px += asymBias * vEff * maxHalfWidth * 0.06;

      // Buoyant fluttery ruffled margins characteristic of Simsalabim! (photos 1, 2 & 3)
      const edgeMask = Math.pow(v, 1.38) * smoothstep(0.24, 0.84, vEff);
      const wave =
        (Math.sin(s * ruffleFreq + rufflePhase + vEff * 2.0) * 0.68 +
          Math.cos(s * ruffleFreq * 1.85 - rufflePhase * 0.9 + vEff * 2.4) * 0.32) *
        ruffleAmp *
        edgeMask *
        lerp(0.12, 1.25, openCurve);

      const normalDisp = cupDepth + wave;

      let finalX = px;
      let finalY = spineY + normY * normalDisp;
      let finalZ = spineZ + normZ * normalDisp;

      const twistAngle = spiralBudTwist * vEff;
      if (Math.abs(twistAngle) > 1e-5) {
        const cosTw = Math.cos(twistAngle);
        const sinTw = Math.sin(twistAngle);
        const tx = finalX * cosTw - finalZ * sinTw;
        const tz = finalX * sinTw + finalZ * cosTw;
        finalX = tx;
        finalZ = tz;
      }

      const vIdx = j * cols + i;
      const pIdx = vIdx * 3;
      posArr[pIdx] = finalX;
      posArr[pIdx + 1] = finalY + yBase;
      posArr[pIdx + 2] = finalZ + rBase;

      // === Dynamic Per-Vertex Shading ===
      // Keeps the snow-white basal eye luminous, adds subtle throat depth, and gently shifts
      // upper blade toward cheerful blush-pink at late bloom (photo 3!)
      let r = 0.96;
      let g = 0.95;
      let b = 0.955;

      // Crisp clean snowy-white center eye glow
      const eyeGlow = Math.exp(-Math.pow(vEff / 0.22, 1.8));
      r = lerp(r, 0.99, eyeGlow * 0.55);
      g = lerp(g, 0.985, eyeGlow * 0.55);
      b = lerp(b, 0.975, eyeGlow * 0.48);

      // Gentle rosy-blush shift on upper blade as bloom matures (Kordes photo 3!)
      const upperBlade = smoothstep(0.28, 0.94, vEff);
      const pinkAmt = latePinkShift * upperBlade;
      r = lerp(r, 0.99, pinkAmt * 0.35);
      g = lerp(g, 0.84, pinkAmt * 0.45);
      b = lerp(b, 0.9, pinkAmt * 0.34);

      // Soft crevice shadow where inner/outer petals overlap
      const overlapShade = lerp(0.86, 1.0, smoothstep(0.05, 0.55, vEff));
      const rimGlow = smoothstep(0.7, 0.99, v) * (0.76 + 0.24 * (1 - absS * 0.3));
      r *= lerp(overlapShade, 1.0, 0.55);
      g *= lerp(overlapShade, 1.0, 0.36);
      b *= lerp(overlapShade, 1.0, 0.4);

      r = lerp(r, 1.0, rimGlow * 0.24);
      g = lerp(g, 0.97, rimGlow * 0.2);
      b = lerp(b, 0.98, rimGlow * 0.22);

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[pIdx] = _tmpColor.r;
      colArr[pIdx + 1] = _tmpColor.g;
      colArr[pIdx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

function getSimsalabimReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.048, -0.56),
    new THREE.Vector2(0.066, -0.42),
    new THREE.Vector2(0.112, -0.3),
    new THREE.Vector2(0.175, -0.18),
    new THREE.Vector2(0.195, -0.09),
    new THREE.Vector2(0.16, -0.028),
    new THREE.Vector2(0.115, -0.004),
    new THREE.Vector2(0.055, 0.004),
    new THREE.Vector2(0.0, 0.002),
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

/**
 * Slender, crisply pointed bright-green sepals (photo 2 buds show iconic pointed sepal whiskers
 * extending slightly past the plump striped ovoid bud and flaring outward cleanly when open!).
 */
function updateSepalGeometry(sepal: SepalData, bloom: number): void {
  const { mesh, lengthScale, widthScale, curlJitter, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const length = 0.92 * lengthScale;
  const maxHalfW = 0.11 * widthScale;

  const baseTilt = lerp(0.18, 2.38, Math.pow(bloom, 0.62));
  const extraCurl = lerp(0.12, 1.05, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 1.08) * (0.54 + 0.56 * Math.sin(Math.pow(v, 0.68) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.48) / 0.07, 2)) * 0.22;
    const halfW =
      maxHalfW *
      (lerp(0.48, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.45) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.15) * 0.036 * lerp(0.22, 1.0, bloom);

    const urnR = lerp(0.215, 0.225, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.82) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.18, bloom);
    const spineY =
      lerp(-0.11, -0.09, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.22, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.016 * (1 - v * 0.6);
      const cup = -s * s * 0.028 * (1 - v * 0.45);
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

function createSerratedLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 16;
  const segsV = 36;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  const teethCount = 11 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.03;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.82) * Math.PI), 0.72);
    const tipSharp = 1 - Math.pow(smoothstep(0.7, 1.0, v), 1.85) * 0.18;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.88, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.74 ? Math.pow(frac / 0.74, 0.9) : (1 - frac) / 0.26;
    const serration = 1 + (saw - 0.35) * 0.105 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.7) * length * 0.2 + Math.sin(v * Math.PI) * length * 0.038;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.32;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.04 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.5 + seed) * width * 0.012 * toothMask;

      const py = archY + vFold + marginDroop + edgeWave;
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

  const rachisLen = (leafletCount === 5 ? 1.38 : 0.92) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.12 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.1 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 14, 0.02 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createSerratedLeafletGeometry(0.22 * scale, 0.068 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.02 * scale, 0.01 * scale, 0.042 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createSerratedLeafletGeometry(0.88 * scale, 0.56 * scale, seed + 1);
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
      const lGeo = createSerratedLeafletGeometry(
        0.68 * scale * latScale,
        0.45 * scale * latScale,
        seed + 20 + pairIdx * 10 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.02 * scale, pt.y, pt.z);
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
  const segsV = 10;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.35);
    const radY = 0.062 * radiusFactor;
    const radZ = 0.024 * radiusFactor;
    const cx = v * 0.12;
    const cy = -Math.pow(v, 2.02) * 0.082;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const a = u * Math.PI * 2;
      const px = cx;
      const py = cy + Math.sin(a) * radY;
      const pz = Math.cos(a) * radZ;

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

interface SimsalabimMaterials {
  petalVariants: THREE.MeshPhysicalMaterial[];
  leafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  sepalMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  filamentMat: THREE.MeshPhysicalMaterial;
  antherMat: THREE.MeshPhysicalMaterial;
  stigmaMat: THREE.MeshPhysicalMaterial;
  discMat: THREE.MeshStandardMaterial;
  dispose: () => void;
}

function createSimsalabimMaterials(maxAnisotropy: number): SimsalabimMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalVariants: THREE.MeshPhysicalMaterial[] = [];
  for (let v = 0; v < 4; v++) {
    const tex = createSimsalabimPetalTextures(maxAnisotropy, {
      variant: v as 0 | 1 | 2 | 3,
      seedOffset: v * 41,
    });
    textureSets.push(tex);

    const mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: tex.map,
      bumpMap: tex.bumpMap,
      bumpScale: 0.013,
      roughnessMap: tex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#420816'),
      emissiveIntensity: 0.022,
      sheen: 0.24,
      sheenColor: new THREE.Color('#f4a8bc'),
      sheenRoughness: 0.62,
      clearcoat: 0.025,
      clearcoatRoughness: 0.6,
      side: THREE.DoubleSide,
    });
    petalVariants.push(mat);
    materials.push(mat);
  }

  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createSimsalabimLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(sepalTextures, leafTextures, stemTextures);

  // Kordes ADR ultra-glossy deep dark emerald foliage (照り葉 — matches all 3 photos!)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d6e6cc'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.48,
    clearcoatRoughness: 0.22,
    specularIntensity: 0.54,
    specularColor: new THREE.Color('#e2f0d4'),
    reflectivity: 0.45,
    sheen: 0.1,
    sheenColor: new THREE.Color('#3b6e32'),
    sheenRoughness: 0.65,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d4e8c4'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.009,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.16,
    clearcoatRoughness: 0.44,
    reflectivity: 0.28,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#cfe4ba'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.14,
    clearcoatRoughness: 0.48,
    reflectivity: 0.22,
    sheen: 0.22,
    sheenColor: new THREE.Color('#c8deb8'),
    sheenRoughness: 0.78,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#743c44'),
    roughness: 0.4,
    metalness: 0.02,
    clearcoat: 0.26,
    clearcoatRoughness: 0.34,
  });
  materials.push(thornMaterial);

  // Delicate bright golden-yellow bee-friendly stamens (Kordes Nectargarden® star!)
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f4d862'),
    emissive: new THREE.Color('#4c3808'),
    emissiveIntensity: 0.2,
    roughness: 0.48,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#5c3e08'),
    emissiveIntensity: 0.24,
    roughness: 0.74,
    metalness: 0.0,
    sheen: 0.65,
    sheenColor: new THREE.Color('#fff0a8'),
    sheenRoughness: 0.48,
  });
  materials.push(antherMat);

  const stigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d8dc76'),
    emissive: new THREE.Color('#34380c'),
    emissiveIntensity: 0.18,
    roughness: 0.46,
    metalness: 0.0,
  });
  materials.push(stigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d2c26e'),
    emissive: new THREE.Color('#362c0c'),
    emissiveIntensity: 0.16,
    roughness: 0.82,
    metalness: 0.0,
  });
  materials.push(discMat);

  return {
    petalVariants,
    leafMaterial,
    stemMaterial,
    sepalMaterial,
    thornMaterial,
    filamentMat,
    antherMat,
    stigmaMat,
    discMat,
    dispose: () => {
      materials.forEach((m) => m.dispose());
      textureSets.forEach((t) => t.dispose());
    },
  };
}

interface SimsalabimHeadLod {
  segsU: number;
  segsV: number;
  sepalSegsU: number;
  sepalSegsV: number;
  stamenCount: number;
  stigmaCount: number;
  shellCols: number;
  shellRows: number;
  lowPolyStamen: boolean;
  seed?: number;
  petalCount?: number; // 5 (pure single) .. 8 (airy semi-double, matches photos 1-3!)
  variantBias?: number;
}

function buildSimsalabimFlowerHead(mats: SimsalabimMaterials, lod: SimsalabimHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'SimsalabimFlowerHead';

  const rng = mulberry32(lod.seed ?? 20230519);
  const petals: SimsalabimPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  const totalPetals = lod.petalCount ?? 7; // 5 broad main petals + 2 playful inner accent petals!
  const innerCount = Math.max(0, totalPetals - 5);
  const outerCount = 5;

  // Build inner accent petals first (so shellBuffer registers them inside outer 5!)
  for (let i = 0; i < totalPetals; i++) {
    const isInner = i < innerCount;
    const layerOrder = i / Math.max(1, totalPetals - 1);
    const angle = isInner
      ? (i / Math.max(1, innerCount)) * Math.PI * 2 + 0.55 + (rng() - 0.5) * 0.42
      : ((i - innerCount) / outerCount) * Math.PI * 2 + (rng() - 0.5) * 0.14;

    const notchStrength = 0.025 + rng() * 0.04;
    const rufflePhase = rng() * Math.PI * 2;
    const mirrorU = rng() < 0.5;

    // Pick a distinct chimerical stripe texture per petal so every single petal is unique!
    const bias = lod.variantBias ?? 0;
    const vIdx = (Math.floor(rng() * 4) + i + bias) % 4;

    const geo = createSimsalabimPetalGeometry(notchStrength, rufflePhase, mirrorU, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalVariants[vIdx]);
    mesh.name = `SimsalabimPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      isInner,
      layerOrder,
      angle,
      widthScale: 0.93 + rng() * 0.14,
      heightScale: 0.94 + rng() * 0.12,
      notchStrength,
      twistSign: 1,
      rufflePhase,
      ruffleFreq: 3.2 + rng() * 2.4,
      ruffleAmp: 0.038 + rng() * 0.03,
      tiltJitter: (rng() - 0.5) * 0.13,
      radialJitter: (rng() - 0.5) * 0.008,
      asymBias: (rng() - 0.5) * 1.8,
      mirrorU,
      blushAffinity: 0.5 + rng() * 0.5,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getSimsalabimReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 14 : 26);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.145, 0.115, 0.055, lod.lowPolyStamen ? 12 : 22);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, 0.014, 0);
  flowerHead.add(discMesh);

  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  // Compact, tidy, luminous golden stamen crown framed by the pure snow-white eye!
  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.14,
      ringFrac: frac,
      height: lerp(0.125, 0.19, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.09,
      antherScale: 0.85 + rng() * 0.3,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0038,
    0.0062,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.015, 0)
    : new THREE.CapsuleGeometry(0.013, 0.016, 5, 8);
  antherGeo.scale(1.18, 0.82, 0.96);
  geometries.push(antherGeo);

  const filamentInst = new THREE.InstancedMesh(filamentGeo, mats.filamentMat, STAMEN_COUNT);
  filamentInst.name = 'StamenFilaments';
  stamenGroup.add(filamentInst);

  const antherInst = new THREE.InstancedMesh(antherGeo, mats.antherMat, STAMEN_COUNT);
  antherInst.name = 'StamenAnthers';
  stamenGroup.add(antherInst);

  const STIGMA_COUNT = lod.stigmaCount;
  const stigmaSpecs: StigmaSpec[] = [];
  for (let i = 0; i < STIGMA_COUNT; i++) {
    const f = i / Math.max(1, STIGMA_COUNT);
    stigmaSpecs.push({
      angle: i * GOLDEN_ANGLE * 1.1,
      radius: Math.sqrt(f) * 0.068,
      domeY: 0.056 + (1 - f) * 0.036,
      scale: 0.85 + rng() * 0.32,
    });
  }
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.014, 0)
    : new THREE.SphereGeometry(0.014, 8, 6);
  stigmaGeo.scale(1.05, 0.78, 1.05);
  geometries.push(stigmaGeo);

  const stigmaInst = new THREE.InstancedMesh(stigmaGeo, mats.stigmaMat, STIGMA_COUNT);
  stigmaInst.name = 'PistilStigmas';
  stamenGroup.add(stigmaInst);

  const sepals: SepalData[] = [];
  for (let i = 0; i < 5; i++) {
    const angle = (i / 5) * Math.PI * 2 + 0.34;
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
      curlJitter: (rng() - 0.5) * 0.16,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.14, lod.shellCols, lod.shellRows, -0.4, 1.3);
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
  const antherCol = new THREE.Color();

  function updateStamensAndPistils(bloom: number, buffer: SphericalShellBuffer): number {
    const stamenSpread = smoothstep(0.18, 0.82, bloom);
    const heightScale = lerp(0.58, 1.0, smoothstep(0.08, 0.72, bloom));
    // Anthers glow bright lemon-gold in fresh bloom (photo 3) and deepen gently to warm amber-gold (photo 1 & 2)
    const matureAmber = smoothstep(0.55, 0.96, bloom);
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.14;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.048, lerp(0.068, 0.135, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.036;

      const lean =
        lerp(0.08, lerp(0.24, 0.62, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.05, innerBound - 0.02);
        if (tipRad > maxAllowed) {
          const shrink = Math.max(0.28, maxAllowed / tipRad);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.55, 1.0, stamenSpread));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);

      const sh = sp.colorShade;
      antherCol.setRGB(
        lerp(lerp(0.95, 1.0, sh), lerp(0.76, 0.88, sh), matureAmber * 0.45),
        lerp(lerp(0.78, 0.9, sh), lerp(0.52, 0.68, sh), matureAmber * 0.5),
        lerp(lerp(0.24, 0.42, sh), lerp(0.18, 0.3, sh), matureAmber * 0.4),
        THREE.SRGBColorSpace
      );
      antherInst.setColorAt(i, antherCol);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;
    if (antherInst.instanceColor) antherInst.instanceColor.needsUpdate = true;

    for (let i = 0; i < STIGMA_COUNT; i++) {
      const sg = stigmaSpecs[i];
      const bx = Math.sin(sg.angle) * sg.radius;
      const bz = Math.cos(sg.angle) * sg.radius;
      dummyPos.set(bx, sg.domeY, bz);
      dummyQuat.identity();
      dummyScale.setScalar(sg.scale * lerp(0.7, 1.0, stamenSpread));
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    shellBuffer.setMode(b > 0.48 ? 'spherical' : 'cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.006);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateSimsalabimPetalGeometryAndColor(p, b);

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
          0.01,
          b < 0.48 ? 0.16 : 0.12,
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
          i < 3,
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
        0.014,
        0.38,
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

export function createSimsalabimPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createSimsalabimMaterials(maxAnisotropy);
  let stageCounter = 0;
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const idx = stageCounter++;
      // Vary petal count (5..8) & stripe seed across compiled stages so every potted cluster
      // showcases Simsalabim!'s joyful magical diversity!
      const petalCounts = [6, 7, 8, 5, 7, 6];
      const built = buildSimsalabimFlowerHead(mats, {
        segsU: 13,
        segsV: 13,
        sepalSegsU: 5,
        sepalSegsV: 10,
        stamenCount: 34,
        stigmaCount: 10,
        shellCols: 84,
        shellRows: 64,
        lowPolyStamen: true,
        seed: 20230519 + idx * 7919,
        petalCount: petalCounts[idx % petalCounts.length],
        variantBias: idx,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.52
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Kordes 'Simsalabim!' (シムサラビン！) cut-flower spray:
 * - A joyful 6-bloom corymb cluster (1 primary hero bloom + 3 companion blooms at staggered stages
 *   + 2 plump striped red-and-white buds with crisp pointed green sepals — photos 1, 2 & 3!)
 * - Every single bloom & petal has a unique irregular crimson-and-white brushstroke/splash pattern
 *   radiating from a pure snowy-white eye and golden bee-friendly stamen crown!
 * - Deep emerald high-gloss ADR foliage (照り葉) on a supple floribunda cane.
 */
export function buildSimsalabimRose(maxAnisotropy = 8, initialBloom = 0.76): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'SimsalabimRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createSimsalabimMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  // === Primary Hero Bloom (center-front, ~6.5 cm true-to-scale diameter) ===
  const heroHead = buildSimsalabimFlowerHead(mats, {
    segsU: 20,
    segsV: 20,
    sepalSegsU: 7,
    sepalSegsV: 14,
    stamenCount: 64,
    stigmaCount: 16,
    shellCols: 128,
    shellRows: 104,
    lowPolyStamen: false,
    seed: 20230519,
    petalCount: 7,
    variantBias: 0,
  });
  heroHead.flowerHead.position.set(0.0, 0.72, 0.14);
  heroHead.flowerHead.rotation.set(0.24, 0.12, -0.06);
  heroHead.flowerHead.updateMatrix();
  group.add(heroHead.flowerHead);

  const receptacleJoin = new THREE.Vector3(0, -0.52, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Main Floribunda Spray Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.02, -0.62, receptacleJoin.z - 0.04),
    new THREE.Vector3(-0.04, -1.72, 0.02),
    new THREE.Vector3(-0.14, -2.92, 0.08),
    new THREE.Vector3(-0.19, -3.95, 0.1),
  ]);
  const stemRadius = 0.058;
  const stemGeo = new THREE.TubeGeometry(stemCurve, 48, stemRadius, 14, false);
  geometries.push(stemGeo);
  const stemMesh = new THREE.Mesh(stemGeo, stemMaterial);
  stemMesh.name = 'Stem';
  stemMesh.castShadow = true;
  stemMesh.receiveShadow = true;
  group.add(stemMesh);

  const bottomPt = stemCurve.getPoint(1);
  const bottomTan = stemCurve.getTangent(1);
  const capGeo = new THREE.CircleGeometry(stemRadius * 0.98, 14);
  geometries.push(capGeo);
  const capMat = new THREE.MeshStandardMaterial({ color: '#94aa74', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Companion Spray Blooms & Striped Buds (Corymb Cluster — photos 1 & 2!) ===
  interface CompanionSpec {
    attachT: number;
    offset: THREE.Vector3;
    rot: THREE.Euler;
    scale: number;
    bloomMul: number;
    bloomOffset: number;
    petalCount: number;
    seed: number;
    variantBias: number;
  }

  const companionSpecs: CompanionSpec[] = [
    // Upper-left lush semi-double companion (late-bloom blush-pink & crimson splash, photo 3!)
    {
      attachT: 0.17,
      offset: new THREE.Vector3(-1.38, 0.92, -0.46),
      rot: new THREE.Euler(0.32, -0.38, 0.36),
      scale: 0.94,
      bloomMul: 1.06,
      bloomOffset: 0.08,
      petalCount: 8,
      seed: 20230601,
      variantBias: 3,
    },
    // Upper-right crisp single-5 companion (bold crimson & white rays, photo 1!)
    {
      attachT: 0.21,
      offset: new THREE.Vector3(1.32, 0.86, -0.34),
      rot: new THREE.Euler(0.28, 0.44, -0.34),
      scale: 0.92,
      bloomMul: 0.92,
      bloomOffset: 0.02,
      petalCount: 5,
      seed: 20230615,
      variantBias: 1,
    },
    // Back-center cupped opening bloom (photo 2 right!)
    {
      attachT: 0.14,
      offset: new THREE.Vector3(0.18, 1.38, -1.16),
      rot: new THREE.Euler(-0.18, 0.82, -0.14),
      scale: 0.88,
      bloomMul: 0.64,
      bloomOffset: 0.0,
      petalCount: 7,
      seed: 20230629,
      variantBias: 2,
    },
    // Lower-right charming striped ovoid bud with pointed green sepals (photo 2!)
    {
      attachT: 0.25,
      offset: new THREE.Vector3(0.96, 0.08, 0.56),
      rot: new THREE.Euler(0.42, 0.26, -0.32),
      scale: 0.72,
      bloomMul: 0.22,
      bloomOffset: 0.0,
      petalCount: 6,
      seed: 20230711,
      variantBias: 0,
    },
    // Lower-left tight striped bud (photo 2!)
    {
      attachT: 0.28,
      offset: new THREE.Vector3(-1.02, 0.16, 0.42),
      rot: new THREE.Euler(0.38, -0.34, 0.3),
      scale: 0.66,
      bloomMul: 0.12,
      bloomOffset: 0.0,
      petalCount: 6,
      seed: 20230723,
      variantBias: 1,
    },
  ];

  const companions: {
    head: ReturnType<typeof buildSimsalabimFlowerHead>;
    bloomMul: number;
    bloomOffset: number;
  }[] = [];
  const allFlowerCollisionMeshes: THREE.Mesh[] = [...heroHead.flowerCollisionMeshes];

  companionSpecs.forEach((spec, idx) => {
    const subHead = buildSimsalabimFlowerHead(mats, {
      segsU: 15,
      segsV: 15,
      sepalSegsU: 5,
      sepalSegsV: 11,
      stamenCount: 44,
      stigmaCount: 12,
      shellCols: 96,
      shellRows: 76,
      lowPolyStamen: false,
      seed: spec.seed,
      petalCount: spec.petalCount,
      variantBias: spec.variantBias,
    });
    subHead.flowerHead.name = `SimsalabimCompanion_${idx}`;
    subHead.flowerHead.position.copy(spec.offset);
    subHead.flowerHead.rotation.copy(spec.rot);
    subHead.flowerHead.scale.setScalar(spec.scale);
    subHead.flowerHead.updateMatrix();
    group.add(subHead.flowerHead);

    const joinPt = new THREE.Vector3(0, -0.5, 0).applyMatrix4(subHead.flowerHead.matrix);
    const stemAttach = stemCurve.getPoint(spec.attachT);
    const midPt = stemAttach
      .clone()
      .lerp(joinPt, 0.5)
      .add(new THREE.Vector3(spec.offset.x * 0.16, -0.06, spec.offset.z * 0.16));
    const pedCurve = new THREE.CatmullRomCurve3([stemAttach, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 18, 0.028 * spec.scale + 0.008, 10, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `Pedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);

    companions.push({
      head: subHead,
      bloomMul: spec.bloomMul,
      bloomOffset: spec.bloomOffset,
    });
    allFlowerCollisionMeshes.push(...subHead.flowerCollisionMeshes);
  });

  // === Standard Compact Rose Thorns ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.34, angle: 0.7, scale: 0.88 },
    { t: 0.5, angle: 2.85, scale: 0.94 },
    { t: 0.66, angle: -1.1, scale: 0.98 },
    { t: 0.82, angle: 1.5, scale: 0.92 },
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

  // === Glossy Deep-Emerald Kordes ADR Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.32, azimuth: 0.85, pitch: -0.18, scale: 0.92, leaflets: 3, seed: 13301 },
    { t: 0.48, azimuth: -1.95, pitch: -0.16, scale: 1.04, leaflets: 5, seed: 13402 },
    { t: 0.66, azimuth: 2.55, pitch: -0.14, scale: 1.08, leaflets: 5, seed: 13503 },
    { t: 0.82, azimuth: -0.45, pitch: -0.12, scale: 0.94, leaflets: 5, seed: 13604 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createCompoundLeaf(
      node.leaflets,
      node.scale,
      leafMaterial,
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
    const headStats = heroHead.updateHead(currentBloom);

    for (const c of companions) {
      const subBloom = clamp01(currentBloom * c.bloomMul + c.bloomOffset * smoothstep(0.05, 0.5, currentBloom));
      c.head.updateHead(subBloom);
    }

    group.updateMatrixWorld(true);
    const leafAdjustments = resolveLeafCollisions(
      leafCollisionNodes,
      stemCurve,
      stemRadius,
      heroHead.flowerHead,
      allFlowerCollisionMeshes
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
      heroHead.dispose();
      companions.forEach((c) => c.head.dispose());
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
