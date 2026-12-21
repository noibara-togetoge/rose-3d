import * as THREE from 'three';
import {
  createSakuyaLeafTextures,
  createSakuyaPetalTextures,
} from './sakuyaTextures';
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

interface SakuyaPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (dainty elevated sakura-rose high center) -> 1 (outer pointed sakura-pink petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  tipPointiness: number;
  inwardFlickScale: number;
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
const PETAL_COUNT = 34;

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
 * Evaluates the radial half-width profile of a Rosa Orientis Mini
 * 'Konohanahime Sakuya' (木花姫 さくや) petal:
 * - Graceful, airy miniature-rose high-centered pointed form (剣弁高芯咲き・エレガント系)
 * - Inner petals (t -> 0) form a neat, slightly elevated rounded-pointed spiral spire
 * - Mid to outer petals (t -> 1) swell into delicate sakura-like shoulders and converge
 *   cleanly into a crisp, dainty pointed apex (ツンと尖る剣弁).
 */
function sakuyaPetalWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  const starFactor = smoothstep(0.24, 0.88, t);
  const peakV = lerp(0.64, 0.56, starFactor);
  const claw = lerp(0.16, 0.21, starFactor) * Math.pow(1 - vv, 2.4);

  if (vv <= peakV) {
    const f = vv / peakV;
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), lerp(0.46, 0.54, starFactor));
    return Math.max(0, claw + roundedRise * lerp(0.94, 1.02, starFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  // Inner spiral petals stay soft & neat; mid/outer petals sharpen cleanly into crisp 剣弁 points
  const power = lerp(0.48, 0.84, starFactor);
  const flank = Math.pow(1 - f, power);
  const crispTip = 1 - Math.pow(f, 2.8) * lerp(0.02, 0.1, starFactor);
  return Math.max(0, flank * crispTip * lerp(0.94, 1.02, starFactor));
}

/**
 * Creates a petal BufferGeometry with UVs and luminous sakura-pink vertex colors:
 * - Warm-cool balanced cherry-blossom translucency (never turns muddy gray in shadow)
 * - Deeper sakura-rose heart on inner high-centered whorls
 * - Ethereal pale sakura-pink outer whorls with a delicate pink kiss at the pointed apex
 */
function createSakuyaPetalGeometry(t: number, segsU: number, segsV: number): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  const innerZone = 1 - smoothstep(0.08, 0.48, t);
  const outerZone = smoothstep(0.58, 1.0, t);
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

      // Clean luminous base so the sakura-pink texture reads crystal-clear
      let r = lerp(0.97, 1.0, smoothstep(0.05, 0.6, v));
      let g = lerp(0.92, 0.99, smoothstep(0.05, 0.65, v));
      let b = lerp(0.95, 1.0, smoothstep(0.05, 0.65, v));

      // Deeper, glowing sakura-rose heart inside the elevated high center
      const heartDepth = innerZone * (1 - smoothstep(0.55, 0.96, v) * 0.52);
      r = lerp(r, 0.98, heartDepth);
      g = lerp(g, 0.80, heartDepth * 0.68);
      b = lerp(b, 0.89, heartDepth * 0.52);

      // Subtle cool sakura-blossom kiss at the pointed tip & upper folded shoulders
      const tipMask = smoothstep(0.66, 0.98, v) * (1 - absS * 0.45);
      const shoulderMask = smoothstep(0.48, 0.94, v) * smoothstep(0.45, 1.0, absS);
      const sakuraTip = (tipMask * 0.72 + shoulderMask * 0.35) * (0.4 + 0.6 * outerZone);
      r = lerp(r, 0.98, sakuraTip * 0.4);
      g = lerp(g, 0.84, sakuraTip * 0.46);
      b = lerp(b, 0.92, sakuraTip * 0.34);

      // Soft warm-rose claw AO (avoids cool gray inside the tight spiral throat)
      const clawAO = lerp(0.87, 1.0, smoothstep(0.0, 0.3, v));
      r *= lerp(clawAO, 1.0, 0.52);
      g *= lerp(clawAO, 1.0, 0.22);
      b *= lerp(clawAO, 1.0, 0.34);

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
 * Updates a 'Konohanahime Sakuya' petal's parametric geometry:
 *
 * Signature miniature-rose 剣弁高芯咲き (elegant high-centered pointed form):
 * - bloom = 0.0: Slender, dainty pointed sakura-pink bud neatly embraced by sepals.
 * - bloom = 0.58: Ideal '木花姫 さくや' exhibition silhouette —
 *     * Inner ~12 petals rise softly into a neat, slightly elevated high-centered spiral.
 *     * Mid & outer ~22 petals open with light, airy grace; their upper flanks roll cleanly
 *       outward to sculpt crisp 剣弁 points while the very tip flicks subtly inward/upward
 *       (「花芯が少し盛り上がり、花びらの先が内向きに跳ねるような可憐で軽やかな佇まい」).
 * - bloom = 1.0: High center gracefully opens to reveal dainty pale-gold stamens.
 */
function updateSakuyaPetalGeometry(petal: SakuyaPetalData, bloom: number): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    tipPointiness,
    inwardFlickScale,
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

  // Inner high-center cone (t = 0..0.42) vs outer airy pointed skirt (t = 0.36..1.0)
  const coneFactor = 1 - smoothstep(0.22, 0.52, t);
  const skirtFactor = smoothstep(0.32, 0.78, t);
  const starFactor = smoothstep(0.26, 0.86, t);
  const outerFactor = Math.pow(t, 1.0);

  // Inner high-center stays neatly elevated until bloom > 0.66, then opens smoothly
  const skirtOpen = Math.pow(bloom, 0.84);
  const coneOpen = smoothstep(0.66, 1.0, bloom);
  const openBlend = lerp(coneOpen, skirtOpen, smoothstep(0.16, 0.58, t));

  // Refined miniature-rose proportions (dainty, balanced height & graceful petal breadth)
  const height =
    lerp(0.92, 1.08, Math.pow(t, 0.88)) * heightScale * lerp(0.91, 1.04, bloom);
  const maxHalfWidth = lerp(0.34, 0.68, Math.pow(t, 0.66)) * widthScale;

  // Attachment ring on the slender miniature-rose receptacle dome
  const budRBase = lerp(0.032, 0.225, Math.pow(t, 1.18));
  const openRBase = lerp(0.165, 0.285, Math.pow(t, 1.05));
  const rBase =
    lerp(budRBase, openRBase, lerp(coneOpen, bloom, smoothstep(0.0, 0.5, t))) + radialJitter;

  // Gently elevated center spire (「花芯が少し盛り上がり」)
  const yBase =
    lerp(0.145, -0.04, Math.pow(t, 0.86)) -
    coneOpen * coneFactor * 0.08 -
    smoothstep(0.68, 1.0, bloom) * outerFactor * 0.028;

  // Spine tilt: upright dainty high center -> airy open skirt (never heavy or drooping)
  const budTilt = lerp(0.05, 0.3, Math.pow(t, 1.28));
  const exhibitionTilt =
    lerp(0.08, 0.52, smoothstep(0.0, 0.52, t)) +
    skirtFactor * lerp(0.24, 0.74, smoothstep(0.42, 1.0, t));
  const fullOpenTilt = lerp(0.74, 1.44, Math.pow(t, 0.84));

  const tiltStage1 = lerp(budTilt, exhibitionTilt, smoothstep(0.0, 0.62, bloom));
  const tilt =
    lerp(tiltStage1, fullOpenTilt, smoothstep(0.6, 1.0, bloom)) +
    tiltJitter * (0.3 + 0.7 * bloom);

  // Soft ovoid waist on inner cone + refined mid-blade poise + delicate outward flare
  // followed by Sakuya's signature gentle inward-upward tip flick!
  const bellyBulgeAngle = lerp(0.22, 0.12, skirtFactor) * lerp(1.0, 0.64, openBlend);
  const upperCupAngle = lerp(0.48, 0.18, skirtFactor) * lerp(1.05, 0.48, openBlend);
  const baseLipCurl =
    lerp(0.08, 0.52, Math.pow(t, 1.15)) * lerp(0.14, 0.94, openBlend);

  // Signature inward-upward flick right near the pointed apex (v = 0.78..1.0):
  // creates that lively, dainty cherry-blossom bounce where pointed petal tips perk gently inward!
  const tipInwardFlickAngle =
    lerp(0.12, 0.34, starFactor) *
    inwardFlickScale *
    smoothstep(0.18, 0.72, bloom) *
    (1 - smoothstep(0.86, 1.0, bloom) * 0.32);

  const baseCupRadius =
    lerp(0.19, 0.82, Math.pow(t, 0.96)) * lerp(0.85, 1.32, openBlend);

  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.1, 0.66, vv);
    const lipPhase = Math.pow(smoothstep(0.5, 0.94, vv), 1.55);
    const flickPhase = Math.pow(smoothstep(0.76, 1.0, vv), 1.45);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.4, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.85) +
      baseLipCurl * lipPhase -
      tipInwardFlickAngle * flickPhase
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
    const widthNorm = sakuyaPetalWidthProfile(v, t);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    const cupRadius = baseCupRadius + v * lerp(0.08, 0.28, t) * lerp(0.55, 1.28, openBlend);
    const maxWrapAngle = lerp(1.52, 0.68, outerFactor) * lerp(1.04, 0.68, openBlend);

    // Crisp, dainty rolled-back side shoulders that pinch the apex into a clean 剣弁 point
    const shoulderCurlV = Math.pow(smoothstep(0.42, 0.96, v), 1.48);
    const shoulderCurlStrength =
      lerp(0.04, 0.2, Math.pow(t, 0.9)) * lerp(0.22, 0.98, openBlend) * height;

    const apexMask = Math.pow(smoothstep(0.56, 1.0, v), 1.35);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;
      const smoothAbsS = Math.sqrt(s2 + 0.08) - Math.sqrt(0.08);

      // Refined central keel + perky pointed apex (剣弁の先端)
      const tipDome = Math.max(0, 1 - smoothAbsS * 1.18);
      const tipLift = apexMask * tipDome * tipPointiness * lerp(0.015, 0.04, starFactor) * height;

      const arc = s * halfW;
      const wrapScale = (0.78 + 0.22 * Math.sin(v * Math.PI * 0.9)) * (0.94 + cupJitter * 0.14);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, starFactor * 0.34 * lerp(0.3, 1.0, openBlend));

      const cupDepth = -(1 - Math.cos(thetaWrap)) * cupRadius * lerp(0.92, 0.48, outerFactor);

      // Neat ovoid pinch on inner spiral spire
      const conePinch = smoothstep(0.38, 1.0, v) * coneFactor * lerp(0.26, 0.03, coneOpen);
      px *= 1 - conePinch;

      // Delicate rolled-back shoulders framing the inward-flicked pointed apex
      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.55), starFactor * 0.62);
      const curlAngle =
        marginRollBlend * shoulderCurlV * lerp(0.24, 0.88, t) * lerp(0.22, 1.0, openBlend);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.6;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.68;

      // Subtle inward cupping at the very pointed tip (perks the sakura apex delicately inward)
      const tipInwardPull =
        -Math.pow(smoothstep(0.72, 1.0, v), 1.65) *
        tipDome *
        lerp(0.012, 0.042, starFactor) *
        inwardFlickScale *
        openBlend *
        height;

      // Whisper-light sakura edge undulation
      const edgeMask = Math.pow(v, 1.55) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 3.0 + rufflePhase + v * 1.9) *
        ruffleAmp *
        edgeMask *
        (0.4 + 0.6 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipInwardPull + ripple;
      const tangentOffset = tipLift - flankBack * 0.34;

      let finalX = px * (1 - curlAngle * 0.065 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Gentle spiral nesting in the high center
      const spiralTwist =
        twistOffset * v * lerp(0.9, 0.35, coneOpen) * (0.65 + 0.35 * coneFactor);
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

function getSakuyaReceptacleProfile(): THREE.Vector2[] {
  // Slender miniature-rose receptacle tapering cleanly into a delicate pedicel
  return [
    new THREE.Vector2(0.056, -0.72),
    new THREE.Vector2(0.072, -0.56),
    new THREE.Vector2(0.12, -0.42),
    new THREE.Vector2(0.22, -0.27),
    new THREE.Vector2(0.278, -0.145),
    new THREE.Vector2(0.262, -0.052),
    new THREE.Vector2(0.195, -0.005),
    new THREE.Vector2(0.075, 0.005),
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

  const length = 1.18 * lengthScale;
  const maxHalfW = 0.122 * widthScale;

  const baseTilt = lerp(0.22, 2.0, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.18, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.56 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.18;
    const halfW =
      maxHalfW *
      (lerp(0.45, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.042 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.275, 0.285, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.035, 0.2, bloom);
    const spineY =
      lerp(-0.155, -0.13, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.26, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.018 * (1 - v * 0.6);
      const cup = -s * s * 0.03 * (1 - v * 0.45);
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
  const segsU = 18;
  const segsV = 40;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  const teethCount = 10 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.028;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.84) * Math.PI), 0.76);
    const tipSharp = 1 - Math.pow(smoothstep(0.7, 1.0, v), 1.9) * 0.16;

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

      const px = s * halfW + asym * v * width * 0.35;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.038 * Math.sin(v * Math.PI);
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

  const rachisLen = (leafletCount === 5 ? 1.24 : 0.86) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.11 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.09 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 16, 0.018 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createSerratedLeafletGeometry(0.22 * scale, 0.064 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.02 * scale, 0.008 * scale, 0.04 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createSerratedLeafletGeometry(0.78 * scale, 0.49 * scale, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.2 + (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.08, 0);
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
        0.58 * scale * latScale,
        0.39 * scale * latScale,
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
    const radY = 0.056 * radiusFactor;
    const radZ = 0.024 * radiusFactor;
    const cx = v * 0.115;
    const cy = -Math.pow(v, 2.0) * 0.075;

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

interface SakuyaMaterials {
  petalBands: THREE.MeshPhysicalMaterial[];
  leafMaterial: THREE.MeshPhysicalMaterial;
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

function createSakuyaMaterials(maxAnisotropy: number): SakuyaMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const innerTex = createSakuyaPetalTextures(maxAnisotropy, {
    whorlFactor: 0.08,
    seedOffset: 0,
  });
  const midTex = createSakuyaPetalTextures(maxAnisotropy, {
    whorlFactor: 0.48,
    seedOffset: 23,
  });
  const outerTex = createSakuyaPetalTextures(maxAnisotropy, {
    whorlFactor: 0.92,
    seedOffset: 51,
  });
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createSakuyaLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

  // Silky translucent cherry-blossom petals with soft sakura-rose subsurface glow
  const petalBands: THREE.MeshPhysicalMaterial[] = [
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: innerTex.map,
      bumpMap: innerTex.bumpMap,
      bumpScale: 0.013,
      roughnessMap: innerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#e084a4'),
      emissiveIntensity: 0.2,
      sheen: 0.66,
      sheenColor: new THREE.Color('#ffd6e6'),
      sheenRoughness: 0.5,
      clearcoat: 0.09,
      clearcoatRoughness: 0.45,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: midTex.map,
      bumpMap: midTex.bumpMap,
      bumpScale: 0.013,
      roughnessMap: midTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#e6a2bc'),
      emissiveIntensity: 0.14,
      sheen: 0.62,
      sheenColor: new THREE.Color('#ffe2ee'),
      sheenRoughness: 0.52,
      clearcoat: 0.08,
      clearcoatRoughness: 0.46,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: outerTex.map,
      bumpMap: outerTex.bumpMap,
      bumpScale: 0.012,
      roughnessMap: outerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#ebb6ca'),
      emissiveIntensity: 0.1,
      sheen: 0.58,
      sheenColor: new THREE.Color('#ffecf4'),
      sheenRoughness: 0.54,
      clearcoat: 0.08,
      clearcoatRoughness: 0.48,
      side: THREE.DoubleSide,
    }),
  ];
  materials.push(...petalBands);

  // Fresh soft-satin Type-0 miniature-rose foliage
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ebf0df'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.25,
    specularColor: new THREE.Color('#dbe6c7'),
    reflectivity: 0.2,
    sheen: 0.18,
    sheenColor: new THREE.Color('#6c9448'),
    sheenRoughness: 0.76,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8f2dc'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.009,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.1,
    clearcoatRoughness: 0.5,
    reflectivity: 0.26,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e4f0d8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    reflectivity: 0.16,
    sheen: 0.24,
    sheenColor: new THREE.Color('#d4e4ca'),
    sheenRoughness: 0.8,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#7a3e38'),
    roughness: 0.42,
    metalness: 0.02,
    clearcoat: 0.26,
    clearcoatRoughness: 0.36,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f4c85a'),
    emissive: new THREE.Color('#4a3006'),
    emissiveIntensity: 0.3,
    roughness: 0.5,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#5a3808'),
    emissiveIntensity: 0.42,
    roughness: 0.76,
    metalness: 0.0,
    sheen: 0.68,
    sheenColor: new THREE.Color('#ffe282'),
    sheenRoughness: 0.5,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ece29a'),
    emissive: new THREE.Color('#30260a'),
    emissiveIntensity: 0.2,
    roughness: 0.5,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f6cc5e'),
    emissive: new THREE.Color('#483008'),
    emissiveIntensity: 0.32,
    roughness: 0.42,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d2a442'),
    emissive: new THREE.Color('#4a3208'),
    emissiveIntensity: 0.3,
    roughness: 0.84,
    metalness: 0.0,
  });
  materials.push(discMat);

  return {
    petalBands,
    leafMaterial,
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

interface SakuyaHeadLod {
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

function buildSakuyaFlowerHead(mats: SakuyaMaterials, lod: SakuyaHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'SakuyaFlowerHead';

  const rng = mulberry32(20260401);
  const petals: SakuyaPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const geo = createSakuyaPetalGeometry(t, segsU, segsV);
    geometries.push(geo);

    const bandIdx = t < 0.34 ? 0 : t < 0.68 ? 1 : 2;
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `SakuyaPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.94 + rng() * 0.12,
      heightScale: 0.95 + rng() * 0.1,
      tipPointiness: 0.88 + t * 0.42 + rng() * 0.14,
      inwardFlickScale: 0.84 + rng() * 0.32,
      twistOffset: 0.16 * (1 - t) + 0.02 + (rng() - 0.5) * 0.04,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.005 + rng() * 0.008,
      tiltJitter: (rng() - 0.5) * 0.03,
      radialJitter: (rng() - 0.5) * 0.006,
      cupJitter: (rng() - 0.5) * 0.04,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getSakuyaReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.22, 0.165, 0.08, lod.lowPolyStamen ? 14 : 24);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, 0.01, 0);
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
      height: lerp(0.19, 0.31, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.14,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.85 + rng() * 0.32,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0036,
    0.006,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.014, 0)
    : new THREE.CapsuleGeometry(0.013, 0.015, 5, 8);
  antherGeo.scale(1.14, 0.84, 0.95);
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
      lerp(0.96, 1.0, s),
      lerp(0.76, 0.9, s),
      lerp(0.24, 0.42, s),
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
      radius: Math.sqrt(f) * 0.048,
      height: lerp(0.17, 0.22, rng()),
      lean: Math.sqrt(f) * 0.14 + (rng() - 0.5) * 0.05,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.004,
    0.0058,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0095, 0)
    : new THREE.SphereGeometry(0.0095, 8, 6);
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
    const angle = (i / 5) * Math.PI * 2 + 0.32;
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

  const shellBuffer = new SphericalShellBuffer(-0.16, lod.shellCols, lod.shellRows, -0.42, 1.45);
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
    const stamenSpread = smoothstep(0.58, 1.0, bloom);
    const heightScale = lerp(0.6, 1.04, smoothstep(0.44, 0.95, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.38;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.022, lerp(0.05, 0.118, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.05;

      const lean =
        lerp(0.04, lerp(0.15, 0.45, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.028, innerBound - 0.028);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.48, 1.04, smoothstep(0.52, 0.92, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.56, 0.98, smoothstep(0.46, 0.95, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const by = 0.05;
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
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.007);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateSakuyaPetalGeometry(p, b);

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
          b < 0.75 ? 0.28 : 0.18,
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
          i < 12,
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
        0.018,
        0.46,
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

export function createSakuyaPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createSakuyaMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildSakuyaFlowerHead(mats, {
        segsU: 16,
        segsV: 14,
        sepalSegsU: 5,
        sepalSegsV: 10,
        stamenCount: 32,
        pistilCount: 10,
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
        -0.66
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Rosa Orientis Mini 'Konohanahime Sakuya'
 * (ロサオリエンティス ミニ「木花姫 さくや」) cut-flower assembly:
 * - 34 dainty pointed sakura-pink petals (剣弁高芯咲き・エレガント系)
 * - Softly elevated high center with pointed petal tips flicking delicately inward
 * - Slender miniature-rose cane, modest small prickles & glossy spotless Type-0 compound leaves
 */
export function buildSakuyaRose(maxAnisotropy = 8, initialBloom = 0.58): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'SakuyaRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createSakuyaMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildSakuyaFlowerHead(mats, {
    segsU: 26,
    segsV: 26,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 66,
    pistilCount: 18,
    shellCols: 160,
    shellRows: 128,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  // Slightly dainty miniature-rose scale in cut mode while keeping crystal-clear petal detail
  flowerHead.scale.setScalar(0.9);
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  // Graceful upright poised miniature-rose tilt
  flowerHead.rotation.x = 0.08;
  flowerHead.rotation.z = -0.04;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.66, 0).applyMatrix4(flowerHead.matrix);

  // === Slender, supple miniature-rose stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.025, -1.18, receptacleJoin.z - 0.02),
    new THREE.Vector3(-0.06, -2.22, 0.05),
    new THREE.Vector3(-0.16, -3.32, 0.1),
    new THREE.Vector3(-0.2, -4.18, 0.12),
  ]);
  const stemRadius = 0.052;
  const stemGeo = new THREE.TubeGeometry(stemCurve, 52, stemRadius, 14, false);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#9eb27c', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Modest miniature-rose thorns (トゲの量: 普通, 小ぶり) ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.2, angle: 0.6, scale: 0.82 },
    { t: 0.35, angle: 2.8, scale: 0.9 },
    { t: 0.5, angle: -1.1, scale: 0.94 },
    { t: 0.66, angle: 1.5, scale: 0.88 },
    { t: 0.82, angle: 3.5, scale: 0.86 },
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

  // === Small, spotless Type-0 glossy miniature-rose compound leaves ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.22, azimuth: 1.0, pitch: -0.22, scale: 0.86, leaflets: 3, seed: 7301 },
    { t: 0.44, azimuth: 2.95, pitch: -0.2, scale: 0.98, leaflets: 5, seed: 7402 },
    { t: 0.66, azimuth: -1.25, pitch: -0.18, scale: 0.94, leaflets: 5, seed: 7503 },
    { t: 0.84, azimuth: 0.42, pitch: -0.16, scale: 0.88, leaflets: 5, seed: 7604 },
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
