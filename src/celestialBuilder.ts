import * as THREE from 'three';
import {
  createCelestialLeafTextures,
  createCelestialPetalTextures,
} from './celestialTextures';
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

interface CelestialPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (inner cool mauve-lavender jewel heart) -> 1 (outer silver-gray pointed jewel petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  tipSharpness: number;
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
const PETAL_COUNT = 48; // Rich multi-layered 宝珠弁咲き (Heavenly jewel-rosette)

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
 * Evaluates the signature 宝珠弁 (Hōju / sacred-jewel ogee-drop) width profile of
 * Rosa Orientis Progressio 'The Celestial' (ザ セレスティアル):
 * - Plump, rounded orb-like belly swelling broadly around v = 0.44..0.52
 * - Graceful S-curve (ogee) inflection narrowing cleanly from v = 0.52 -> 0.85
 * - Crisp, dainty, acuminate pointed spire ("つんと尖る弁先") extending to v = 1.0!
 * Distinct from hybrid-tea triangular 剣弁 (which peaks high and stays straight) and
 * from round cups (which never form the iconic ogee jewel tip).
 */
function celestialJewelWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  const jewelFactor = smoothstep(0.14, 0.86, t);
  // Lower, plumper jewel belly peaking near mid-blade (0.46..0.53)
  const peakV = lerp(0.54, 0.47, jewelFactor);
  const claw = lerp(0.17, 0.22, jewelFactor) * Math.pow(1 - vv, 2.3);

  if (vv <= peakV) {
    const f = vv / peakV;
    // Full rounded orb-like swell
    const roundSwell = Math.pow(Math.sin(f * Math.PI * 0.5), 0.52);
    return Math.max(0, claw + roundSwell * lerp(0.96, 1.06, jewelFactor));
  }

  // Ogee / sacred-jewel taper from plump shoulder into a crisp acuminate pointed tip!
  const f = (vv - peakV) / (1 - peakV); // 0 at belly -> 1 at sharp apex
  // Cosine-bell belly smoothly meeting an acuminate pinch near the tip
  const roundShoulder = Math.pow(Math.cos(f * Math.PI * 0.5), lerp(0.95, 1.25, jewelFactor));
  const ogeePinch = lerp(1.0, Math.pow(1 - f, 0.58), smoothstep(0.32, 0.92, f) * lerp(0.55, 0.92, jewelFactor));
  // Keep a refined narrow jewel spire right up to v = 1.0 without collapsing to a needle
  const fineSpire = Math.pow(1 - f, 1.65) * 0.22 * jewelFactor;
  return Math.max(0, (roundShoulder * ogeePinch * 0.94 + fineSpire) * lerp(0.96, 1.06, jewelFactor));
}

/**
 * Creates a petal BufferGeometry with UVs and cool ethereal silver-wisteria vertex colors:
 * - Inner jewel-rosette heart carries cool amethyst-wisteria depth (luminous, never muddy)
 * - Mid whorls shimmer in bluish silver-lavender
 * - Outer guard petals shift toward pale moonlit silver-gray with whisper of celadon bud tint
 */
function createCelestialPetalGeometry(t: number, segsU: number, segsV: number): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  const innerZone = 1 - smoothstep(0.08, 0.5, t);
  const outerZone = smoothstep(0.62, 1.0, t);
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

      // Cool moonlit base
      let r = lerp(0.93, 0.985, smoothstep(0.05, 0.65, v));
      let g = lerp(0.92, 0.988, smoothstep(0.05, 0.65, v));
      let b = lerp(0.98, 1.0, smoothstep(0.05, 0.6, v));

      // Cool dusty wisteria-violet depth inside the dense jewel rosette heart
      const heartTint = innerZone * (1 - smoothstep(0.58, 0.96, v) * 0.45);
      r = lerp(r, 0.89, heartTint * 0.72);
      g = lerp(g, 0.83, heartTint * 0.78);
      b = lerp(b, 0.98, heartTint * 0.45);

      // Subtle cool bluish-silver shimmer along outer guard edges & pointed tip
      const edgeMask = smoothstep(0.55, 0.98, Math.max(v, absS * 0.9));
      const silverRim = outerZone * edgeMask;
      r = lerp(r, 0.93, silverRim * 0.36);
      g = lerp(g, 0.97, silverRim * 0.3);
      b = lerp(b, 1.0, silverRim * 0.28);

      // Luminous cool-lavender claw AO so deep rosette folds glow softly blue-violet
      const clawAO = lerp(0.84, 1.0, smoothstep(0.0, 0.32, v));
      r *= lerp(clawAO, 1.0, 0.38);
      g *= lerp(clawAO, 1.0, 0.34);
      b *= lerp(clawAO, 1.0, 0.62);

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
 * Updates a 'The Celestial' 宝珠弁咲き petal's parametric geometry:
 * - bloom = 0.0: Rounded-plump jewel bud with crisp pointed apex tinted cool silver & sage.
 * - bloom = 0.60: Signature Heavenly 宝珠弁咲き —
 *     * 48 cupped jewel petals nested in an intricate, crystalline lotus-like rosette.
 *     * Inner petals hug in a dense luminous wisteria-lavender cup with delicate pointed tips
 *       peeking upward like a crown of sacred jewels (not a tall pointed HT cone).
 *     * Mid & outer petals expand in rounded-cup tiers whose acuminate pointed tips flick
 *       crisply outward/upward, producing sharp, sculptural, otherworldly light & shadow!
 * - bloom = 1.0: Wide shallow heavenly rosette with all jewel-points radiating like a silver star,
 *     gently unveiling pale champagne-gold stamens at the center.
 */
function updateCelestialPetalGeometry(petal: CelestialPetalData, bloom: number): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    tipSharpness,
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

  // Dense inner jewel-rosette heart (t = 0..0.40) -> cupped jewel crown (t = 0.40..1.0)
  const heartFactor = 1 - smoothstep(0.18, 0.54, t);
  const jewelFactor = smoothstep(0.2, 0.85, t);
  const outerFactor = Math.pow(t, 1.0);

  // Outer tiers unfurl steadily into a balanced shallow rosette; inner heart stays richly
  // layered & cupped through half/three-quarter bloom, then opens gracefully near 1.0.
  const outerOpen = Math.pow(bloom, 0.86);
  const heartOpen = smoothstep(0.62, 1.0, bloom);
  const openBlend = lerp(heartOpen, outerOpen, smoothstep(0.12, 0.62, t));

  // Balanced medium-bloom (中輪) proportions — inner petals slightly shorter than outer
  // so the flower reads as a lush, poised jewel-rosette cup (not a tall spindle!)
  const height =
    lerp(0.76, 1.08, Math.pow(t, 0.82)) * heightScale * lerp(0.9, 1.06, bloom);
  const maxHalfWidth = lerp(0.32, 0.68, Math.pow(t, 0.65)) * widthScale;

  // Attachment ring on receptacle dome
  const budRBase = lerp(0.035, 0.245, Math.pow(t, 1.15));
  const openRBase = lerp(0.17, 0.305, Math.pow(t, 1.04));
  const rBase =
    lerp(budRBase, openRBase, lerp(heartOpen, bloom, smoothstep(0.0, 0.52, t))) + radialJitter;

  // Gentle lotus-like rosette elevation (compact heart nestled harmoniously inside outer tiers)
  const yBase =
    lerp(0.085, -0.045, Math.pow(t, 0.86)) -
    heartOpen * heartFactor * 0.06 -
    smoothstep(0.68, 1.0, bloom) * outerFactor * 0.028;

  // Spine tilt: rounded bud -> poised cupped jewel rosette -> radiant open star rosette
  const budTilt = lerp(0.07, 0.36, Math.pow(t, 1.24));
  const rosetteTilt =
    lerp(0.14, 0.64, smoothstep(0.0, 0.5, t)) +
    smoothstep(0.38, 1.0, t) * lerp(0.2, 0.72, smoothstep(0.38, 1.0, t));
  const fullOpenTilt = lerp(0.76, 1.48, Math.pow(t, 0.84));

  const tiltStage1 = lerp(budTilt, rosetteTilt, smoothstep(0.0, 0.64, bloom));
  const tilt =
    lerp(tiltStage1, fullOpenTilt, smoothstep(0.62, 1.0, bloom)) +
    tiltJitter * (0.3 + 0.7 * bloom);

  // Plump jewel-cup curvature along spine:
  // Deeply rounded lower cup belly (`bellyBulgeAngle` & `upperCupAngle`) followed by a crisp
  // subtle outward flare right at the acuminate jewel-point (`tipFlare`)!
  const bellyBulgeAngle = lerp(0.3, 0.18, outerFactor) * lerp(1.02, 0.62, openBlend);
  const upperCupAngle = lerp(0.56, 0.28, outerFactor) * lerp(1.06, 0.5, openBlend);
  const tipFlare =
    lerp(0.14, 0.62, Math.pow(t, 1.05)) * lerp(0.12, 0.96, openBlend);

  const baseCupRadius =
    lerp(0.19, 0.82, Math.pow(t, 0.94)) * lerp(0.84, 1.32, openBlend);

  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.08, 0.68, vv);
    // Crisp pointed jewel-tip inflection concentrated in upper 30% (v = 0.66..1.0)
    const tipPhase = Math.pow(smoothstep(0.64, 1.0, vv), 1.55);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.88) +
      tipFlare * tipPhase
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
    const widthNorm = celestialJewelWidthProfile(v, t);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    // Stronger cup concavity on lower/mid belly so the petal reads plump & jewel-like
    const cupRadius = baseCupRadius + v * lerp(0.06, 0.24, t) * lerp(0.55, 1.24, openBlend);
    const maxWrapAngle = lerp(1.56, 0.78, outerFactor) * lerp(1.06, 0.72, openBlend);

    // Upper ogee shoulders curl delicately backward, sculpting the sharp crystalline jewel spire!
    const shoulderCurlV = Math.pow(smoothstep(0.48, 0.98, v), 1.5);
    const shoulderCurlStrength =
      lerp(0.038, 0.19, Math.pow(t, 0.92)) * lerp(0.2, 0.98, openBlend) * height;

    const apexMask = Math.pow(smoothstep(0.58, 1.0, v), 1.35);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;
      const smoothAbsS = Math.sqrt(s2 + 0.065) - Math.sqrt(0.065);

      // Crisp jewel-spire keel lifting & extending the pointed tip ("つんと尖る弁先")
      const tipSpire = Math.max(0, 1 - smoothAbsS * 1.25);
      const tipLift = apexMask * tipSpire * tipSharpness * lerp(0.022, 0.056, jewelFactor) * height;

      const arc = s * halfW;
      const wrapScale = (0.82 + 0.18 * Math.sin(v * Math.PI * 0.88)) * (0.94 + cupJitter * 0.14);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, jewelFactor * 0.26 * lerp(0.28, 1.0, openBlend));

      // Plump rounded jewel-cup depth (deeper than flat 剣弁!)
      const cupDepth = -(1 - Math.cos(thetaWrap)) * cupRadius * lerp(0.98, 0.56, outerFactor);

      // Gentle inward cup pinch on inner heart petals
      const heartPinch = smoothstep(0.36, 1.0, v) * heartFactor * lerp(0.24, 0.03, heartOpen);
      px *= 1 - heartPinch;

      // Delicate backward roll on upper shoulders framing the sharp jewel point
      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.55), jewelFactor * 0.62);
      const curlAngle =
        marginRollBlend * shoulderCurlV * lerp(0.22, 0.84, t) * lerp(0.2, 1.0, openBlend);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.58;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.64;

      // Crisp slight outward poise right at the pointed jewel spire (adds sharp sculptural sparkle!)
      const tipPointPoise =
        Math.pow(smoothstep(0.74, 1.0, v), 1.6) *
        tipSpire *
        lerp(0.01, 0.034, jewelFactor) *
        openBlend *
        height;

      // Minimal refined edge undulation (宝珠弁 is crisp & sculptural, not heavily ruffled)
      const edgeMask = Math.pow(v, 1.6) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 2.8 + rufflePhase + v * 1.8) *
        ruffleAmp *
        edgeMask *
        (0.35 + 0.65 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipPointPoise + ripple;
      const tangentOffset = tipLift - flankBack * 0.32;

      let finalX = px * (1 - curlAngle * 0.06 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Subtle spiral nesting in the heart
      const spiralTwist =
        twistOffset * v * lerp(0.86, 0.34, heartOpen) * (0.62 + 0.38 * heartFactor);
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

function getCelestialReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.064, -0.76),
    new THREE.Vector2(0.084, -0.58),
    new THREE.Vector2(0.135, -0.44),
    new THREE.Vector2(0.24, -0.28),
    new THREE.Vector2(0.302, -0.15),
    new THREE.Vector2(0.285, -0.055),
    new THREE.Vector2(0.215, -0.005),
    new THREE.Vector2(0.08, 0.005),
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

  const length = 1.24 * lengthScale;
  const maxHalfW = 0.135 * widthScale;

  const baseTilt = lerp(0.22, 2.02, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.2, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.19;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.044 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.3, 0.308, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.21, bloom);
    const spineY =
      lerp(-0.16, -0.135, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.28, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.019 * (1 - v * 0.6);
      const cup = -s * s * 0.034 * (1 - v * 0.45);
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
  const segsV = 42;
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
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.83) * Math.PI), 0.76);
    const tipSharp = 1 - Math.pow(smoothstep(0.72, 1.0, v), 1.9) * 0.16;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.88, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.74 ? Math.pow(frac / 0.74, 0.9) : (1 - frac) / 0.26;
    const serration = 1 + (saw - 0.35) * 0.112 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.72) * length * 0.21 + Math.sin(v * Math.PI) * length * 0.04;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.35;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.04 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.5 + seed) * width * 0.013 * toothMask;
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

  const rachisLen = (leafletCount === 5 ? 1.44 : 0.98) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.13 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.11 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 16, 0.022 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createSerratedLeafletGeometry(0.25 * scale, 0.072 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.022 * scale, 0.01 * scale, 0.045 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createSerratedLeafletGeometry(0.9 * scale, 0.56 * scale, seed + 1);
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
      leaflet.position.set(pt.x + side * 0.022 * scale, pt.y, pt.z);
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
  const segsU = 14;
  const segsV = 12;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.35);
    const radY = 0.072 * radiusFactor;
    const radZ = 0.028 * radiusFactor;
    const cx = v * 0.14;
    const cy = -Math.pow(v, 2.02) * 0.095;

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

interface CelestialMaterials {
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

function createCelestialMaterials(maxAnisotropy: number): CelestialMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const innerTex = createCelestialPetalTextures(maxAnisotropy, {
    whorlFactor: 0.08,
    seedOffset: 0,
  });
  const midTex = createCelestialPetalTextures(maxAnisotropy, {
    whorlFactor: 0.48,
    seedOffset: 29,
  });
  const outerTex = createCelestialPetalTextures(maxAnisotropy, {
    whorlFactor: 0.94,
    seedOffset: 61,
  });
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createCelestialLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

  // Ethereal cool moonlit silver-wisteria petal materials with subtle lavender subsurface glow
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
      emissive: new THREE.Color('#7f6ea8'),
      emissiveIntensity: 0.22,
      sheen: 0.72,
      sheenColor: new THREE.Color('#dfd8ff'),
      sheenRoughness: 0.46,
      clearcoat: 0.1,
      clearcoatRoughness: 0.44,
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
      emissive: new THREE.Color('#9694b8'),
      emissiveIntensity: 0.14,
      sheen: 0.68,
      sheenColor: new THREE.Color('#e6ecff'),
      sheenRoughness: 0.48,
      clearcoat: 0.1,
      clearcoatRoughness: 0.45,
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
      emissive: new THREE.Color('#a4b0ba'),
      emissiveIntensity: 0.09,
      sheen: 0.64,
      sheenColor: new THREE.Color('#ecf4fa'),
      sheenRoughness: 0.5,
      clearcoat: 0.09,
      clearcoatRoughness: 0.48,
      side: THREE.DoubleSide,
    }),
  ];
  materials.push(...petalBands);

  // Calm warm yellow-olive Type-0 rose foliage (natural matte-satin finish, soft under rim light)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ebecd6'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.22,
    specularColor: new THREE.Color('#dce2bc'),
    reflectivity: 0.18,
    sheen: 0.17,
    sheenColor: new THREE.Color('#6e8c40'),
    sheenRoughness: 0.78,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e0ecd8'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.54,
    reflectivity: 0.24,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dcead8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.03,
    reflectivity: 0.16,
    sheen: 0.25,
    sheenColor: new THREE.Color('#cbdcd4'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6a3c42'),
    roughness: 0.42,
    metalness: 0.02,
    clearcoat: 0.24,
    clearcoatRoughness: 0.36,
  });
  materials.push(thornMaterial);

  // Refined champagne-gold stamens harmonizing with cool silver-wisteria petals
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6c478'),
    emissive: new THREE.Color('#3e2e10'),
    emissiveIntensity: 0.26,
    roughness: 0.52,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#4c3610'),
    emissiveIntensity: 0.36,
    roughness: 0.78,
    metalness: 0.0,
    sheen: 0.65,
    sheenColor: new THREE.Color('#f6dfa2'),
    sheenRoughness: 0.52,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dcd8a6'),
    emissive: new THREE.Color('#2a2610'),
    emissiveIntensity: 0.18,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8ca7e'),
    emissive: new THREE.Color('#3e3010'),
    emissiveIntensity: 0.28,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#b8a060'),
    emissive: new THREE.Color('#3c3012'),
    emissiveIntensity: 0.26,
    roughness: 0.85,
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

interface CelestialHeadLod {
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

function buildCelestialFlowerHead(mats: CelestialMaterials, lod: CelestialHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'CelestialFlowerHead';

  const rng = mulberry32(20240501);
  const petals: CelestialPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const geo = createCelestialPetalGeometry(t, segsU, segsV);
    geometries.push(geo);

    const bandIdx = t < 0.34 ? 0 : t < 0.7 ? 1 : 2;
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `CelestialPetal_${i}`;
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
      tipSharpness: 0.9 + t * 0.38 + rng() * 0.16,
      twistOffset: 0.14 * (1 - t) + 0.02 + (rng() - 0.5) * 0.04,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.004 + rng() * 0.007,
      tiltJitter: (rng() - 0.5) * 0.028,
      radialJitter: (rng() - 0.5) * 0.006,
      cupJitter: (rng() - 0.5) * 0.04,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getCelestialReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.24, 0.18, 0.085, lod.lowPolyStamen ? 14 : 26);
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
      height: lerp(0.19, 0.31, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.14,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.86 + rng() * 0.32,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0038,
    0.0064,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0145, 0)
    : new THREE.CapsuleGeometry(0.0135, 0.0155, 5, 8);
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
      lerp(0.92, 0.98, s),
      lerp(0.76, 0.88, s),
      lerp(0.36, 0.52, s),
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
      radius: Math.sqrt(f) * 0.052,
      height: lerp(0.17, 0.22, rng()),
      lean: Math.sqrt(f) * 0.14 + (rng() - 0.5) * 0.05,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0042,
    0.006,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.01, 0)
    : new THREE.SphereGeometry(0.01, 8, 6);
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
    const angle = (i / 5) * Math.PI * 2 + 0.18;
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

  const shellBuffer = new SphericalShellBuffer(-0.18, lod.shellCols, lod.shellRows, -0.45, 1.48);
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
    const stamenSpread = smoothstep(0.66, 1.0, bloom);
    const heightScale = lerp(0.58, 1.02, smoothstep(0.52, 0.96, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.48;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.022, lerp(0.052, 0.122, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.052;

      const lean =
        lerp(0.04, lerp(0.15, 0.44, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.028, innerBound - 0.03);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.48, 1.04, smoothstep(0.58, 0.94, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.56, 0.98, smoothstep(0.52, 0.96, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const by = 0.052;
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
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.0075);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateCelestialPetalGeometry(p, b);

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
          b < 0.72 ? 0.28 : 0.18,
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

export function createCelestialPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createCelestialMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildCelestialFlowerHead(mats, {
        segsU: 14,
        segsV: 14,
        sepalSegsU: 5,
        sepalSegsV: 10,
        stamenCount: 28,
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
        -0.7
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Rosa Orientis Progressio 'The Celestial'
 * (ザ セレスティアル) cut-flower assembly:
 * - 48 ethereal bluish silver-gray & wisteria-mauve jewel-pointed petals (宝珠弁咲き)
 * - Crisp acuminate jewel tips layered in an otherworldly luminous rosette
 * - Cool deep Type-0 compound foliage and balanced floribunda stem
 */
export function buildCelestialRose(maxAnisotropy = 8, initialBloom = 0.62): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'CelestialRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createCelestialMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildCelestialFlowerHead(mats, {
    segsU: 26,
    segsV: 26,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 64,
    pistilCount: 18,
    shellCols: 160,
    shellRows: 128,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  // Poised floribunda bloom tilt
  flowerHead.rotation.x = 0.08;
  flowerHead.rotation.z = -0.035;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.7, 0).applyMatrix4(flowerHead.matrix);

  // === Tidy Floribunda Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.03, -1.24, receptacleJoin.z - 0.02),
    new THREE.Vector3(-0.07, -2.32, 0.05),
    new THREE.Vector3(-0.18, -3.48, 0.11),
    new THREE.Vector3(-0.22, -4.35, 0.13),
  ]);
  const stemRadius = 0.064;
  const stemGeo = new THREE.TubeGeometry(stemCurve, 54, stemRadius, 16, false);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#96aa82', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Standard Rose Thorns (トゲの量: 普通) ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.18, angle: 0.55, scale: 0.9 },
    { t: 0.31, angle: 2.75, scale: 0.96 },
    { t: 0.44, angle: -1.1, scale: 1.0 },
    { t: 0.57, angle: 1.4, scale: 0.96 },
    { t: 0.71, angle: 3.55, scale: 1.02 },
    { t: 0.84, angle: -0.3, scale: 0.94 },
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

  // === Cool Deep Type-0 Floribunda Compound Leaves (tight internodes) ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.22, azimuth: 1.02, pitch: -0.22, scale: 0.92, leaflets: 3, seed: 8301 },
    { t: 0.45, azimuth: 2.92, pitch: -0.2, scale: 1.04, leaflets: 5, seed: 8402 },
    { t: 0.68, azimuth: -1.28, pitch: -0.18, scale: 0.98, leaflets: 5, seed: 8503 },
    { t: 0.85, azimuth: 0.38, pitch: -0.16, scale: 0.9, leaflets: 5, seed: 8604 },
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
