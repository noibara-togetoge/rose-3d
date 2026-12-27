import * as THREE from 'three';
import {
  createQueenOfSwedenLeafTextures,
  createQueenOfSwedenPetalTextures,
} from './queenOfSwedenTextures';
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

interface QueenPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (innermost formal heart) -> 1 (outermost shallow-cup rim petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleFreq: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
  notchStrength: number;
  asymBias: number;
  toneJitter: number;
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

interface RGBTuple {
  r: number;
  g: number;
  b: number;
}

interface QueenColorKeyframe {
  bloom: number;
  inner: RGBTuple;
  mid: RGBTuple;
  outer: RGBTuple;
  collar: RGBTuple;
  claw: RGBTuple;
  rim: RGBTuple;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 88; // Lavish, densely folded old-fashioned rosette heart inside a pearl-white guard collar
const SPINE_SAMPLES = 64;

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
 * Photo-calibrated botanical color trajectory for David Austin 'Queen of Sweden' (AUStiger):
 * - 0.00 (つぼみ): Vivid warm coral-apricot plump ovoid bud clasped tightly by crisp green sepals
 * - 0.36 (咲き始め): Glowing coral-apricot vortex inside a smooth baby-pink goblet, already ringed
 *   by broad pearl-blush flaring outer guard petals
 * - 0.66 (浅カップ咲き・標準): Luminous warm apricot-peach inner folds melting seamlessly into
 *   clear pastel baby-pink cup walls, framed by pure luminous pearl-white flat outer collar petals
 * - 1.00 (満開・澄んだソフトピンク): Plush, densely layered clear luminous cool soft rose-pink
 *   rosette encircled by crisp pearl-white outer guard petals lying wide beneath the cup
 */
const QUEEN_COLOR_KEYFRAMES: QueenColorKeyframe[] = [
  {
    bloom: 0.0,
    inner: { r: 0.98, g: 0.47, b: 0.34 },
    mid: { r: 0.98, g: 0.53, b: 0.4 },
    outer: { r: 0.96, g: 0.56, b: 0.46 },
    collar: { r: 0.94, g: 0.66, b: 0.6 },
    claw: { r: 0.99, g: 0.56, b: 0.28 },
    rim: { r: 1.0, g: 0.78, b: 0.7 },
  },
  {
    bloom: 0.36,
    inner: { r: 0.99, g: 0.54, b: 0.42 },
    mid: { r: 0.99, g: 0.72, b: 0.79 },
    outer: { r: 0.99, g: 0.83, b: 0.88 },
    collar: { r: 0.98, g: 0.94, b: 0.96 },
    claw: { r: 0.99, g: 0.62, b: 0.36 },
    rim: { r: 1.0, g: 0.92, b: 0.95 },
  },
  {
    bloom: 0.66,
    inner: { r: 1.0, g: 0.6, b: 0.48 },
    mid: { r: 1.0, g: 0.71, b: 0.8 },
    outer: { r: 0.99, g: 0.84, b: 0.89 },
    collar: { r: 0.99, g: 0.96, b: 0.97 },
    claw: { r: 1.0, g: 0.64, b: 0.4 },
    rim: { r: 1.0, g: 0.94, b: 0.96 },
  },
  {
    bloom: 1.0,
    inner: { r: 0.99, g: 0.58, b: 0.73 },
    mid: { r: 1.0, g: 0.71, b: 0.83 },
    outer: { r: 0.99, g: 0.85, b: 0.91 },
    collar: { r: 0.99, g: 0.96, b: 0.98 },
    claw: { r: 0.99, g: 0.66, b: 0.74 },
    rim: { r: 1.0, g: 0.95, b: 0.97 },
  },
];

interface SampledQueenPalette {
  innerR: number;
  innerG: number;
  innerB: number;
  midR: number;
  midG: number;
  midB: number;
  outerR: number;
  outerG: number;
  outerB: number;
  collarR: number;
  collarG: number;
  collarB: number;
  clawR: number;
  clawG: number;
  clawB: number;
  rimR: number;
  rimG: number;
  rimB: number;
}

const _paletteScratch: SampledQueenPalette = {
  innerR: 1,
  innerG: 1,
  innerB: 1,
  midR: 1,
  midG: 1,
  midB: 1,
  outerR: 1,
  outerG: 1,
  outerB: 1,
  collarR: 1,
  collarG: 1,
  collarB: 1,
  clawR: 1,
  clawG: 1,
  clawB: 1,
  rimR: 1,
  rimG: 1,
  rimB: 1,
};

function sampleQueenPalette(bloom: number, out: SampledQueenPalette): SampledQueenPalette {
  const b = clamp01(bloom);
  let k0 = QUEEN_COLOR_KEYFRAMES[0];
  let k1 = QUEEN_COLOR_KEYFRAMES[QUEEN_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < QUEEN_COLOR_KEYFRAMES.length - 1; i++) {
    const a = QUEEN_COLOR_KEYFRAMES[i];
    const c = QUEEN_COLOR_KEYFRAMES[i + 1];
    if (b >= a.bloom && b <= c.bloom) {
      k0 = a;
      k1 = c;
      break;
    }
  }
  const span = Math.max(1e-5, k1.bloom - k0.bloom);
  const rawT = clamp01((b - k0.bloom) / span);
  const f = rawT * rawT * (3 - 2 * rawT);

  out.innerR = lerp(k0.inner.r, k1.inner.r, f);
  out.innerG = lerp(k0.inner.g, k1.inner.g, f);
  out.innerB = lerp(k0.inner.b, k1.inner.b, f);

  out.midR = lerp(k0.mid.r, k1.mid.r, f);
  out.midG = lerp(k0.mid.g, k1.mid.g, f);
  out.midB = lerp(k0.mid.b, k1.mid.b, f);

  out.outerR = lerp(k0.outer.r, k1.outer.r, f);
  out.outerG = lerp(k0.outer.g, k1.outer.g, f);
  out.outerB = lerp(k0.outer.b, k1.outer.b, f);

  out.collarR = lerp(k0.collar.r, k1.collar.r, f);
  out.collarG = lerp(k0.collar.g, k1.collar.g, f);
  out.collarB = lerp(k0.collar.b, k1.collar.b, f);

  out.clawR = lerp(k0.claw.r, k1.claw.r, f);
  out.clawG = lerp(k0.claw.g, k1.claw.g, f);
  out.clawB = lerp(k0.claw.b, k1.claw.b, f);

  out.rimR = lerp(k0.rim.r, k1.rim.r, f);
  out.rimG = lerp(k0.rim.g, k1.rim.g, f);
  out.rimB = lerp(k0.rim.b, k1.rim.b, f);
  return out;
}

/**
 * Smooth rim-aligned broad obovate petal mapping (端正な丸弁):
 * Traces a clean, symmetrical, semicircular-crowned chalice petal across all `segsU`
 * segments with an ultra-subtle organic heart dimple and crisp porcelain-smooth silhouette.
 */
function evalQueenObovateCoords(
  s: number,
  v: number,
  notchStrength: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.492));
  const notchDip = Math.exp(-s2 * 18.0) * notchStrength;
  const rimY = Math.max(0.15, 0.15 + 0.85 * Math.pow(cosTerm, 0.68) - notchDip);
  const rimX = Math.sin(s * Math.PI * 0.77);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.18, rimX, Math.pow(v, 0.68));
  return { xNorm, vEff };
}

/**
 * Allocates a Queen of Sweden petal BufferGeometry with smooth obovate UVs
 * and dynamic vertex colors updated per bloom stage.
 */
function createQueenPetalGeometry(
  notchStrength: number,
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
      const { xNorm, vEff } = evalQueenObovateCoords(s, v, notchStrength);
      const idx = j * cols + i;
      uvs[idx * 2] = 0.5 + xNorm * 0.48;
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
 * Updates BOTH the 3D formal shallow-cup geometry AND the dynamic apricot-pink -> soft-pink
 * vertex coloration of a David Austin 'Queen of Sweden' petal:
 *
 * - bloom = 0.00 (つぼみ): Plump, charming, neatly ovoid apricot-pink bud cradled by sage-green sepals.
 * - bloom = 0.36 (咲き始め): Tight, luminous apricot-pink deep chalice with neatly nested petals.
 * - bloom = 0.66 (浅カップ咲き・象徴): Iconic David Austin shallow-cupped formal bloom —
 *     concentric, symmetrically ordered smooth round petals forming a poised, upward-facing
 *     porcelain chalice (outer petals open gracefully to ~64-74 deg while still gently cupping upward,
 *     never drooping or flopping raggedly!).
 * - bloom = 1.00 (満開): Broad, radiant clear soft-pink shallow saucer-cup rosette that retains
 *     impeccable formal symmetry right to petal drop, keeping the inner heart neatly filled.
 */
function updateQueenPetalGeometryAndColor(
  petal: QueenPetalData,
  bloom: number,
  pal: SampledQueenPalette
): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    cupDepthScale,
    twistOffset,
    rufflePhase,
    ruffleFreq,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    notchStrength,
    asymBias,
    toneJitter,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const colAttr = mesh.geometry.getAttribute('color') as THREE.BufferAttribute;
  const posArr = posAttr.array as Float32Array;
  const colArr = colAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerCore = 1 - smoothstep(0.0, 0.48, t);
  const cupWall = smoothstep(0.42, 0.62, t) * (1 - smoothstep(0.78, 0.88, t));
  const outerCollar = smoothstep(0.8, 0.9, t);
  const outerFactor = Math.pow(t, 0.96);

  // Two-zone Queen of Sweden opening:
  // Outer pearl-white guard collar petals unfurl early & wide into a flat/horizontal saucer,
  // while the inner pink cup bowl stays deeply cupped and densely packed with folded silk petals!
  const collarOpen = Math.pow(bloom, 0.68);
  const midOpen = Math.pow(bloom, 0.92);
  const coreOpen = smoothstep(0.28, 1.0, bloom);
  const openBlend = lerp(
    lerp(coreOpen, midOpen, smoothstep(0.08, 0.56, t)),
    collarOpen,
    outerCollar
  );

  // Ordered height & breadth progression:
  // Dense inner rosette neatly nested inside a rounded goblet wall, framed by extra-broad outer white collar petals!
  const baseHeight = lerp(0.56, 1.04, Math.pow(t, 0.62)) * (1 + outerCollar * 0.08);
  const height = baseHeight * heightScale * lerp(0.82, 1.04, bloom);

  const maxHalfWidth =
    lerp(0.25, 0.64, Math.pow(t, 0.56)) *
    (1 + outerCollar * 0.14) *
    widthScale *
    lerp(0.86, 1.05, bloom);

  // Tightly packed concentric receptacle ring keeps the inner rosette globe plump & full
  const budRBase = lerp(0.022, 0.22, Math.pow(t, 1.12));
  const openRBase = lerp(0.032, 0.305, Math.pow(t, 1.02));
  const rBase = lerp(budRBase, openRBase, openBlend) + radialJitter;

  // Inner rosette sits slightly elevated inside the rounded bowl; outer pearl-white collar drops gently underneath
  const yBase =
    lerp(0.105, -0.028, Math.pow(t, 0.82)) -
    openBlend * outerCollar * 0.055;

  // === Photo-Matched Two-Zone Spine Curvature (Flat Pearl Collar + Rounded Cupped Globe!) ===
  const budTilt = lerp(0.06, 0.34, Math.pow(t, 1.14));

  // Mid-open (bloom ~0.66, Photos 0, 1, 2):
  // - inner heart (t=0..0.48): upright tightly folded swirl (0.10 -> 0.44 rad)
  // - cup wall (t=0.48..0.82): distinct rounded steep goblet wall (0.44 -> 0.82 rad)
  // - outer collar (t=0.82..1.0): flares WIDE & NEARLY HORIZONTAL (1.36 -> 1.56 rad)!
  const midInnerAndCupTilt =
    lerp(0.11, 0.44, smoothstep(0.0, 0.48, t)) +
    smoothstep(0.42, 0.82, t) * lerp(0.06, 0.4, smoothstep(0.42, 0.82, t));
  const midCollarTilt = lerp(1.36, 1.56, smoothstep(0.8, 1.0, t));
  const shallowCupTilt = lerp(midInnerAndCupTilt, midCollarTilt, outerCollar);

  // Full plush rosette (bloom = 1.0, Photos 3 & 4):
  // - inner & mid rosette opens into a lavish, densely packed rounded pink dome-chalice (0.18 -> 0.96 rad)
  // - outer pearl-white guard collar stays spread flat-to-slightly-horizontal beneath (1.46 -> 1.64 rad)!
  const fullInnerAndCupTilt =
    lerp(0.18, 0.64, smoothstep(0.0, 0.5, t)) +
    smoothstep(0.44, 0.84, t) * lerp(0.08, 0.42, smoothstep(0.44, 0.84, t));
  const fullCollarTilt = lerp(1.46, 1.64, smoothstep(0.8, 1.0, t));
  const fullSaucerCupTilt = lerp(fullInnerAndCupTilt, fullCollarTilt, outerCollar);

  const earlyPhase = smoothstep(0.0, 0.66, bloom);
  const latePhase = smoothstep(0.62, 1.0, bloom);
  const baseTilt = lerp(lerp(budTilt, shallowCupTilt, earlyPhase), fullSaucerCupTilt, latePhase);

  // Subtle organic jitter inside the densely folded center, crisp poise on the cup wall & collar
  const tilt = baseTilt + tiltJitter * lerp(0.32, 0.78, bloom) * (1 + innerCore * 0.45);

  // Rounded peony-bowl belly on the cup wall + flat-spread poise on the outer white collar!
  const bellyBulgeAngle =
    lerp(0.2, 0.34, Math.sin(t * Math.PI * 0.85)) *
    lerp(0.96, 0.58, openBlend) *
    (1 - outerCollar * 0.45);

  // Strong inward cupping on the rounded cup wall (creating the unmistakable ball-in-saucer globe!)
  // while the outer pearl-white collar opens flatter & wider underneath!
  const cupStrength =
    lerp(
      lerp(0.96, 0.84, smoothstep(0.0, 0.78, t)),
      0.32,
      outerCollar
    ) * lerp(1.16, 0.62, openBlend);
  const upperInwardCup = cupStrength * cupDepthScale;

  // Delicate gentle lip breath on the outermost pearl-white collar petals only
  const baseLipCurl =
    (outerCollar * lerp(0.12, 0.34, collarOpen) + cupWall * smoothstep(0.75, 1.0, bloom) * 0.06) *
    lerp(0.18, 1.0, bloom);

  const baseCupRadius =
    lerp(0.14, 0.68, Math.pow(t, 0.88)) *
    lerp(0.82, 1.16, openBlend) *
    (1 + outerCollar * 0.36 * collarOpen);

  // Pre-integrate 64-step spine lookup table
  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.46, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.12, 0.96, vv), 1.06);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.72, 1.0, vv), 1.75);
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

  const maxWrapAngle =
    lerp(1.36, 0.72, outerFactor) *
    lerp(1.06, 0.76, openBlend) *
    (1 - outerCollar * 0.18);
  const rimLiftRoll = outerCollar * lerp(0.014, 0.048, collarOpen) * height;

  // Color weighting across concentric zones:
  // inner apricot-pink heart -> clear pastel baby-pink cup wall -> pure pearl-white outer collar!
  const innerWeight = 1 - smoothstep(0.06, 0.46, t);
  const outerCupWeight = smoothstep(0.48, 0.78, t) * (1 - outerCollar);
  const collarWeight = outerCollar;
  const outerGuardClaw = smoothstep(0.82, 1.0, t);
  // Subtle organic peach-to-pink painterly harmony inside the cup heart at mid bloom (Photos 0 & 2!)
  const apricotAngleBias =
    Math.sin(petal.angle * 1.08 + 0.4) *
    0.16 *
    innerCore *
    smoothstep(0.24, 0.55, bloom) *
    (1 - smoothstep(0.72, 0.96, bloom));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const rimEdgeV = Math.pow(smoothstep(0.62, 1.0, v), 1.6);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;

      const { xNorm, vEff } = evalQueenObovateCoords(s, v, notchStrength);

      const fIdx = clamp01(vEff) * SPINE_SAMPLES;
      const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
      const frac = fIdx - k0;
      const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
      const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
      const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

      const normY = -Math.sin(phi);
      const normZ = Math.cos(phi);
      const tanY = Math.cos(phi);
      const tanZ = Math.sin(phi);

      const cupRadius =
        baseCupRadius + vEff * lerp(0.04, 0.24, outerCollar) * lerp(0.55, 1.25, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.82 + 0.18 * Math.sin(vEff * Math.PI * 0.92);
      const rawTheta = (arc / Math.max(0.1, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, outerCollar * 0.34 * collarOpen);

      // Strong rounded concave cupping inside the goblet; gentler saucer flatness on outer pearl collar
      const cupVertFade = smoothstep(0.06, 0.4, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.94, 0.46, outerCollar * collarOpen) *
        cupVertFade;

      // Plump ovoid bud closure when bloom is near 0
      const domeHug =
        smoothstep(0.38, 1.0, vEff) *
        (1 - outerCollar * lerp(0.18, 0.78, openBlend)) *
        lerp(0.4, 0.02, openBlend);
      px *= 1 - domeHug;

      px += asymBias * vEff * maxHalfWidth * 0.05;

      // === Signature Multi-Folded Silk Tissue Center vs Smooth Cup Wall & Collar ===
      // Inner rosette petals (t < 0.55) have delicate papery inward folds & soft wavy creases
      // exactly as seen in all 5 reference photos, while the outer cup wall & white collar stay
      // silky smooth and rounded!
      const upperCrownMask = smoothstep(0.32, 0.86, vEff);
      const crownEdgeMask = Math.pow(v, 1.65) * upperCrownMask * (0.32 + 0.68 * (1 - s2 * 0.45));
      const innerSilkCrease =
        (Math.sin(s * ruffleFreq * 1.45 + rufflePhase + vEff * 1.5) * 0.72 +
          Math.sin(s * (ruffleFreq * 2.35) + rufflePhase * 1.7 - vEff * 1.9) * 0.28) *
        ruffleAmp *
        lerp(0.85, 4.6, innerCore) *
        lerp(0.35, 1.0, bloom) *
        crownEdgeMask;
      const softRimRoll = s2 * rimEdgeV * rimLiftRoll * upperCrownMask;

      const radialCupZ = cupDepth * (0.84 + 0.16 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.2;

      const surfaceNormalDisp = softRimRoll + innerSilkCrease;
      const tangentOffset = -softRimRoll * 0.16 - innerSilkCrease * 0.22 * innerCore;

      let finalX = px;
      let finalY = spineY + liftCupY + normY * surfaceNormalDisp + tanY * tangentOffset;
      let finalZ = spineZ + radialCupZ + normZ * surfaceNormalDisp + tanZ * tangentOffset;

      // Crisp formal spiral nesting in the densely folded center heart
      const spiralTwist =
        twistOffset * vEff * lerp(0.92, 0.48, openBlend) * (0.45 + 0.55 * innerCore);
      const cosTw = Math.cos(spiralTwist);
      const sinTw = Math.sin(spiralTwist);
      const tx = finalX * cosTw - finalZ * sinTw;
      const tz = finalX * sinTw + finalZ * cosTw;
      finalX = tx;
      finalZ = tz;

      const idx = (j * cols + i) * 3;
      posArr[idx] = finalX;
      posArr[idx + 1] = finalY + yBase;
      posArr[idx + 2] = finalZ + rBase;

      // === Photo-Accurate Color Blending: Warm Apricot-Pink Heart -> Baby-Pink Cup -> Pearl-White Collar ===
      let r = pal.midR;
      let g = pal.midG;
      let b = pal.midB;

      const effInnerW = clamp01(innerWeight + apricotAngleBias);
      r = lerp(r, pal.innerR, effInnerW);
      g = lerp(g, pal.innerG, effInnerW);
      b = lerp(b, pal.innerB, effInnerW);

      r = lerp(r, pal.outerR, outerCupWeight);
      g = lerp(g, pal.outerG, outerCupWeight);
      b = lerp(b, pal.outerB, outerCupWeight);

      r = lerp(r, pal.collarR, collarWeight);
      g = lerp(g, pal.collarG, collarWeight);
      b = lerp(b, pal.collarB, collarWeight);

      // Glowing warm apricot-peach nectar glow nestled in the lower cup throat (fades cleanly before pearl collar!)
      const clawGlow = Math.exp(-Math.pow(vEff / 0.46, 1.5)) * lerp(0.76, 0.04, smoothstep(0.25, 0.84, t));
      r = lerp(r, pal.clawR, clawGlow);
      g = lerp(g, pal.clawG, clawGlow);
      b = lerp(b, pal.clawB, clawGlow);

      // Subtle fresh pale celadon-green kiss right at the extreme claw of outermost bud/guard petals
      const guardBase = outerGuardClaw * Math.exp(-Math.pow(vEff / 0.22, 1.8));
      r = lerp(r, 0.86, guardBase * 0.32);
      g = lerp(g, 0.91, guardBase * 0.32);
      b = lerp(b, 0.84, guardBase * 0.32);

      // Sculptural chalice crevice shading so all 88 tightly folded concentric layers read crisply!
      const rimRibbon = smoothstep(0.68, 0.99, v) * (0.72 + 0.28 * (1 - absS * 0.38));
      const creviceOcclusion = lerp(0.64, 1.0, smoothstep(0.06, 0.78, vEff));
      const tierShade = lerp(0.84, 0.99, t);
      const shadeMul = lerp(creviceOcclusion * tierShade, 1.0, Math.max(rimRibbon * 0.88, collarWeight * 0.72));

      // Keep shaded inner folds richly warm rose/apricot rather than muddy gray!
      r *= lerp(shadeMul, 1.0, 0.36);
      g *= lerp(shadeMul, 1.0, 0.04);
      b *= lerp(shadeMul, 1.0, 0.12);

      // Luminous porcelain-white catchlight tracing each rounded petal lip
      const rimStrength = rimRibbon * lerp(0.28, 0.46, t);
      r = lerp(r, pal.rimR, rimStrength);
      g = lerp(g, pal.rimG, rimStrength);
      b = lerp(b, pal.rimB, rimStrength);

      r += toneJitter * 0.45 * (1 - collarWeight * 0.7);
      g += toneJitter * 0.75 * (1 - collarWeight * 0.7);
      b += toneJitter * 0.7 * (1 - collarWeight * 0.7);

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[idx] = _tmpColor.r;
      colArr[idx + 1] = _tmpColor.g;
      colArr[idx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

function getQueenReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.064, -0.74),
    new THREE.Vector2(0.084, -0.56),
    new THREE.Vector2(0.142, -0.42),
    new THREE.Vector2(0.248, -0.26),
    new THREE.Vector2(0.312, -0.14),
    new THREE.Vector2(0.292, -0.05),
    new THREE.Vector2(0.215, -0.005),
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

  const length = 1.04 * lengthScale;
  const maxHalfW = 0.134 * widthScale;

  const baseTilt = lerp(0.26, 2.04, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.2, 1.12, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.94) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.52) / 0.07, 2)) * 0.16;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.04 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.308, 0.316, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.2, bloom);
    const spineY =
      lerp(-0.155, -0.13, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.82) -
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

/**
 * Generates David Austin 'Queen of Sweden' smaller, gently rounded-ovate serrated leaflet
 * geometry (slightly broader & softer-tipped than pointed Hybrid Tea leaves).
 */
function createQueenLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 18;
  const segsV = 38;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  const teethCount = 10 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.025;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Slightly fuller, rounded English Rose leaflet silhouette with tidy fine serration
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.88) * Math.PI), 0.64);
    const softTip = 1 - Math.pow(smoothstep(0.78, 1.0, v), 1.9) * 0.1;

    const toothMask = smoothstep(0.09, 0.18, v) * (1 - smoothstep(0.88, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.72 ? Math.pow(frac / 0.72, 0.9) : (1 - frac) / 0.28;
    const serration = 1 + (saw - 0.35) * 0.085 * toothMask;

    const halfW = width * 0.5 * baseOutline * softTip * serration;
    const archY = -Math.pow(v, 1.75) * length * 0.16 + Math.sin(v * Math.PI) * length * 0.036;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.3;
      const smoothV = Math.sqrt(s * s + 0.14) - Math.sqrt(0.14);
      const vFold = smoothV * width * 0.1 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.036 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.2 + seed) * width * 0.01 * toothMask;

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

function createQueenCompoundLeaf(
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

  // Neatly proportioned smaller English Rose compound leaf
  const rachisLen = (leafletCount === 5 ? 1.38 : 0.94) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.12 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.1 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.015 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 16, 0.021 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createQueenLeafletGeometry(0.24 * scale, 0.072 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.022 * scale, 0.01 * scale, 0.045 * scale);
    stip.rotation.set(0.3, side * 0.4, side * -0.14);
    leafGroup.add(stip);
  }

  const termGeo = createQueenLeafletGeometry(0.82 * scale, 0.58 * scale, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.18 + (rng() - 0.5) * 0.05, (rng() - 0.5) * 0.07, 0);
  termLeaflet.castShadow = true;
  termLeaflet.receiveShadow = true;
  leafGroup.add(termLeaflet);
  leaflets.push(termLeaflet);

  const pairs = leafletCount === 5 ? [0.42, 0.72] : [0.58];
  pairs.forEach((p, pairIdx) => {
    const pt = rachisCurve.getPoint(p);
    const latScale = pairIdx === 0 && leafletCount === 5 ? 0.78 : 0.92;
    for (const side of [-1, 1]) {
      const lGeo = createQueenLeafletGeometry(
        0.64 * scale * latScale,
        0.47 * scale * latScale,
        seed + 20 + pairIdx * 10 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.022 * scale, pt.y, pt.z);
      leaflet.rotation.order = 'YXZ';
      leaflet.rotation.y = side * (1.06 + (rng() - 0.5) * 0.12);
      leaflet.rotation.x = 0.18 + (rng() - 0.5) * 0.07;
      leaflet.rotation.z = side * -0.12;
      leaflet.castShadow = true;
      leaflet.receiveShadow = true;
      leafGroup.add(leaflet);
      leaflets.push(leaflet);
    }
  });

  return { group: leafGroup, leaflets };
}

/** Small, refined, modest prickle geometry (Queen of Sweden is famously nearly thornless / few-thorned!). */
function createModestThornGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 10;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.38);
    const radY = 0.056 * radiusFactor;
    const radZ = 0.022 * radiusFactor;
    const cx = v * 0.112;
    const cy = -Math.pow(v, 2.0) * 0.068;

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

interface QueenOfSwedenMaterials {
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

function createQueenOfSwedenMaterials(maxAnisotropy: number): QueenOfSwedenMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createQueenOfSwedenPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createQueenOfSwedenLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  const BAND_COUNT = 5;
  const petalBands: THREE.MeshPhysicalMaterial[] = [];
  // Glowing warm apricot-rose subsurface sheen in inner folds -> crisp pearl-white outer collar sheen!
  const innerEmissive = new THREE.Color('#ea8886');
  const midEmissive = new THREE.Color('#e6a8bc');
  const outerEmissive = new THREE.Color('#efeaf0');
  const innerSheen = new THREE.Color('#ffd0c4');
  const outerSheen = new THREE.Color('#ffffff');

  for (let b = 0; b < BAND_COUNT; b++) {
    const bt = b / (BAND_COUNT - 1);
    const emColor = new THREE.Color().copy(innerEmissive);
    if (bt < 0.5) {
      emColor.lerp(midEmissive, bt * 2);
    } else {
      emColor.copy(midEmissive).lerp(outerEmissive, (bt - 0.5) * 2);
    }
    const shColor = new THREE.Color().copy(innerSheen).lerp(outerSheen, bt);

    const mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: petalTextures.map,
      bumpMap: petalTextures.bumpMap,
      bumpScale: lerp(0.015, 0.012, bt),
      roughnessMap: petalTextures.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: emColor,
      emissiveIntensity: lerp(0.09, 0.016, Math.pow(bt, 0.84)),
      sheen: lerp(0.42, 0.26, bt),
      sheenColor: shColor,
      sheenRoughness: lerp(0.56, 0.66, bt),
      clearcoat: 0.02,
      clearcoatRoughness: 0.62,
      side: THREE.DoubleSide,
    });
    petalBands.push(mat);
    materials.push(mat);
  }

  // Deep matte dark-emerald / cool forest-green foliage matching the reference photos
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dcebe0'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.66,
    specularIntensity: 0.16,
    specularColor: new THREE.Color('#c8dcd0'),
    reflectivity: 0.14,
    sheen: 0.2,
    sheenColor: new THREE.Color('#46744e'),
    sheenRoughness: 0.84,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d6e8dc'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.009,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.02,
    clearcoatRoughness: 0.72,
    reflectivity: 0.16,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d4e8dc'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    reflectivity: 0.12,
    sheen: 0.26,
    sheenColor: new THREE.Color('#bed8ce'),
    sheenRoughness: 0.86,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#784c42'),
    roughness: 0.56,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.54,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f0c056'),
    emissive: new THREE.Color('#5a3608'),
    emissiveIntensity: 0.28,
    roughness: 0.54,
    metalness: 0.0,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#7a4808'),
    emissiveIntensity: 0.42,
    roughness: 0.72,
    metalness: 0.0,
    sheen: 0.55,
    sheenColor: new THREE.Color('#ffd064'),
    sheenRoughness: 0.52,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ebd49a'),
    emissive: new THREE.Color('#3b2208'),
    emissiveIntensity: 0.18,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eba438'),
    emissive: new THREE.Color('#663404'),
    emissiveIntensity: 0.34,
    roughness: 0.46,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d88894'),
    emissive: new THREE.Color('#54242c'),
    emissiveIntensity: 0.32,
    roughness: 0.86,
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

interface QueenHeadLod {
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

function buildQueenOfSwedenFlowerHead(mats: QueenOfSwedenMaterials, lod: QueenHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'QueenOfSwedenFlowerHead';

  const BAND_COUNT = mats.petalBands.length;
  const rng = mulberry32(2004); // Year of David Austin 'Queen of Sweden' introduction!
  const petals: QueenPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < petalCount; i++) {
    const t = i / (petalCount - 1);
    const angle = i * GOLDEN_ANGLE;
    // Subtle organic rim dimple on inner petals + occasional delicate cleft on outer white guard collar (Photos 0, 1, 2!)
    const isOuterCollar = t > 0.8;
    const notchStrength = isOuterCollar
      ? 0.014 + rng() * 0.032
      : (0.008 + rng() * 0.016) * (t > 0.22 ? 1.0 : 0.45);
    const geo = createQueenPetalGeometry(notchStrength, segsU, segsV);
    geometries.push(geo);

    const bandIdx = Math.min(BAND_COUNT - 1, Math.floor(t * BAND_COUNT));
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `QueenOfSwedenPetal_${i}`;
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
      heightScale: 0.93 + rng() * 0.13,
      cupDepthScale: 0.94 + rng() * 0.12,
      twistOffset: 0.16 * (1 - t) + 0.014 + (rng() - 0.5) * 0.038,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 2.2 + rng() * 1.4,
      ruffleAmp: 0.0046 + rng() * 0.0048, // Amplified smoothly in inner folded silk heart, serene on outer cup!
      tiltJitter: (rng() - 0.5) * 0.045,
      radialJitter: (rng() - 0.5) * 0.004,
      notchStrength,
      asymBias: (rng() - 0.5) * 0.36,
      toneJitter: (((i * 37) % 11) / 10 - 0.5) * 0.048,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getQueenReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.245, 0.185, 0.085, lod.lowPolyStamen ? 14 : 26);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, 0.01, 0);
  flowerHead.add(discMesh);

  // Queen of Sweden keeps its neat formal rosette closed over the center even at full bloom;
  // include tiny deeply tucked golden stamens only peeking faintly at very late opening (bloom > 0.88).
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
      height: lerp(0.11, 0.17, frac) * (0.9 + rng() * 0.16),
      leanJitter: (rng() - 0.5) * 0.1,
      swayJitter: (rng() - 0.5) * 0.06,
      antherScale: 0.78 + rng() * 0.26,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0032,
    0.005,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.011, 0)
    : new THREE.CapsuleGeometry(0.01, 0.012, 5, 8);
  antherGeo.scale(1.08, 0.84, 0.94);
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
      lerp(0.66, 0.82, s),
      lerp(0.16, 0.28, s),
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
      radius: Math.sqrt(f) * 0.03,
      height: lerp(0.1, 0.14, rng()),
      lean: Math.sqrt(f) * 0.1 + (rng() - 0.5) * 0.03,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0034,
    0.0048,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.008, 0)
    : new THREE.SphereGeometry(0.008, 8, 6);
  stigmaGeo.scale(1.08, 0.72, 1.08);
  geometries.push(stigmaGeo);

  const styleInst = new THREE.InstancedMesh(styleGeo, mats.pistilStyleMat, PISTIL_COUNT);
  styleInst.name = 'PistilStyles';
  stamenGroup.add(styleInst);

  const stigmaInst = new THREE.InstancedMesh(stigmaGeo, mats.pistilStigmaMat, PISTIL_COUNT);
  stigmaInst.name = 'PistilStigmas';
  stamenGroup.add(stigmaInst);

  const sepals: SepalData[] = [];
  for (let i = 0; i < 5; i++) {
    const angle = (i / 5) * Math.PI * 2 + 0.42;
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
      lengthScale: 0.94 + rng() * 0.12,
      widthScale: 0.92 + rng() * 0.15,
      curlJitter: (rng() - 0.5) * 0.14,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.18, lod.shellCols, lod.shellRows, -0.45, 1.45);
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
    const stamenSpread = smoothstep(0.84, 1.0, bloom);
    const heightScale = lerp(0.45, 0.82, smoothstep(0.82, 1.0, bloom));
    let clampedCount = 0;

    // Queen of Sweden famously hides its center almost completely even in full bloom
    stamenGroup.visible = bloom > 0.84;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.012, lerp(0.02, 0.04, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.05;

      const lean =
        lerp(0.02, lerp(0.06, 0.18, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.018, innerBound - 0.02);
        if (tipRad > maxAllowed) {
          const shrink = Math.max(0.2, maxAllowed / tipRad);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.45, 0.88, smoothstep(0.84, 1.0, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.25));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.45, 0.8, smoothstep(0.82, 1.0, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const by = 0.05;
      const lean = ps.lean * lerp(0.3, 1.0, stamenSpread);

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
      dummyScale.setScalar(lerp(0.5, 0.85, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    const pal = sampleQueenPalette(b, _paletteScratch);

    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateQueenPetalGeometryAndColor(p, b, pal);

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
          0.0044,
          0.14,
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
          i < 14,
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

export function createQueenOfSwedenPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createQueenOfSwedenMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildQueenOfSwedenFlowerHead(mats, {
        petalCount: 64,
        segsU: 11,
        segsV: 7,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 12,
        pistilCount: 5,
        shellCols: 84,
        shellRows: 64,
        lowPolyStamen: true,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.7,
        true // syncDynamicColors = true so potted blooms shift smoothly from apricot-pink to pure soft pink!
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural David Austin 'Queen of Sweden' (AUStiger) cut-flower assembly:
 * - 72 silky, symmetrically ordered smooth obovate petals forming a poised shallow chalice
 * - Dynamic color progression from warm apricot-pink bud/early cup -> pure luminous soft pink full bloom
 * - Exceptionally straight, upright poise with the bloom held proudly facing upward
 * - Cool blue-green MATTE smaller English Rose foliage & very few modest thorns
 */
export function buildQueenOfSwedenRose(
  maxAnisotropy = 8,
  initialBloom = 0.66
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'QueenOfSwedenRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createQueenOfSwedenMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildQueenOfSwedenFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 26,
    segsV: 17,
    sepalSegsU: 8,
    sepalSegsV: 15,
    stamenCount: 28,
    pistilCount: 10,
    shellCols: 172,
    shellRows: 132,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.44, 0);
  group.add(flowerHead);

  // Queen of Sweden's trademark regal posture: held proudly & virtually straight upward!
  flowerHead.rotation.x = 0.045;
  flowerHead.rotation.z = -0.015;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.7, 0).applyMatrix4(flowerHead.matrix);

  // === Stiffly Upright, Poised Straight Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.01, -1.24, receptacleJoin.z - 0.01),
    new THREE.Vector3(-0.015, -2.35, 0.01),
    new THREE.Vector3(-0.045, -3.52, 0.025),
    new THREE.Vector3(-0.06, -4.45, 0.03),
  ]);
  const stemRadius = 0.066;
  const stemGeo = new THREE.TubeGeometry(stemCurve, 52, stemRadius, 16, false);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#9ab49e', roughness: 0.88 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Sparse, Modest Prickles (Queen of Sweden has noticeably few thorns!) ===
  const thornGeo = createModestThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.34, angle: 0.72, scale: 0.68 },
    { t: 0.56, angle: -1.35, scale: 0.74 },
    { t: 0.76, angle: 2.45, scale: 0.72 },
    { t: 0.89, angle: -0.4, scale: 0.66 },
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

  // === Tidy Blue-Green Matte English Rose Compound Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.25, azimuth: 1.05, pitch: -0.22, scale: 0.86, leaflets: 3, seed: 20041 },
    { t: 0.48, azimuth: 2.98, pitch: -0.2, scale: 0.96, leaflets: 5, seed: 20042 },
    { t: 0.72, azimuth: -1.18, pitch: -0.18, scale: 0.92, leaflets: 5, seed: 20043 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createQueenCompoundLeaf(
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
