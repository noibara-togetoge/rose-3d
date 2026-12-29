import * as THREE from 'three';
import {
  createGrafinDianaLeafTextures,
  createGrafinDianaPetalTextures,
  createGrafinDianaSepalTextures,
} from './grafinDianaTextures';
import { createStemTextures, ProceduralTextureSet } from './textures';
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

interface GrafinDianaPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (ruffled glowing crimson-magenta rosette heart) -> 1 (dark velvety burgundy pointed guard petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  twistOffset: number;
  // Lush organic ruffled rosette wave parameters (matching Gräfin Diana's richly folded inner & wavy mid petals!)
  macroFreq: number;
  macroPhase: number;
  macroAmp: number;
  ruffleFreq: number;
  rufflePhase: number;
  ruffleAmp: number;
  microFreq: number;
  microPhase: number;
  microAmp: number;
  scallopFreq1: number;
  scallopPhase1: number;
  scallopFreq2: number;
  scallopPhase2: number;
  scallopAmp: number;
  notchStrength: number;
  lipCurlBoost: number;
  tiltJitter: number;
  radialJitter: number;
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

interface GrafinDianaColorKeyframe {
  bloom: number;
  inner: RGBTuple;
  mid: RGBTuple;
  outer: RGBTuple;
  claw: RGBTuple;
  rim: RGBTuple;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 68; // Authentic ultra-full Gräfin Diana (80-90 lush ruffled-to-pointed petals!)
const SPINE_SAMPLES = 52;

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
 * Authentic photographic color progression of W. Kordes' Söhne Parfuma® 'Gräfin Diana':
 * Signature dramatic TWO-TONE velvet contrast seen in real blooms:
 * - Inner & Mid petals: Luminous, vibrant, jewel-like **raspberry-crimson / electric magenta-red**
 *   glowing brightly inside the richly folded rosette heart!
 * - Outermost guard petals (`t > 0.72`) & abaxial reverses: Strikingly darker **deep velvety
 *   black-burgundy / dark wine-plum**, framing the glowing cerise-crimson center like a royal cloak!
 */
const GRAFIN_DIANA_COLOR_KEYFRAMES: GrafinDianaColorKeyframe[] = [
  {
    bloom: 0.0,
    inner: { r: 0.6, g: 0.024, b: 0.22 },
    mid: { r: 0.42, g: 0.018, b: 0.165 },
    outer: { r: 0.22, g: 0.014, b: 0.095 },
    claw: { r: 0.64, g: 0.36, b: 0.42 },
    rim: { r: 0.32, g: 0.016, b: 0.135 },
  },
  {
    bloom: 0.38,
    inner: { r: 0.82, g: 0.028, b: 0.31 },
    mid: { r: 0.66, g: 0.024, b: 0.26 },
    outer: { r: 0.29, g: 0.016, b: 0.125 },
    claw: { r: 0.78, g: 0.5, b: 0.56 },
    rim: { r: 0.76, g: 0.036, b: 0.31 },
  },
  {
    bloom: 0.62,
    inner: { r: 0.88, g: 0.032, b: 0.345 },
    mid: { r: 0.76, g: 0.028, b: 0.315 },
    outer: { r: 0.31, g: 0.018, b: 0.142 },
    claw: { r: 0.82, g: 0.54, b: 0.6 },
    rim: { r: 0.86, g: 0.048, b: 0.375 },
  },
  {
    bloom: 1.0,
    inner: { r: 0.9, g: 0.042, b: 0.38 },
    mid: { r: 0.8, g: 0.038, b: 0.36 },
    outer: { r: 0.37, g: 0.024, b: 0.2 },
    claw: { r: 0.86, g: 0.6, b: 0.66 },
    rim: { r: 0.88, g: 0.062, b: 0.42 },
  },
];

interface SampledGrafinDianaPalette {
  innerR: number;
  innerG: number;
  innerB: number;
  midR: number;
  midG: number;
  midB: number;
  outerR: number;
  outerG: number;
  outerB: number;
  clawR: number;
  clawG: number;
  clawB: number;
  rimR: number;
  rimG: number;
  rimB: number;
}

const _paletteScratch: SampledGrafinDianaPalette = {
  innerR: 1,
  innerG: 1,
  innerB: 1,
  midR: 1,
  midG: 1,
  midB: 1,
  outerR: 1,
  outerG: 1,
  outerB: 1,
  clawR: 1,
  clawG: 1,
  clawB: 1,
  rimR: 1,
  rimG: 1,
  rimB: 1,
};

function sampleGrafinDianaPalette(
  bloom: number,
  out: SampledGrafinDianaPalette
): SampledGrafinDianaPalette {
  const b = clamp01(bloom);
  let k0 = GRAFIN_DIANA_COLOR_KEYFRAMES[0];
  let k1 = GRAFIN_DIANA_COLOR_KEYFRAMES[GRAFIN_DIANA_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < GRAFIN_DIANA_COLOR_KEYFRAMES.length - 1; i++) {
    const a = GRAFIN_DIANA_COLOR_KEYFRAMES[i];
    const c = GRAFIN_DIANA_COLOR_KEYFRAMES[i + 1];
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

  out.clawR = lerp(k0.claw.r, k1.claw.r, f);
  out.clawG = lerp(k0.claw.g, k1.claw.g, f);
  out.clawB = lerp(k0.claw.b, k1.claw.b, f);

  out.rimR = lerp(k0.rim.r, k1.rim.r, f);
  out.rimG = lerp(k0.rim.g, k1.rim.g, f);
  out.rimB = lerp(k0.rim.b, k1.rim.b, f);
  return out;
}

interface ScallopParams {
  t: number;
  notchStrength: number;
  scallopFreq1: number;
  scallopPhase1: number;
  scallopFreq2: number;
  scallopPhase2: number;
  scallopAmp: number;
}

/**
 * Rim-aligned dual-character petal contour matching real photos of 'Gräfin Diana':
 * - Inner & Mid whorls (t < 0.72): Plush, rounded broad obovate petals with soft organic wavy
 *   margins that nestle into a richly ruffled, glowing crimson-magenta rosette heart!
 * - Outer guard whorls (t >= 0.72): Broad, bold velvet-burgundy petals whose upper silhouette
 *   gains a subtle, stately semi-pointed crown that rolls cleanly into Gräfin Diana's iconic
 *   pointed reflexed outer star petals!
 */
function evalGrafinDianaCoords(
  s: number,
  v: number,
  sp: ScallopParams
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const absS = Math.abs(s);
  const guardStar = smoothstep(0.7, 0.96, sp.t);
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.492));
  const edgeFade = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.488)), 1.05);

  const notchDip = Math.exp(-s2 * 14.0) * sp.notchStrength * (1 - guardStar * 0.85);
  const scallop =
    (Math.sin(s * sp.scallopFreq1 + sp.scallopPhase1) * 0.036 +
      Math.sin(s * sp.scallopFreq2 + sp.scallopPhase2) * 0.014) *
    edgeFade *
    sp.scallopAmp *
    (1 - guardStar * 0.55);

  // Inner/mid: full rounded obovate crown; outermost guards: bold central triangular apex for classic folded points (Image 1 & 2!)
  const roundRimY = 0.17 + 0.83 * Math.pow(cosTerm, 0.62) - notchDip;
  const guardApexBump = Math.exp(-s2 * 4.4) * 0.15 * guardStar;
  const guardShoulderTrim = -Math.pow(absS, 1.55) * 0.135 * guardStar;
  const rimY = Math.max(0.15, Math.min(1.12, roundRimY + scallop + guardApexBump + guardShoulderTrim));

  const sideScallop =
    Math.sin(s * sp.scallopFreq1 * 0.8 + sp.scallopPhase2) * 0.018 * edgeFade * sp.scallopAmp;
  const rimX =
    Math.sin(s * Math.PI * lerp(0.79, 0.7, guardStar)) +
    sideScallop * Math.sign(s || 1) * absS;

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.2, rimX, Math.pow(v, 0.64));
  return { xNorm, vEff };
}

function createGrafinDianaPetalGeometry(
  sp: ScallopParams,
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
      const { xNorm, vEff } = evalGrafinDianaCoords(s, v, sp);
      const idx = j * cols + i;
      uvs[idx * 2] = clamp01(0.5 + xNorm * 0.48);
      uvs[idx * 2 + 1] = clamp01(vEff);
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      // Winding order: +Z faces outward (abaxial/dark black-burgundy reverse = gl_FrontFacing),
      // -Z faces inward (adaxial/glowing crimson-magenta face = !gl_FrontFacing).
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
 * Updates BOTH the 3D plush ruffled-rosette-heart + bold reflexed-guard-petal geometry
 * AND the signature two-tone crimson-magenta vs. deep black-burgundy vertex colors of 'Gräfin Diana':
 *
 * - bloom = 0.00 (つぼみ): Dramatic deep black-burgundy velvet bud with magenta heart hint.
 * - bloom = 0.38 (カップ咲き始め): Plump velvety cup of dark maroon-burgundy pointed outer petals
 *   cradling a glowing, tightly folded raspberry-crimson inner heart!
 * - bloom = 0.62 (満開・デフォルト): Broad, sumptuous flat-domed glowing crimson-magenta ruffled
 *   nostalgic rosette framed by bold, crisp dark velvet-burgundy reflexed pointed guard petals!
 * - bloom = 1.00 (全開ロゼット): Wide, extravagantly packed glowing cerise-magenta quartered
 *   rosette with dark wine-purple guard petals flaring beneath!
 */
function updateGrafinDianaPetalGeometryAndColor(
  petal: GrafinDianaPetalData,
  bloom: number,
  pal: SampledGrafinDianaPalette
): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    cupDepthScale,
    twistOffset,
    macroFreq,
    macroPhase,
    macroAmp,
    ruffleFreq,
    rufflePhase,
    ruffleAmp,
    microFreq,
    microPhase,
    microAmp,
    lipCurlBoost,
    tiltJitter,
    radialJitter,
    asymBias,
    toneJitter,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const colAttr = mesh.geometry.getAttribute('color') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const colArr = colAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  // Authentic 3-zone structure matching the real Gräfin Diana photos:
  // 1) Richly ruffled, tightly nested glowing crimson-magenta heart (t = 0.00..0.44)
  // 2) Broad, plush wavy-lipped crimson-magenta mid-rosette bowl (t = 0.38..0.76)
  // 3) Bold, dark black-burgundy reflexed pointed guard star petals (t = 0.72..1.00)
  const innerHeart = 1 - smoothstep(0.16, 0.48, t);
  const midBowl = smoothstep(0.24, 0.52, t) * (1 - smoothstep(0.72, 0.92, t));
  const outerGuard = smoothstep(0.7, 0.94, t);
  const outerFactor = Math.pow(t, 1.0);

  // Outer guard petals & mid bowl unfold generously while inner rosette stays richly folded & plush!
  const outerOpen = Math.pow(bloom, 0.76);
  const midOpen = Math.pow(bloom, 0.88);
  const heartOpen = smoothstep(0.55, 1.0, bloom) * 0.68;
  const openBlend = lerp(
    lerp(heartOpen, midOpen, smoothstep(0.08, 0.52, t)),
    outerOpen,
    outerGuard
  );

  // Lush, broad nostalgic rosette proportions (wide generous bowl, slightly flat-domed heart!)
  const baseHeight = lerp(0.74, 1.18, Math.pow(t, 0.78));
  const height = baseHeight * heightScale * lerp(0.88, 1.06, bloom);
  const maxHalfWidth =
    lerp(0.32, 0.8, Math.pow(t, 0.62)) * widthScale * lerp(0.9, 1.06, bloom);

  // Tightly closed deeply folded rosette vortex at dead center (zero hollow center from top view!)
  const budRBase = lerp(0.016, 0.268, Math.pow(t, 1.22));
  const openRBase = lerp(0.032, 0.34, Math.pow(t, 1.1));
  const rBase =
    lerp(budRBase, openRBase, lerp(heartOpen, bloom, smoothstep(0.0, 0.52, t))) + radialJitter;

  // Flat-domed nostalgic cushion elevation (so from 3/4 view the glowing ruffled rosette fills the bowl!)
  const yBase =
    lerp(0.075, -0.068, Math.pow(t, 0.86)) -
    heartOpen * innerHeart * 0.024 -
    outerGuard * smoothstep(0.35, 1.0, bloom) * 0.04;

  // Spine inclination:
  // - Bud: compact ovoid velvet cup
  // - Default bloom (0.62): lush rosette heart (0.08..0.48) -> broad rolled mid tiers -> bold horizontally flaring pointed dark guard star!
  // - Full bloom (1.00): wide flat-domed glowing crimson rosette with horizontal dark guard skirt (never balling underneath!)
  const budTilt = lerp(0.05, 0.3, Math.pow(t, 1.24));
  const midStageTilt =
    lerp(0.08, 0.48, smoothstep(0.0, 0.48, t)) +
    smoothstep(0.38, 0.82, t) * lerp(0.18, 0.52, smoothstep(0.38, 0.82, t)) +
    outerGuard * lerp(0.2, 0.48, outerOpen);
  const fullStageTilt =
    lerp(0.12, 0.64, smoothstep(0.0, 0.46, t)) +
    smoothstep(0.36, 0.84, t) * lerp(0.22, 0.54, smoothstep(0.36, 0.84, t)) +
    outerGuard * lerp(0.18, 0.32, outerOpen);

  const targetTilt = lerp(midStageTilt, fullStageTilt, smoothstep(0.6, 1.0, bloom));
  const tilt = lerp(budTilt, targetTilt, openBlend) + tiltJitter * (0.3 + 0.7 * bloom);

  // Nostalgic deep-cupped inner/mid belly + bold velvety reflexed outer guard lip!
  const bellyBulgeAngle =
    lerp(0.36, 0.22, outerFactor) * lerp(1.04, 0.6, openBlend);
  const upperInwardCup =
    lerp(0.84, 0.24, outerFactor) * lerp(1.14, 0.48, openBlend) * cupDepthScale;

  // Plush rolling scroll lip on mid petals + crisp pointed reflex on dark outer guard petals!
  const baseLipCurl =
    (lerp(0.1, 0.7, Math.pow(t, 0.98)) * lerp(0.1, 0.96, openBlend) +
      midBowl * smoothstep(0.32, 0.9, bloom) * 0.22 +
      outerGuard * smoothstep(0.26, 0.88, bloom) * 0.24) *
    lipCurlBoost;

  const baseCupRadius =
    lerp(0.15, 0.86, Math.pow(t, 0.9)) *
    lerp(0.84, 1.28, openBlend) *
    (1 + outerGuard * 0.16 * outerOpen);

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.44, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.1, 0.72, vv), 1.05);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.5, 1.0, vv), 1.46);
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

  const maxWrapAngle = lerp(1.52, 0.72, outerFactor) * lerp(1.08, 0.7, openBlend);
  // Signature Gräfin Diana ruffled inner & mid rosette folds (strong in heart & mid, sleeker on pointed dark guard petals!)
  const ruffleBloomScale = lerp(0.24, 1.05, Math.pow(bloom, 0.62));
  const tierRuffleGain = lerp(1.16, 0.98, midBowl) * lerp(1.0, 0.42, outerGuard);

  // === Signature Dramatic Two-Tone Palette Curve ===
  // Inner (0..0.44) & Mid (0.44..0.72) glow vibrant raspberry-crimson / electric magenta-red;
  // Outermost guard petals (0.70..1.00) drop steeply into deep velvety black-burgundy!
  let tierR: number;
  let tierG: number;
  let tierB: number;
  if (t < 0.62) {
    const f = smoothstep(0.0, 0.62, t);
    tierR = lerp(pal.innerR, pal.midR, f);
    tierG = lerp(pal.innerG, pal.midG, f);
    tierB = lerp(pal.innerB, pal.midB, f);
  } else {
    const f = Math.pow(smoothstep(0.62, 0.96, t), 0.92);
    tierR = lerp(pal.midR, pal.outerR, f);
    tierG = lerp(pal.midG, pal.outerG, f);
    tierB = lerp(pal.midB, pal.outerB, f);
  }

  // Subtle organic crimson/magenta petal-to-petal hue vibrancy
  tierR = clamp01(tierR + toneJitter * 0.45);
  tierG = clamp01(tierG + toneJitter * 0.14);
  tierB = clamp01(tierB + toneJitter * 0.32);

  // Deep velvety ambient shadow in the basal cup recesses so glowing magenta lip ridges pop dramatically!
  const innerAO = lerp(0.38, 0.86, Math.pow(t, 0.74));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const macroEnv = Math.pow(smoothstep(0.22, 1.0, v), 1.24);
    const mesoEnv = Math.pow(smoothstep(0.28, 1.0, v), 1.46);
    const microEnv = Math.pow(smoothstep(0.56, 1.0, v), 1.72);
    const shoulderRollV = Math.pow(smoothstep(0.46, 0.98, v), 1.48);

    // Strong vertical velvet contrast: dark shadowed base -> glowing vivid crimson upper rolled lip!
    const vShade = lerp(innerAO, 1.08, smoothstep(0.08, 0.68, v));
    const rimZone = smoothstep(0.68, 1.0, v);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;

      const { xNorm, vEff } = evalGrafinDianaCoords(s, v, petal);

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
        baseCupRadius + vEff * lerp(0.06, 0.28, outerFactor) * lerp(0.5, 1.25, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.8 + 0.2 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.1, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, outerGuard * 0.36 * outerOpen);

      const cupVertFade = smoothstep(0.06, 0.34, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.92, 0.44, outerGuard * outerOpen) *
        cupVertFade;

      // Plump dark burgundy bud enclosure when bloom -> 0
      const budHug =
        smoothstep(0.36, 1.0, vEff) *
        (1 - outerGuard * lerp(0.18, 0.72, openBlend)) *
        lerp(0.34, 0.02, openBlend);
      px *= 1 - budHug;
      px += asymBias * vEff * maxHalfWidth * 0.075;

      // === Organic Ruffled Inner Rosette & Wavy Mid Margins (matching Images 1, 2, 3!) ===
      const driftS = s + asymBias * 0.08 * vEff;
      const cornerSoften = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.485)), 0.62);
      const edgePresence = 0.24 + 0.76 * cornerSoften;

      const wMacro = Math.sin(driftS * macroFreq + macroPhase + vEff * 0.9);
      const wMeso = Math.sin(driftS * ruffleFreq + rufflePhase + vEff * 1.12);
      const wMicro = Math.sin(driftS * microFreq + microPhase - vEff * 1.44);
      const dwMeso = Math.cos(driftS * ruffleFreq + rufflePhase + vEff * 1.12);

      const ruffleScale = height * ruffleBloomScale * tierRuffleGain;

      const outwardWave =
        (wMacro * macroAmp * macroEnv * (0.38 + 0.62 * cornerSoften) +
          (wMeso + 0.12) * ruffleAmp * mesoEnv * edgePresence +
          wMicro * microAmp * microEnv * edgePresence) *
        ruffleScale;

      // Bold folded-back triangular star points on the dark outermost guard petals (Image 1 & 2 left!)
      // while inner/mid petals roll back in a thick, lush velvety scroll!
      const guardFold =
        s2 * shoulderRollV * lerp(0.03, 0.34, outerGuard) * lerp(0.28, 1.12, openBlend) * height;
      const tangentCurl =
        (wMeso * ruffleAmp * 0.48 * mesoEnv * edgePresence +
          wMacro * macroAmp * 0.32 * macroEnv * (0.38 + 0.62 * cornerSoften) +
          wMicro * microAmp * 0.22 * microEnv * edgePresence) *
        ruffleScale *
        smoothstep(0.46, 1.0, v);

      const gather = 1 - Math.min(0.07, dwMeso * dwMeso * mesoEnv * ruffleAmp * 0.78);
      px *= gather;

      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const totalNormalDisp = outwardWave + guardFold * 0.72;
      const totalTangentDisp = -tangentCurl * 0.48 - guardFold * 0.26;

      let finalX = px * (1 - shoulderRollV * s2 * lerp(0.04, 0.16, outerGuard));
      let finalY = spineY + liftCupY + normY * totalNormalDisp + tanY * totalTangentDisp;
      let finalZ = spineZ + radialCupZ + normZ * totalNormalDisp + tanZ * totalTangentDisp;

      // Rich rosette swirl twist in the tightly packed inner heart
      const spiralTwist =
        twistOffset * vEff * lerp(1.18, 0.56, heartOpen) * (0.62 + 0.38 * innerHeart);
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

      // === Dynamic Two-Tone Crimson-Magenta Heart vs. Dark Black-Burgundy Guard Vertex Color ===
      let r = tierR * vShade;
      let g = tierG * vShade;
      let b = tierB * vShade;

      // On inner & mid petals, the upper rolled rim catches luminous glowing cerise-magenta light!
      // On outermost dark guard petals, the rim stays deeply blackened burgundy-wine!
      const innerMidLip = rimZone * (1 - outerGuard * 0.92) * smoothstep(0.18, 0.85, bloom);
      r = lerp(r, pal.rimR, innerMidLip * 0.46);
      g = lerp(g, pal.rimG, innerMidLip * 0.42);
      b = lerp(b, pal.rimB, innerMidLip * 0.46);

      // Extra velvety black-burgundy darkening along the outer guard petal flanks & folded points
      const guardShadow = outerGuard * smoothstep(0.42, 1.0, v) * (0.5 + 0.5 * absS);
      r *= 1 - guardShadow * 0.24;
      g *= 1 - guardShadow * 0.28;
      b *= 1 - guardShadow * 0.14;

      // Subtle warm rose-ivory claw at extreme base (v < 0.12)
      const clawLight = (1 - smoothstep(0.0, 0.12, v)) * (1 - smoothstep(0.18, 0.48, absS));
      r = lerp(r, pal.clawR, clawLight * 0.3);
      g = lerp(g, pal.clawG, clawLight * 0.3);
      b = lerp(b, pal.clawB, clawLight * 0.28);

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[idx] = _tmpColor.r;
      colArr[idx + 1] = _tmpColor.g;
      colArr[idx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

function getGrafinDianaReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.072, -0.78),
    new THREE.Vector2(0.095, -0.6),
    new THREE.Vector2(0.15, -0.45),
    new THREE.Vector2(0.264, -0.285),
    new THREE.Vector2(0.332, -0.152),
    new THREE.Vector2(0.312, -0.055),
    new THREE.Vector2(0.232, -0.005),
    new THREE.Vector2(0.084, 0.005),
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

  const length = 1.4 * lengthScale;
  const maxHalfW = 0.15 * widthScale;

  const baseTilt = lerp(0.22, 2.06, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.24, 1.2, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.068, 2)) * 0.24;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.048 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.33, 0.338, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.23, bloom);
    const spineY =
      lerp(-0.162, -0.136, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.31, bloom) +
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

/**
 * Thick, leathery, glossy Kordes ADR serrated leaflet geometry for Gräfin Diana.
 */
function createGrafinDianaLeafletGeometry(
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
  const asym = (rng() - 0.5) * 0.026;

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
    const serration = 1 + (saw - 0.35) * 0.108 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.72) * length * 0.18 + Math.sin(v * Math.PI) * length * 0.04;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.32;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.115 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.042 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.2 + seed) * width * 0.011 * toothMask;
      const cushion = Math.sin(v * teethCount * Math.PI) * (1 - absS) * absS * width * 0.011;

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
    new THREE.Vector3(0, 0.13 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.11 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.026 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createGrafinDianaLeafletGeometry(0.28 * scale, 0.084 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.025 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createGrafinDianaLeafletGeometry(0.98 * scale, 0.63 * scale, seed + 1);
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
      const lGeo = createGrafinDianaLeafletGeometry(
        0.74 * scale * latScale,
        0.49 * scale * latScale,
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

/**
 * Bold, prominent curved burgundy-brown prickles authentic to Kordes 'Gräfin Diana'.
 */
function createGrafinDianaThornGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 12;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.32);
    const radY = 0.074 * radiusFactor;
    const radZ = 0.028 * radiusFactor;
    const cx = v * 0.158;
    const cy = -Math.pow(v, 2.02) * 0.102;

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

interface GrafinDianaMaterials {
  petalMaterial: THREE.MeshPhysicalMaterial;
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

function createGrafinDianaMaterials(maxAnisotropy: number): GrafinDianaMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createGrafinDianaPetalTextures(maxAnisotropy);
  const sepalTextures = createGrafinDianaSepalTextures(maxAnisotropy);
  const leafTextures = createGrafinDianaLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // === Signature Two-Sided Glowing Crimson-Magenta vs. Dark Velvet-Burgundy Material ===
  // Inner face (!gl_FrontFacing): luminous, radiant velvety raspberry-crimson / electric magenta-red
  // Outer reverse face (gl_FrontFacing): strikingly dark, plush blackish-burgundy / deep plum-wine!
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.02,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    sheen: 0.86,
    sheenColor: new THREE.Color('#ec2476'),
    sheenRoughness: 0.48,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  petalMaterial.customProgramCacheKey = () => 'grafin-diana-two-sided-crimson-burgundy-v3';
  petalMaterial.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `#include <color_fragment>
      if ( gl_FrontFacing ) {
        // Outer/reverse surface: deep velvety black-burgundy / wine-plum shadow
        diffuseColor.rgb *= vec3( 0.62, 0.54, 0.84 );
      } else {
        // Inner/face surface: vibrant, luminous raspberry-crimson / magenta-red glow
        diffuseColor.rgb *= vec3( 1.15, 0.90, 1.04 );
      }`
    );
  };
  materials.push(petalMaterial);

  // Signature Kordes ADR glossy deep emerald-dark green foliage (照り葉!)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dde8d2'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.54,
    clearcoatRoughness: 0.24,
    specularIntensity: 0.56,
    specularColor: new THREE.Color('#e0ecda'),
    reflectivity: 0.44,
    sheen: 0.1,
    sheenColor: new THREE.Color('#4a763a'),
    sheenRoughness: 0.68,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dce6cf'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.012,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.14,
    clearcoatRoughness: 0.5,
    reflectivity: 0.28,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e0e8d4'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.6,
    reflectivity: 0.22,
    sheen: 0.24,
    sheenColor: new THREE.Color('#c8c4c4'),
    sheenRoughness: 0.8,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6c2232'),
    roughness: 0.4,
    metalness: 0.02,
    clearcoat: 0.24,
    clearcoatRoughness: 0.36,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6aa28'),
    emissive: new THREE.Color('#422000'),
    emissiveIntensity: 0.28,
    roughness: 0.54,
    metalness: 0.04,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#542a00'),
    emissiveIntensity: 0.42,
    roughness: 0.8,
    metalness: 0.0,
    sheen: 0.72,
    sheenColor: new THREE.Color('#ffdc68'),
    sheenRoughness: 0.54,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d6d096'),
    emissive: new THREE.Color('#241c06'),
    emissiveIntensity: 0.16,
    roughness: 0.54,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f0c044'),
    emissive: new THREE.Color('#402200'),
    emissiveIntensity: 0.3,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#220412'),
    roughness: 0.94,
    metalness: 0.0,
  });
  materials.push(discMat);

  return {
    petalMaterial,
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

interface GrafinDianaHeadLod {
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
  seedOffset?: number;
}

function buildGrafinDianaFlowerHead(mats: GrafinDianaMaterials, lod: GrafinDianaHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'GrafinDianaFlowerHead';

  const rng = mulberry32(2012 + (lod.seedOffset ?? 0)); // Kordes Parfuma® 2012
  const petals: GrafinDianaPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < petalCount; i++) {
    const t = i / (petalCount - 1);
    const angle = i * GOLDEN_ANGLE + (rng() - 0.5) * 0.04;

    const scallopParams: ScallopParams = {
      t,
      notchStrength: lerp(0.015, 0.036, t) * (0.72 + rng() * 0.56),
      scallopFreq1: Math.PI * (1.8 + rng() * 1.25),
      scallopPhase1: rng() * Math.PI * 2,
      scallopFreq2: Math.PI * (3.1 + rng() * 1.45),
      scallopPhase2: rng() * Math.PI * 2,
      scallopAmp: lerp(0.76, 1.04, Math.sin(t * Math.PI * 0.85)) * (0.85 + rng() * 0.3),
    };

    const geo = createGrafinDianaPetalGeometry(scallopParams, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `GrafinDianaPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      angle,
      widthScale: 0.94 + rng() * 0.13,
      heightScale: 0.94 + rng() * 0.12,
      cupDepthScale: 0.92 + rng() * 0.16,
      twistOffset: 0.22 * (1 - t) + 0.02 + (rng() - 0.5) * 0.055,
      macroFreq: Math.PI * (1.1 + rng() * 0.5),
      macroPhase: rng() * Math.PI * 2,
      macroAmp: lerp(0.034, 0.044, Math.sin(t * Math.PI * 0.85)) * (0.82 + rng() * 0.36),
      ruffleFreq: Math.PI * (2.2 + rng() * 1.25),
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: lerp(0.044, 0.05, Math.sin(t * Math.PI * 0.82)) * (0.84 + rng() * 0.34),
      microFreq: Math.PI * (4.1 + rng() * 1.3),
      microPhase: rng() * Math.PI * 2,
      microAmp: lerp(0.008, 0.014, t) * (0.8 + rng() * 0.4),
      ...scallopParams,
      lipCurlBoost: 0.88 + rng() * 0.24,
      tiltJitter: (rng() - 0.5) * 0.048,
      radialJitter: (rng() - 0.5) * 0.007,
      asymBias: (rng() - 0.5) * 0.42,
      toneJitter: (((i * 37) % 13) / 12 - 0.5) * 0.052,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getGrafinDianaReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.26, 0.19, 0.088, lod.lowPolyStamen ? 14 : 26);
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
      height: lerp(0.18, 0.28, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.07,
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
    ? new THREE.IcosahedronGeometry(0.0148, 0)
    : new THREE.CapsuleGeometry(0.013, 0.0148, 5, 8);
  antherGeo.scale(1.12, 0.82, 0.94);
  geometries.push(antherGeo);

  const filamentInst = new THREE.InstancedMesh(filamentGeo, mats.filamentMat, STAMEN_COUNT);
  filamentInst.name = 'StamenFilaments';
  filamentInst.castShadow = false;
  filamentInst.receiveShadow = true;
  stamenGroup.add(filamentInst);

  const antherInst = new THREE.InstancedMesh(antherGeo, mats.antherMat, STAMEN_COUNT);
  antherInst.name = 'StamenAnthers';
  antherInst.castShadow = false;
  antherInst.receiveShadow = true;

  const tmpColor = new THREE.Color();
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const s = stamenSpecs[i].colorShade;
    tmpColor.setRGB(
      lerp(0.95, 1.0, s),
      lerp(0.68, 0.84, s),
      lerp(0.1, 0.22, s),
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
      radius: Math.sqrt(f) * 0.045,
      height: lerp(0.15, 0.21, rng()),
      lean: Math.sqrt(f) * 0.12 + (rng() - 0.5) * 0.04,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0038,
    0.0058,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0094, 0)
    : new THREE.SphereGeometry(0.0094, 8, 6);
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
      widthScale: 0.92 + rng() * 0.15,
      curlJitter: (rng() - 0.5) * 0.15,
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
    // Ultra-double Parfuma® rosette: stamens stay tucked deep inside until bloom > 0.86
    const stamenSpread = smoothstep(0.84, 1.0, bloom);
    const heightScale = lerp(0.5, 0.85, smoothstep(0.8, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.84;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.018, lerp(0.036, 0.072, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.052;

      const lean =
        lerp(0.04, lerp(0.1, 0.28, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.024, innerBound - 0.022);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.5, 0.9, smoothstep(0.84, 1.0, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.52, 0.84, smoothstep(0.8, 1.0, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const by = 0.052;
      const lean = ps.lean * lerp(0.35, 1.0, stamenSpread);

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
      dummyScale.setScalar(lerp(0.54, 0.88, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    const pal = sampleGrafinDianaPalette(b, _paletteScratch);

    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateGrafinDianaPetalGeometryAndColor(p, b, pal);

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
          0.0068,
          b < 0.72 ? 0.22 : 0.14,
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

export function createGrafinDianaPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createGrafinDianaMaterials(maxAnisotropy);
  let stageCounter = 0;
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const idx = stageCounter++;
      const built = buildGrafinDianaFlowerHead(mats, {
        petalCount: 48,
        segsU: 13,
        segsV: 10,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 16,
        pistilCount: 6,
        shellCols: 88,
        shellRows: 68,
        lowPolyStamen: true,
        seedOffset: idx * 101,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.72,
        true // syncDynamicColors = true so potted blooms showcase dark-burgundy cup -> glowing crimson-magenta rosette!
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural W. Kordes' Söhne Parfuma® 'Gräfin Diana' (グレーフィン ディアナ)
 * cut-flower stem:
 * - Monumental ~10.8 cm two-tone velvet bloom with 68 petals: glowing raspberry-crimson / electric
 *   magenta-red ruffled nostalgic rosette heart framed by bold, dark velvet-burgundy reflexed guard petals!
 * - Accompanied by a plump opening deep-cupped companion bloom (dark burgundy pointed outer petals
 *   cradling a vivid crimson-magenta swirled center!)
 * - Glossy dark emerald Kordes ADR compound foliage and bold curved burgundy-brown thorns
 */
export function buildGrafinDianaRose(maxAnisotropy = 8, initialBloom = 0.62): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'GrafinDianaRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createGrafinDianaMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  // === Primary Hero Bloom ===
  const heroHead = buildGrafinDianaFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 26,
    segsV: 20,
    sepalSegsU: 7,
    sepalSegsV: 14,
    stamenCount: 36,
    pistilCount: 12,
    shellCols: 152,
    shellRows: 120,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  heroHead.flowerHead.position.set(0.0, 0.54, 0.06);
  heroHead.flowerHead.rotation.set(0.14, 0.06, -0.04);
  heroHead.flowerHead.updateMatrix();
  group.add(heroHead.flowerHead);

  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Thick, Sturdy Kordes Parfuma® Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.024, -1.0, receptacleJoin.z - 0.02),
    new THREE.Vector3(-0.05, -2.25, 0.04),
    new THREE.Vector3(-0.14, -3.55, 0.09),
    new THREE.Vector3(-0.2, -4.55, 0.11),
  ]);
  const stemRadius = 0.078;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#8ea072', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Opening Deep-Cupped Side Bloom (dark black-burgundy pointed outer petals cradling glowing magenta heart!) ===
  const budHead = buildGrafinDianaFlowerHead(mats, {
    petalCount: 44,
    segsU: 16,
    segsV: 13,
    sepalSegsU: 5,
    sepalSegsV: 10,
    stamenCount: 14,
    pistilCount: 6,
    shellCols: 96,
    shellRows: 76,
    lowPolyStamen: false,
    seedOffset: 419,
  });
  budHead.flowerHead.name = 'GrafinDianaSideBud';
  budHead.flowerHead.position.set(1.82, 0.78, -0.62);
  budHead.flowerHead.rotation.set(0.24, 0.28, -0.26);
  budHead.flowerHead.scale.setScalar(0.76);
  budHead.flowerHead.updateMatrix();
  group.add(budHead.flowerHead);

  const budJoinPt = new THREE.Vector3(0, -0.68, 0).applyMatrix4(budHead.flowerHead.matrix);
  const stemAttach = stemCurve.getPoint(0.22);
  const budMidPt = stemAttach
    .clone()
    .lerp(budJoinPt, 0.5)
    .add(new THREE.Vector3(0.28, -0.1, -0.12));
  const pedCurve = new THREE.CatmullRomCurve3([stemAttach, budMidPt, budJoinPt]);
  const pedGeo = new THREE.TubeGeometry(pedCurve, 18, 0.036, 10, false);
  geometries.push(pedGeo);
  const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
  pedMesh.name = 'SideBudPedicel';
  pedMesh.castShadow = true;
  pedMesh.receiveShadow = true;
  group.add(pedMesh);

  const allFlowerCollisionMeshes: THREE.Mesh[] = [
    ...heroHead.flowerCollisionMeshes,
    ...budHead.flowerCollisionMeshes,
  ];

  // === Prominent Curved Burgundy Thorns ===
  const thornGeo = createGrafinDianaThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.16, angle: 0.45, scale: 0.92 },
    { t: 0.25, angle: -1.52, scale: 0.98 },
    { t: 0.34, angle: 2.15, scale: 1.05 },
    { t: 0.44, angle: -0.42, scale: 1.08 },
    { t: 0.53, angle: 1.68, scale: 1.04 },
    { t: 0.62, angle: -2.05, scale: 1.12 },
    { t: 0.71, angle: 0.68, scale: 1.06 },
    { t: 0.8, angle: -1.18, scale: 1.02 },
    { t: 0.89, angle: 2.48, scale: 0.96 },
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

  // === Glossy Dark Green Kordes ADR Compound Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.29, azimuth: -1.08, pitch: -0.26, scale: 0.92, leaflets: 3, seed: 20121 },
    { t: 0.51, azimuth: 2.86, pitch: -0.22, scale: 1.06, leaflets: 5, seed: 20122 },
    { t: 0.74, azimuth: 0.74, pitch: -0.2, scale: 1.02, leaflets: 5, seed: 20123 },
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
    budHead.updateHead(clamp01(currentBloom * 0.44));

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
      budHead.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
