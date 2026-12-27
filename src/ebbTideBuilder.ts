import * as THREE from 'three';
import {
  createEbbTideLeafTextures,
  createEbbTidePetalTextures,
  createEbbTideSepalTextures,
} from './ebbTideTextures';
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

interface EbbTidePetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (swirling inner heart) -> 1 (outermost ruffled guard petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  twistOffset: number;
  // Lush old-fashioned ruffled velvet wave parameters (エブタイド特有の波打つクラシカル八重弁)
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

interface EbbTideColorKeyframe {
  bloom: number;
  inner: RGBTuple;
  mid: RGBTuple;
  outer: RGBTuple;
  claw: RGBTuple;
  rim: RGBTuple;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 42; // Authentic Weeks Roses 'Ebb Tide' (35-45 ruffled old-fashioned petals)
const SPINE_SAMPLES = 56;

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
 * Botanical color progression for Weeks Roses 'Ebb Tide' (エブタイド / WEKsmopur):
 * - 0.00 (つぼみ): Deep, dark smoky near-black plum / eggplant-purple bud
 * - 0.36 (咲き始め・濃プラムカップ): Saturated velvety deep royal plum-purple cup with warm wine heart
 * - 0.68 (満開・スモーキープラム): Signature deep smoky plum-purple ruffled cup-to-rosette with
 *   silvery-mauve highlights along rolling crests
 * - 1.00 (開き切り・ブルーイング紫): Classic Ebb Tide bluing (ブルーイング) — shifting smoothly into
 *   mysterious smoky dusk-violet / antique slate-plum as the swirling heart eases open!
 */
const EBB_TIDE_COLOR_KEYFRAMES: EbbTideColorKeyframe[] = [
  {
    bloom: 0.0,
    inner: { r: 0.36, g: 0.075, b: 0.3 },
    mid: { r: 0.31, g: 0.068, b: 0.27 },
    outer: { r: 0.24, g: 0.055, b: 0.22 },
    claw: { r: 0.62, g: 0.54, b: 0.56 },
    rim: { r: 0.21, g: 0.05, b: 0.21 },
  },
  {
    bloom: 0.36,
    inner: { r: 0.45, g: 0.088, b: 0.39 },
    mid: { r: 0.51, g: 0.115, b: 0.46 },
    outer: { r: 0.41, g: 0.105, b: 0.4 },
    claw: { r: 0.78, g: 0.71, b: 0.72 },
    rim: { r: 0.36, g: 0.095, b: 0.38 },
  },
  {
    bloom: 0.68,
    inner: { r: 0.43, g: 0.105, b: 0.44 },
    mid: { r: 0.52, g: 0.165, b: 0.54 },
    outer: { r: 0.47, g: 0.185, b: 0.53 },
    claw: { r: 0.84, g: 0.79, b: 0.81 },
    rim: { r: 0.52, g: 0.235, b: 0.59 },
  },
  {
    bloom: 1.0,
    inner: { r: 0.44, g: 0.165, b: 0.52 },
    mid: { r: 0.52, g: 0.255, b: 0.64 },
    outer: { r: 0.55, g: 0.32, b: 0.69 },
    claw: { r: 0.88, g: 0.84, b: 0.87 },
    rim: { r: 0.63, g: 0.415, b: 0.76 },
  },
];

interface SampledEbbTidePalette {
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

const _paletteScratch: SampledEbbTidePalette = {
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

function sampleEbbTidePalette(
  bloom: number,
  out: SampledEbbTidePalette
): SampledEbbTidePalette {
  const b = clamp01(bloom);
  let k0 = EBB_TIDE_COLOR_KEYFRAMES[0];
  let k1 = EBB_TIDE_COLOR_KEYFRAMES[EBB_TIDE_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < EBB_TIDE_COLOR_KEYFRAMES.length - 1; i++) {
    const a = EBB_TIDE_COLOR_KEYFRAMES[i];
    const c = EBB_TIDE_COLOR_KEYFRAMES[i + 1];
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
  notchStrength: number;
  scallopFreq1: number;
  scallopPhase1: number;
  scallopFreq2: number;
  scallopPhase2: number;
  scallopAmp: number;
}

/**
 * Rim-aligned ruffled obovate contour for Weeks Roses 'Ebb Tide':
 * Plush, rounded old-fashioned petals with soft, romantic scalloped-wavy margins
 * that swirl richly in the cup center and undulate gracefully around the outer rosette.
 */
function evalEbbTideRuffledCoords(
  s: number,
  v: number,
  sp: ScallopParams
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.492));
  const edgeFade = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.488)), 1.05);

  const notchDip = Math.exp(-s2 * 14.5) * sp.notchStrength;
  const scallop =
    (Math.sin(s * sp.scallopFreq1 + sp.scallopPhase1) * 0.044 +
      Math.sin(s * sp.scallopFreq2 + sp.scallopPhase2) * 0.017) *
    edgeFade *
    sp.scallopAmp;

  const baseRimY = 0.16 + 0.84 * Math.pow(cosTerm, 0.65) - notchDip;
  const rimY = Math.max(0.15, Math.min(1.07, baseRimY + scallop));

  const sideScallop =
    Math.sin(s * sp.scallopFreq1 * 0.8 + sp.scallopPhase2) * 0.022 * edgeFade * sp.scallopAmp;
  const rimX = Math.sin(s * Math.PI * 0.78) + sideScallop * Math.sign(s || 1) * Math.abs(s);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.18, rimX, Math.pow(v, 0.65));
  return { xNorm, vEff };
}

/**
 * Allocates an Ebb Tide petal BufferGeometry with wavy rim-aligned UVs and a dynamic
 * vertex color buffer updated smoothly per bloom stage.
 */
function createEbbTidePetalGeometry(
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
      const { xNorm, vEff } = evalEbbTideRuffledCoords(s, v, sp);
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
      // Winding order: +Z faces outward (abaxial/reverse face = gl_FrontFacing),
      // -Z faces inward (adaxial/inner smoky plum face = !gl_FrontFacing).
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
 * Updates BOTH the 3D old-fashioned ruffled cup-to-rosette geometry AND the dynamic
 * smoky-plum -> bluing-violet vertex colors of a Weeks Roses 'Ebb Tide' petal:
 *
 * - bloom = 0.00 (つぼみ): Plump, dark smoky near-black plum ovoid bud tightly cupped.
 * - bloom = 0.36 (咲き始め): Deep velvety royal-plum old-fashioned cup with tightly swirled center.
 * - bloom = 0.68 (満開カップ〜ロゼット): Signature Ebb Tide ruffled deep smoky-plum double —
 *   richly swirled velvety center framed by plush cupped-and-ruffled outer petals whose rolling
 *   margins flash cool silvery-mauve reverse highlights!
 * - bloom = 1.00 (開き切り・ブルーイング紫): Opulent antique dusk-violet / slate-plum open rosette
 *   that gently parts the swirled center to reveal a hint of golden-amber stamens.
 */
function updateEbbTidePetalGeometryAndColor(
  petal: EbbTidePetalData,
  bloom: number,
  pal: SampledEbbTidePalette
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

  const innerCore = 1 - smoothstep(0.0, 0.36, t);
  const midCup = smoothstep(0.16, 0.48, t) * (1 - smoothstep(0.76, 0.96, t));
  const outerGuard = smoothstep(0.74, 0.98, t);
  const outerFactor = Math.pow(t, 0.98);

  // Staged old-fashioned opening: outer and mid petals unfold into a lush cupped rosette
  // while the ruffled swirling inner heart stays richly cupped until bloom > 0.72!
  const outerOpen = Math.pow(bloom, 0.78);
  const midOpen = Math.pow(bloom, 0.94);
  const coreOpen = smoothstep(0.7, 1.0, bloom);
  const openBlend = lerp(
    lerp(coreOpen, midOpen, smoothstep(0.0, 0.46, t)),
    outerOpen,
    outerGuard
  );

  // Calibrated medium-large Floribunda proportions (~7.5 cm diameter at default bloom 0.68)
  const baseHeight = lerp(0.68, 1.1, Math.pow(t, 0.74));
  const height = baseHeight * heightScale * lerp(0.88, 1.06, bloom);
  const maxHalfWidth = lerp(0.32, 0.74, Math.pow(t, 0.62)) * widthScale * lerp(0.88, 1.06, bloom);

  // Compact swirling inner core -> gently parting at late bloom (0.85..1.0)
  const budRBase = lerp(0.028, 0.245, Math.pow(t, 1.16));
  const openRBase = lerp(0.115, 0.315, Math.pow(t, 1.04));
  const rBase =
    lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.5, t))) + radialJitter;

  const yBase =
    lerp(0.11, -0.048, Math.pow(t, 0.88)) -
    coreOpen * innerCore * 0.048 -
    outerGuard * smoothstep(0.5, 1.0, bloom) * 0.028;

  // Spine inclination: plump cupped inner rosette -> rounded cupped middle -> graceful saucer skirt
  const budTilt = lerp(0.06, 0.31, Math.pow(t, 1.2));
  const midStageTilt =
    lerp(0.18, 1.04, Math.pow(t, 0.88)) + outerGuard * lerp(0.06, 0.22, outerOpen);
  const fullStageTilt =
    lerp(0.54, 1.32, Math.pow(t, 0.86)) + outerGuard * lerp(0.08, 0.24, outerOpen);
  const targetTilt = lerp(midStageTilt, fullStageTilt, smoothstep(0.68, 1.0, bloom));
  const tilt = lerp(budTilt, targetTilt, openBlend) + tiltJitter * (0.35 + 0.65 * bloom);

  // Rich old-fashioned cupped belly (retains a deeper romantic cup than flat modern roses!)
  const bellyBulgeAngle =
    lerp(0.22, 0.34, Math.sin(t * Math.PI * 0.88)) * lerp(1.0, 0.68, openBlend);
  const upperInwardCup =
    lerp(0.76, 0.36, outerFactor) * lerp(1.14, 0.5, openBlend) * cupDepthScale;

  // Graceful outward-rolling ruffled edge on mid & outer petals so smoky face & silvery-mauve reverse interplay
  const baseLipCurl =
    (lerp(0.14, 0.64, Math.pow(t, 0.86)) * lerp(0.1, 0.98, openBlend) +
      innerCore * smoothstep(0.66, 1.0, bloom) * 0.16) *
    lipCurlBoost;

  const baseCupRadius =
    lerp(0.16, 0.82, Math.pow(t, 0.9)) *
    lerp(0.82, 1.24, openBlend) *
    (1 + outerGuard * 0.16 * outerOpen);

  // Pre-integrate spine lookup table
  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.44, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.12, 0.78, vv), 1.05);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.52, 1.0, vv), 1.48);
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

  const maxWrapAngle = lerp(1.48, 0.74, outerFactor) * lerp(1.08, 0.72, openBlend);
  // Fluid romantic velvet ruffles present throughout mid-cup & swirling heart!
  const ruffleBloomScale = lerp(0.18, 1.12, Math.pow(bloom, 0.66));
  const tierRuffleGain = lerp(0.88, 1.2, midCup) * lerp(1.0, 1.12, outerGuard);

  // Per-tier base color interpolated across inner -> mid -> outer
  let tierR: number;
  let tierG: number;
  let tierB: number;
  if (t < 0.52) {
    const f = smoothstep(0.0, 0.52, t);
    tierR = lerp(pal.innerR, pal.midR, f);
    tierG = lerp(pal.innerG, pal.midG, f);
    tierB = lerp(pal.innerB, pal.midB, f);
  } else {
    const f = smoothstep(0.52, 1.0, t);
    tierR = lerp(pal.midR, pal.outerR, f);
    tierG = lerp(pal.midG, pal.outerG, f);
    tierB = lerp(pal.midB, pal.outerB, f);
  }

  // Subtle organic petal-to-petal hue variation (richer plum vs slightly cooler violet)
  tierR = clamp01(tierR + toneJitter * 0.55);
  tierG = clamp01(tierG + toneJitter * 0.22);
  tierB = clamp01(tierB + toneJitter * 0.45);

  const innerAO = lerp(0.68, 0.94, Math.pow(t, 0.7));
  const bluingAmount = smoothstep(0.45, 1.0, bloom);

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const macroEnv = Math.pow(smoothstep(0.2, 1.0, v), 1.22);
    const mesoEnv = Math.pow(smoothstep(0.26, 1.0, v), 1.44);
    const microEnv = Math.pow(smoothstep(0.56, 1.0, v), 1.72);
    const shoulderRollV = Math.pow(smoothstep(0.48, 0.98, v), 1.5);

    // Vertical color ramp: deep velvety shadow at base -> rich plum mid-blade -> smoky rim
    const vShade = lerp(innerAO, 1.04, smoothstep(0.06, 0.62, v));
    const rimZone = smoothstep(0.76, 1.0, v);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;

      const { xNorm, vEff } = evalEbbTideRuffledCoords(s, v, petal);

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
        baseCupRadius + vEff * lerp(0.05, 0.26, outerFactor) * lerp(0.5, 1.25, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.8 + 0.2 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.1, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, outerGuard * 0.3 * outerOpen);

      const cupVertFade = smoothstep(0.06, 0.36, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.88, 0.52, outerGuard * outerOpen) *
        cupVertFade;

      // Plump dark smoky-plum bud enclosure when bloom -> 0
      const budHug =
        smoothstep(0.36, 1.0, vEff) *
        (1 - outerGuard * lerp(0.18, 0.72, openBlend)) *
        lerp(0.36, 0.02, openBlend);
      px *= 1 - budHug;
      px += asymBias * vEff * maxHalfWidth * 0.085;

      // === Old-Fashioned Swirling Velvet Ruffles (Ebb Tide signature texture!) ===
      const driftS = s + asymBias * 0.09 * vEff;
      const cornerSoften = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.485)), 0.6);
      const edgePresence = 0.22 + 0.78 * cornerSoften;

      const wMacro = Math.sin(driftS * macroFreq + macroPhase + vEff * 0.88);
      const wMeso = Math.sin(driftS * ruffleFreq + rufflePhase + vEff * 1.15);
      const wMicro = Math.sin(driftS * microFreq + microPhase - vEff * 1.48);
      const dwMeso = Math.cos(driftS * ruffleFreq + rufflePhase + vEff * 1.15);

      const ruffleScale = height * ruffleBloomScale * tierRuffleGain;

      const outwardWave =
        (wMacro * macroAmp * macroEnv * (0.36 + 0.64 * cornerSoften) +
          (wMeso + 0.15) * ruffleAmp * mesoEnv * edgePresence +
          wMicro * microAmp * microEnv * edgePresence) *
        ruffleScale;

      const shoulderRecurve =
        s2 * shoulderRollV * lerp(0.025, 0.135, Math.pow(t, 0.92)) * openBlend * height;
      const tangentCurl =
        (wMeso * ruffleAmp * 0.52 * mesoEnv * edgePresence +
          wMacro * macroAmp * 0.34 * macroEnv * (0.36 + 0.64 * cornerSoften) +
          wMicro * microAmp * 0.24 * microEnv * edgePresence) *
        ruffleScale *
        smoothstep(0.44, 1.0, v);

      const gather = 1 - Math.min(0.075, dwMeso * dwMeso * mesoEnv * ruffleAmp * 0.82);
      px *= gather;

      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const totalNormalDisp = outwardWave + shoulderRecurve * 0.6;
      const totalTangentDisp = -tangentCurl * 0.52 - shoulderRecurve * 0.22;

      let finalX = px * (1 - shoulderRollV * s2 * 0.045 * outerFactor);
      let finalY = spineY + liftCupY + normY * totalNormalDisp + tanY * totalTangentDisp;
      let finalZ = spineZ + radialCupZ + normZ * totalNormalDisp + tanZ * totalTangentDisp;

      // Swirling old-fashioned rose heart twist (stronger in the inner petals!)
      const spiralTwist =
        twistOffset * vEff * lerp(1.02, 0.44, coreOpen) * (0.56 + 0.44 * innerCore);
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

      // === Dynamic Smoky-Plum -> Bluing Dusk-Violet Vertex Color ===
      let r = tierR * vShade;
      let g = tierG * vShade;
      let b = tierB * vShade;

      // Rim modulation: in bud & early cup, edges deepen to smoky eggplant; at full/mature bloom,
      // outer ruffled rims catch cool smoky-lavender bluing!
      const rimMask = rimZone * (0.68 + 0.32 * absS) * lerp(0.45, 0.86, outerFactor);
      r = lerp(r, pal.rimR, rimMask * 0.58);
      g = lerp(g, pal.rimG, rimMask * 0.58);
      b = lerp(b, pal.rimB, rimMask * 0.62);

      // Subtle cool smoky-blue patina on outermost mature guard petals (authentic Ebb Tide bluing)
      const guardBlue = outerGuard * bluingAmount * smoothstep(0.35, 0.95, v) * 0.22;
      r = lerp(r, pal.rimR * 0.94, guardBlue);
      g = lerp(g, pal.rimG * 0.96, guardBlue);
      b = lerp(b, Math.min(1.0, pal.rimB * 1.04), guardBlue);

      // Subtle creamy-silver fleck right at the extreme basal claw (v < 0.14)
      const clawLight = (1 - smoothstep(0.0, 0.14, v)) * (1 - smoothstep(0.18, 0.5, absS));
      r = lerp(r, pal.clawR, clawLight * 0.44);
      g = lerp(g, pal.clawG, clawLight * 0.44);
      b = lerp(b, pal.clawB, clawLight * 0.42);

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[idx] = _tmpColor.r;
      colArr[idx + 1] = _tmpColor.g;
      colArr[idx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

function getEbbTideReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.066, -0.74),
    new THREE.Vector2(0.088, -0.56),
    new THREE.Vector2(0.142, -0.42),
    new THREE.Vector2(0.248, -0.27),
    new THREE.Vector2(0.308, -0.145),
    new THREE.Vector2(0.288, -0.052),
    new THREE.Vector2(0.214, -0.005),
    new THREE.Vector2(0.078, 0.005),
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

  const length = 1.26 * lengthScale;
  const maxHalfW = 0.14 * widthScale;

  const baseTilt = lerp(0.25, 2.04, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.24, 1.18, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.22;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.044 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.306, 0.314, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.21, bloom);
    const spineY =
      lerp(-0.155, -0.132, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.29, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.02 * (1 - v * 0.6);
      const cup = -s * s * 0.036 * (1 - v * 0.45);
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
 * Healthy, firm, semi-glossy serrated leaflet geometry for Weeks Roses 'Ebb Tide'.
 */
function createEbbTideLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 20;
  const segsV = 42;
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
    const tipSharp = 1 - Math.pow(smoothstep(0.72, 1.0, v), 1.9) * 0.16;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.88, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.74 ? Math.pow(frac / 0.74, 0.9) : (1 - frac) / 0.26;
    const serration = 1 + (saw - 0.35) * 0.105 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.72) * length * 0.18 + Math.sin(v * Math.PI) * length * 0.04;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.3;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.04 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.2 + seed) * width * 0.011 * toothMask;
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

  const rachisLen = (leafletCount === 5 ? 1.52 : 1.02) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.13 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.11 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.024 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createEbbTideLeafletGeometry(0.27 * scale, 0.08 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.024 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createEbbTideLeafletGeometry(0.96 * scale, 0.61 * scale, seed + 1);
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
      const lGeo = createEbbTideLeafletGeometry(
        0.73 * scale * latScale,
        0.48 * scale * latScale,
        seed + 20 + pairIdx * 10 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.024 * scale, pt.y, pt.z);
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
 * Moderate, cleanly curved reddish-plum Floribunda prickle geometry for Ebb Tide.
 */
function createEbbTideThornGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 11;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.34);
    const radY = 0.064 * radiusFactor;
    const radZ = 0.025 * radiusFactor;
    const cx = v * 0.132;
    const cy = -Math.pow(v, 2.0) * 0.084;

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

interface EbbTideMaterials {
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

function createEbbTideMaterials(maxAnisotropy: number): EbbTideMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createEbbTidePetalTextures(maxAnisotropy);
  const sepalTextures = createEbbTideSepalTextures(maxAnisotropy);
  const leafTextures = createEbbTideLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // === Signature Two-Sided Smoky-Plum Velvet Petal Material (Ebb Tide) ===
  // Inner face (!gl_FrontFacing): deep, lush velvety smoky royal plum-purple
  // Outer reverse face (gl_FrontFacing): cool smoky silvery-mauve / slate-violet patina
  // Paired with rich violet-plum sheen so ruffled crests catch velvety highlights!
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.02,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    sheen: 0.96,
    sheenColor: new THREE.Color('#9a4ec0'),
    sheenRoughness: 0.56,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  petalMaterial.customProgramCacheKey = () => 'ebb-tide-two-sided-smoky-plum-velvet-v1';
  petalMaterial.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `#include <color_fragment>
      if ( gl_FrontFacing ) {
        // Outer/reverse petal surface: cooler smoky slate-mauve / silvery-plum undertone
        diffuseColor.rgb *= vec3( 0.80, 0.84, 1.05 );
      } else {
        // Inner/face petal surface: deeper, richer velvety royal plum-purple
        diffuseColor.rgb *= vec3( 1.08, 0.90, 1.02 );
      }`
    );
  };
  materials.push(petalMaterial);

  // Healthy, semi-glossy dark-to-medium green foliage
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e4eedb'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.34,
    clearcoatRoughness: 0.34,
    specularIntensity: 0.42,
    specularColor: new THREE.Color('#d8e6ce'),
    reflectivity: 0.34,
    sheen: 0.12,
    sheenColor: new THREE.Color('#507c40'),
    sheenRoughness: 0.72,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2ebd6'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.011,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.58,
    reflectivity: 0.24,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e4ecd8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.68,
    reflectivity: 0.18,
    sheen: 0.26,
    sheenColor: new THREE.Color('#c8d4c0'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  // Reddish-plum woody prickles
  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6b3040'),
    roughness: 0.44,
    metalness: 0.02,
    clearcoat: 0.18,
    clearcoatRoughness: 0.4,
  });
  materials.push(thornMaterial);

  // Warm golden-amber stamens peeking softly when fully opened (striking against deep plum!)
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ebb028'),
    emissive: new THREE.Color('#462400'),
    emissiveIntensity: 0.3,
    roughness: 0.54,
    metalness: 0.04,
    sheen: 0.4,
    sheenColor: new THREE.Color('#ffd86e'),
    sheenRoughness: 0.52,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#5a2e00'),
    emissiveIntensity: 0.46,
    roughness: 0.8,
    metalness: 0.0,
    sheen: 0.78,
    sheenColor: new THREE.Color('#ffe068'),
    sheenRoughness: 0.54,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dad698'),
    emissive: new THREE.Color('#282006'),
    emissiveIntensity: 0.18,
    roughness: 0.54,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f4c442'),
    emissive: new THREE.Color('#442600'),
    emissiveIntensity: 0.34,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#1c0820'),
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

interface EbbTideHeadLod {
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

function buildEbbTideFlowerHead(mats: EbbTideMaterials, lod: EbbTideHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'EbbTideFlowerHead';

  const rng = mulberry32(2006 + (lod.seedOffset ?? 0)); // Weeks Roses 2006
  const petals: EbbTidePetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < petalCount; i++) {
    const t = i / (petalCount - 1);
    const angle = i * GOLDEN_ANGLE + (rng() - 0.5) * 0.042;

    // Romantic old-fashioned ruffled waves (2.2..3.8 fluid lobes per petal)
    const scallopParams: ScallopParams = {
      notchStrength: lerp(0.012, 0.038, t) * (0.72 + rng() * 0.56),
      scallopFreq1: Math.PI * (1.85 + rng() * 1.35),
      scallopPhase1: rng() * Math.PI * 2,
      scallopFreq2: Math.PI * (3.2 + rng() * 1.55),
      scallopPhase2: rng() * Math.PI * 2,
      scallopAmp: lerp(0.64, 1.12, t) * (0.85 + rng() * 0.3),
    };

    const geo = createEbbTidePetalGeometry(scallopParams, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `EbbTidePetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.93 + rng() * 0.14,
      heightScale: 0.93 + rng() * 0.13,
      cupDepthScale: 0.92 + rng() * 0.16,
      twistOffset: 0.18 * (1 - t) + 0.025 + (rng() - 0.5) * 0.055,
      macroFreq: Math.PI * (1.08 + rng() * 0.52),
      macroPhase: rng() * Math.PI * 2,
      macroAmp: lerp(0.024, 0.048, t) * (0.82 + rng() * 0.36),
      ruffleFreq: Math.PI * (2.25 + rng() * 1.3),
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: lerp(0.032, 0.062, t) * (0.84 + rng() * 0.34),
      microFreq: Math.PI * (4.3 + rng() * 1.35),
      microPhase: rng() * Math.PI * 2,
      microAmp: lerp(0.007, 0.015, t) * (0.8 + rng() * 0.4),
      ...scallopParams,
      lipCurlBoost: 0.86 + rng() * 0.26,
      tiltJitter: (rng() - 0.5) * 0.052,
      radialJitter: (rng() - 0.5) * 0.007,
      asymBias: (rng() - 0.5) * 0.42,
      toneJitter: (((i * 41) % 13) / 12 - 0.5) * 0.055,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getEbbTideReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.242, 0.18, 0.085, lod.lowPolyStamen ? 14 : 26);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, 0.012, 0);
  flowerHead.add(discMesh);

  // Full old-fashioned double: golden stamens stay tucked deep inside until late full bloom!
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
      height: lerp(0.18, 0.3, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.14,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.88 + rng() * 0.32,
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
    ? new THREE.IcosahedronGeometry(0.0155, 0)
    : new THREE.CapsuleGeometry(0.0135, 0.0155, 5, 8);
  antherGeo.scale(1.14, 0.82, 0.94);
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
      lerp(0.68, 0.85, s),
      lerp(0.1, 0.24, s),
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
      height: lerp(0.16, 0.22, rng()),
      lean: Math.sqrt(f) * 0.14 + (rng() - 0.5) * 0.04,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.004,
    0.006,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0098, 0)
    : new THREE.SphereGeometry(0.0098, 8, 6);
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
    const angle = (i / 5) * Math.PI * 2 + 0.38;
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
      curlJitter: (rng() - 0.5) * 0.16,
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
    const stamenSpread = smoothstep(0.68, 1.0, bloom);
    const heightScale = lerp(0.58, 0.96, smoothstep(0.58, 0.98, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.62;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.022, lerp(0.044, 0.092, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.052;

      const lean =
        lerp(0.04, lerp(0.14, 0.38, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.028, innerBound - 0.026);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.52, 0.98, smoothstep(0.66, 0.96, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.56, 0.92, smoothstep(0.62, 0.96, bloom));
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
      dummyScale.setScalar(lerp(0.55, 0.95, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    const pal = sampleEbbTidePalette(b, _paletteScratch);

    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateEbbTidePetalGeometryAndColor(p, b, pal);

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
          0.0082,
          b < 0.72 ? 0.24 : 0.15,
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

export function createEbbTidePottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createEbbTideMaterials(maxAnisotropy);
  let stageCounter = 0;
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const idx = stageCounter++;
      const built = buildEbbTideFlowerHead(mats, {
        petalCount: 36,
        segsU: 13,
        segsV: 10,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 24,
        pistilCount: 7,
        shellCols: 88,
        shellRows: 68,
        lowPolyStamen: true,
        seedOffset: idx * 97,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.68,
        true // syncDynamicColors = true so potted blooms shift smoothly from smoky black-plum bud -> royal plum -> bluing violet!
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Weeks Roses 'Ebb Tide' (エブタイド / WEKsmopur) cut-flower spray:
 * - Primary hero ruffled smoky-plum double bloom (~7.5 cm calibrated diameter) with 42 velvety
 *   petals that evolve dynamically from dark smoky eggplant-plum bud -> rich royal plum cup-rosette
 *   -> mysterious bluing dusk-violet at full maturity
 * - Accompanied by a cupped royal-plum side bloom and a plump dark black-plum bud (graceful 3-bloom FL spray)
 * - Healthy semi-glossy dark-green compound foliage and moderate recurved reddish-plum prickles
 */
export function buildEbbTideRose(maxAnisotropy = 8, initialBloom = 0.68): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'EbbTideRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createEbbTideMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  // === Primary Hero Bloom ===
  const heroHead = buildEbbTideFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 26,
    segsV: 20,
    sepalSegsU: 7,
    sepalSegsV: 14,
    stamenCount: 54,
    pistilCount: 16,
    shellCols: 152,
    shellRows: 120,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  heroHead.flowerHead.position.set(0.0, 0.55, 0.08);
  heroHead.flowerHead.rotation.set(0.13, 0.06, -0.045);
  heroHead.flowerHead.updateMatrix();
  group.add(heroHead.flowerHead);

  const receptacleJoin = new THREE.Vector3(0, -0.68, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Sturdy Floribunda Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.025, -0.96, receptacleJoin.z - 0.025),
    new THREE.Vector3(-0.055, -2.16, 0.045),
    new THREE.Vector3(-0.16, -3.4, 0.1),
    new THREE.Vector3(-0.22, -4.35, 0.12),
  ]);
  const stemRadius = 0.07;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#94a678', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Companion Spray Bloom & Smoky Black-Plum Bud (Graceful Floribunda Cluster) ===
  interface CompanionSpec {
    attachT: number;
    offset: THREE.Vector3;
    rot: THREE.Euler;
    scale: number;
    bloomMul: number;
    seedOffset: number;
  }

  const companionSpecs: CompanionSpec[] = [
    // Opening cupped smoky royal-plum companion bloom tucked behind-left
    {
      attachT: 0.16,
      offset: new THREE.Vector3(-1.42, 0.86, -0.76),
      rot: new THREE.Euler(0.22, -0.44, 0.32),
      scale: 0.88,
      bloomMul: 0.72,
      seedOffset: 307,
    },
    // Plump dark smoky black-plum bud rising gently on the right
    {
      attachT: 0.21,
      offset: new THREE.Vector3(1.22, 0.74, -0.56),
      rot: new THREE.Euler(0.2, 0.36, -0.3),
      scale: 0.74,
      bloomMul: 0.18,
      seedOffset: 613,
    },
  ];

  const companions: {
    head: ReturnType<typeof buildEbbTideFlowerHead>;
    bloomMul: number;
  }[] = [];
  const allFlowerCollisionMeshes: THREE.Mesh[] = [...heroHead.flowerCollisionMeshes];

  companionSpecs.forEach((spec, idx) => {
    const subHead = buildEbbTideFlowerHead(mats, {
      petalCount: 36,
      segsU: 17,
      segsV: 14,
      sepalSegsU: 5,
      sepalSegsV: 11,
      stamenCount: 30,
      pistilCount: 9,
      shellCols: 100,
      shellRows: 80,
      lowPolyStamen: false,
      seedOffset: spec.seedOffset,
    });
    subHead.flowerHead.name = `EbbTideCompanion_${idx}`;
    subHead.flowerHead.position.copy(spec.offset);
    subHead.flowerHead.rotation.copy(spec.rot);
    subHead.flowerHead.scale.setScalar(spec.scale);
    subHead.flowerHead.updateMatrix();
    group.add(subHead.flowerHead);

    const joinPt = new THREE.Vector3(0, -0.64, 0).applyMatrix4(subHead.flowerHead.matrix);
    const stemAttach = stemCurve.getPoint(spec.attachT);
    const midPt = stemAttach
      .clone()
      .lerp(joinPt, 0.5)
      .add(new THREE.Vector3(spec.offset.x * 0.18, -0.1, spec.offset.z * 0.18));
    const pedCurve = new THREE.CatmullRomCurve3([stemAttach, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 18, 0.033 * spec.scale + 0.01, 10, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `Pedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);

    companions.push({ head: subHead, bloomMul: spec.bloomMul });
    allFlowerCollisionMeshes.push(...subHead.flowerCollisionMeshes);
  });

  // === Moderate Curved Floribunda Thorns ===
  const thornGeo = createEbbTideThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.2, angle: 0.52, scale: 0.84 },
    { t: 0.31, angle: -1.45, scale: 0.9 },
    { t: 0.43, angle: 2.32, scale: 0.96 },
    { t: 0.55, angle: -0.58, scale: 0.94 },
    { t: 0.67, angle: 1.85, scale: 1.0 },
    { t: 0.78, angle: -2.18, scale: 0.92 },
    { t: 0.88, angle: 0.35, scale: 0.86 },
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

  // === Healthy Semi-Glossy Dark-Green Compound Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.28, azimuth: 0.96, pitch: -0.26, scale: 0.9, leaflets: 3, seed: 20061 },
    { t: 0.5, azimuth: 3.08, pitch: -0.22, scale: 1.04, leaflets: 5, seed: 20062 },
    { t: 0.74, azimuth: -1.12, pitch: -0.2, scale: 0.98, leaflets: 5, seed: 20063 },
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
    companions.forEach((c) => {
      c.head.updateHead(clamp01(currentBloom * c.bloomMul));
    });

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
