import * as THREE from 'three';
import {
  createNovalisLeafTextures,
  createNovalisPetalTextures,
  createNovalisSepalTextures,
} from './novalisTextures';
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

interface NovalisPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (tightly packed lilac rosette heart) -> 1 (pointed outer reflexing jewel petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  tipSharpness: number;
  cupDepthScale: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleAmp: number;
  reflexBoost: number;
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

interface NovalisColorKeyframe {
  bloom: number;
  inner: RGBTuple;
  mid: RGBTuple;
  outer: RGBTuple;
  claw: RGBTuple;
  rim: RGBTuple;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 68; // Signature Novalis densely-packed 宝珠弁カップ〜多弁ロゼット (botanically 80+ petals!)
const SPINE_SAMPLES = 48;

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
 * Botanical color progression for W. Kordes' Söhne Märchenrosen 'Novalis' (ノヴァーリス):
 * - 0.00 (つぼみ): Plump rounded-pointed cool dusty-lavender / muted wisteria-violet bud
 * - 0.38 (咲き始め・宝珠カップ): Clear, saturated cool blue-lavender / pure lilac cup with
 *   deeper amethyst-wisteria shadow inside the tightly layered heart
 * - 0.66 (満開・多弁ロゼット): Iconic Novalis cool, translucent blue-lavender / porcelain lilac
 *   (澄んだ青みの藤色・ラベンダー — cooler & purer blue-lilac than orchid-pink roses!)
 * - 1.00 (開き切り・反り返りロゼット): Luminous airy pale silver-lavender / moonlit wisteria
 *   as outer pointed petals gracefully reflex outward!
 */
const NOVALIS_COLOR_KEYFRAMES: NovalisColorKeyframe[] = [
  {
    bloom: 0.0,
    inner: { r: 0.56, g: 0.44, b: 0.72 },
    mid: { r: 0.6, g: 0.49, b: 0.76 },
    outer: { r: 0.62, g: 0.55, b: 0.74 },
    claw: { r: 0.86, g: 0.85, b: 0.89 },
    rim: { r: 0.55, g: 0.44, b: 0.72 },
  },
  {
    bloom: 0.38,
    inner: { r: 0.62, g: 0.48, b: 0.82 },
    mid: { r: 0.71, g: 0.59, b: 0.88 },
    outer: { r: 0.77, g: 0.68, b: 0.91 },
    claw: { r: 0.92, g: 0.9, b: 0.94 },
    rim: { r: 0.74, g: 0.64, b: 0.9 },
  },
  {
    bloom: 0.66,
    inner: { r: 0.66, g: 0.53, b: 0.86 },
    mid: { r: 0.76, g: 0.67, b: 0.92 },
    outer: { r: 0.83, g: 0.76, b: 0.95 },
    claw: { r: 0.94, g: 0.92, b: 0.96 },
    rim: { r: 0.85, g: 0.79, b: 0.97 },
  },
  {
    bloom: 1.0,
    inner: { r: 0.73, g: 0.63, b: 0.89 },
    mid: { r: 0.82, g: 0.75, b: 0.94 },
    outer: { r: 0.88, g: 0.84, b: 0.97 },
    claw: { r: 0.96, g: 0.95, b: 0.98 },
    rim: { r: 0.9, g: 0.86, b: 0.98 },
  },
];

interface SampledNovalisPalette {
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

const _paletteScratch: SampledNovalisPalette = {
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

function sampleNovalisPalette(
  bloom: number,
  out: SampledNovalisPalette
): SampledNovalisPalette {
  const b = clamp01(bloom);
  let k0 = NOVALIS_COLOR_KEYFRAMES[0];
  let k1 = NOVALIS_COLOR_KEYFRAMES[NOVALIS_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < NOVALIS_COLOR_KEYFRAMES.length - 1; i++) {
    const a = NOVALIS_COLOR_KEYFRAMES[i];
    const c = NOVALIS_COLOR_KEYFRAMES[i + 1];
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

/**
 * Signature Kordes 'Novalis' 宝珠弁〜多弁ロゼット width profile:
 * - Plush, gracefully cupped obovate petals tapering softly into a dainty, refined teardrop point
 *   (soft rounded shoulders + delicate gentle apex — never spiky or needle-sharp!)
 * - Layers 68 overlapping lavender petals into a sumptuous romantic cupped-rosette silhouette!
 */
function novalisJewelRosetteWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  const jewelFactor = smoothstep(0.2, 0.88, t);
  const peakV = lerp(0.58, 0.54, jewelFactor);
  const claw = lerp(0.17, 0.22, jewelFactor) * Math.pow(1 - vv, 2.2);

  if (vv <= peakV) {
    const f = vv / peakV;
    const roundSwell = Math.pow(Math.sin(f * Math.PI * 0.5), 0.5);
    return Math.max(0, claw + roundSwell * lerp(0.95, 1.05, jewelFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  // Soft rounded obovate crown meeting a gentle, dainty 宝珠弁 point (not a sharp needle!)
  const roundShoulder = Math.pow(Math.cos(f * Math.PI * 0.5), lerp(0.68, 0.86, jewelFactor));
  const softPoint = lerp(
    1.0,
    Math.pow(1 - f, 0.24),
    smoothstep(0.45, 0.95, f) * lerp(0.24, 0.52, jewelFactor)
  );
  return Math.max(0, roundShoulder * softPoint * lerp(0.95, 1.05, jewelFactor));
}

function createNovalisPetalGeometry(segsU: number, segsV: number): THREE.BufferGeometry {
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
      // Winding order: +Z faces outward (abaxial/silvery-lilac reverse = gl_FrontFacing),
      // -Z faces inward (adaxial/luminous cool blue-lavender face = !gl_FrontFacing).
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
 * Updates BOTH the 3D densely-packed 宝珠弁カップ〜反り返りロゼット geometry AND the dynamic
 * cool lavender-lilac vertex colors of W. Kordes' Söhne 'Novalis' (ノヴァーリス):
 *
 * - bloom = 0.00 (つぼみ): Plump rounded-pointed dusty-lavender ovoid bud.
 * - bloom = 0.38 (咲き始め・宝珠カップ): Deeply cupped, tightly packed cool blue-lavender chalice.
 * - bloom = 0.66 (満開・多弁ロゼット): Iconic ~9.5 cm Novalis rosette — 68 crisp, slender-to-medium
 *   pointed 宝珠弁 petals nested in sumptuous concentric tiers with a deeply full amethyst-lilac heart!
 * - bloom = 1.00 (開き切り・反り返りロゼット): Outer & upper-mid pointed petals reflex gracefully
 *   backward like a starry pale-lavender chrysanthemum-rosette while the dense core stays full!
 */
function updateNovalisPetalGeometryAndColor(
  petal: NovalisPetalData,
  bloom: number,
  pal: SampledNovalisPalette
): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    tipSharpness,
    cupDepthScale,
    twistOffset,
    rufflePhase,
    ruffleAmp,
    reflexBoost,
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

  // Dense multi-layered Novalis structure across 68 petals:
  // tightly packed inner heart (0..0.38) -> upright cupped mid-rings (0.30..0.75) -> reflexing outer star skirt (0.72..1.0)
  const heartFactor = 1 - smoothstep(0.14, 0.48, t);
  const jewelFactor = smoothstep(0.22, 0.86, t);
  const outerFactor = Math.pow(t, 1.0);

  // Outer tiers unfurl steadily into a deep rosette, then reflex gracefully backward at bloom > 0.72!
  const outerOpen = Math.pow(bloom, 0.84);
  const heartOpen = smoothstep(0.76, 1.0, bloom) * 0.58;
  const lateReflex = smoothstep(0.66, 1.0, bloom);
  const openBlend = lerp(heartOpen, outerOpen, smoothstep(0.12, 0.58, t));

  // Generous ~9.5 cm medium-large Floribunda rosette with plush, densely overlapping petals
  const height =
    lerp(0.74, 1.12, Math.pow(t, 0.8)) * heightScale * lerp(0.88, 1.06, bloom);
  const maxHalfWidth =
    lerp(0.3, 0.67, Math.pow(t, 0.62)) * widthScale * lerp(0.9, 1.05, bloom);

  const budRBase = lerp(0.026, 0.258, Math.pow(t, 1.16));
  const openRBase = lerp(0.085, 0.318, Math.pow(t, 1.02));
  const rBase =
    lerp(budRBase, openRBase, lerp(heartOpen, bloom, smoothstep(0.0, 0.52, t))) + radialJitter;

  // Plump rounded-cup profile -> full pillowy rosette dome (compact nestled center, never a tall HT cone)
  const yBase =
    lerp(0.095, -0.055, Math.pow(t, 0.86)) -
    heartOpen * heartFactor * 0.042 -
    lateReflex * outerFactor * 0.038;

  // Spine inclination: rounded cup bud -> cupped multi-ringed rosette -> reflexed full rosette
  const budTilt = lerp(0.06, 0.32, Math.pow(t, 1.24));
  const cupRosetteTilt =
    lerp(0.09, 0.54, smoothstep(0.0, 0.52, t)) +
    smoothstep(0.4, 1.0, t) * lerp(0.2, 0.78, smoothstep(0.4, 1.0, t));
  const reflexedFullTilt =
    lerp(0.22, 0.76, smoothstep(0.0, 0.45, t)) +
    smoothstep(0.38, 1.0, t) * lerp(0.24, 0.86, smoothstep(0.38, 1.0, t)) +
    outerFactor * 0.14 * reflexBoost;

  const tiltStage1 = lerp(budTilt, cupRosetteTilt, smoothstep(0.0, 0.64, bloom));
  const tilt =
    lerp(tiltStage1, reflexedFullTilt, smoothstep(0.6, 1.0, bloom)) +
    tiltJitter * (0.28 + 0.72 * bloom);

  // Cupped belly that transitions into Novalis's signature graceful outward reflex on mid & outer petals!
  const bellyBulgeAngle = lerp(0.34, 0.22, outerFactor) * lerp(1.04, 0.62, openBlend);
  const upperCupAngle =
    lerp(0.68, 0.32, outerFactor) * lerp(1.12, 0.48, openBlend) * cupDepthScale;
  const tipFlare =
    (lerp(0.1, 0.58, Math.pow(t, 1.04)) * lerp(0.1, 0.94, openBlend) +
      lateReflex * outerFactor * 0.3) *
    reflexBoost;

  const baseCupRadius =
    lerp(0.16, 0.76, Math.pow(t, 0.92)) * lerp(0.84, 1.32, openBlend);

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.08, 0.66, vv);
    const tipPhase = Math.pow(smoothstep(0.58, 1.0, vv), 1.5);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.86) +
      tipFlare * tipPhase
    );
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

  // Per-tier color interpolation: deeper cool amethyst-lilac heart -> clear blue-lavender mid -> luminous silver-lavender outer
  let tierR: number;
  let tierG: number;
  let tierB: number;
  if (t < 0.48) {
    const f = smoothstep(0.0, 0.48, t);
    tierR = lerp(pal.innerR, pal.midR, f);
    tierG = lerp(pal.innerG, pal.midG, f);
    tierB = lerp(pal.innerB, pal.midB, f);
  } else {
    const f = smoothstep(0.48, 1.0, t);
    tierR = lerp(pal.midR, pal.outerR, f);
    tierG = lerp(pal.midG, pal.outerG, f);
    tierB = lerp(pal.midB, pal.outerB, f);
  }

  // Subtle organic blue-lavender petal-to-petal hue nuance
  tierR = clamp01(tierR + toneJitter * 0.45);
  tierG = clamp01(tierG + toneJitter * 0.42);
  tierB = clamp01(tierB + toneJitter * 0.35);

  // Cool violet-tinted ambient occlusion inside the dense 68-petal rosette (keeps heart luminous blue-violet, never muddy!)
  const innerAO = lerp(0.82, 0.98, Math.pow(t, 0.72));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const widthNorm = novalisJewelRosetteWidthProfile(v, t);
    const halfW = maxHalfWidth * widthNorm;

    const fIdx = clamp01(v) * SPINE_SAMPLES;
    const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
    const frac = fIdx - k0;
    const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
    const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
    const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    const cupRadius = baseCupRadius + v * lerp(0.05, 0.24, t) * lerp(0.54, 1.28, openBlend);
    const maxWrapAngle = lerp(1.52, 0.76, outerFactor) * lerp(1.06, 0.7, openBlend);

    // Soft, romantic shoulder roll sculpting Novalis's dainty 宝珠弁 tips (never spiky!)
    const shoulderCurlV = Math.pow(smoothstep(0.5, 0.98, v), 1.54);
    const shoulderCurlStrength =
      lerp(0.022, 0.125, Math.pow(t, 0.9)) * lerp(0.18, 0.92, openBlend) * height;
    const apexMask = Math.pow(smoothstep(0.62, 1.0, v), 1.44);

    const vShade = lerp(innerAO, 1.03, smoothstep(0.06, 0.62, v));
    const rimZone = smoothstep(0.72, 1.0, v);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;
      const smoothAbsS = Math.sqrt(s2 + 0.12) - Math.sqrt(0.12);

      // Gentle dainty jewel tip ("やわらかく整った宝珠弁先")
      const tipSpire = Math.max(0, 1 - smoothAbsS * 1.12);
      const tipLift = apexMask * tipSpire * tipSharpness * lerp(0.007, 0.018, jewelFactor) * height;

      const arc = s * halfW;
      const wrapScale = 0.8 + 0.2 * Math.sin(v * Math.PI * 0.88);
      const rawTheta = (arc / Math.max(0.095, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, jewelFactor * 0.3 * lerp(0.28, 1.0, openBlend));

      const cupDepth = -(1 - Math.cos(thetaWrap)) * cupRadius * lerp(0.96, 0.52, outerFactor);

      // Tightly cupped inner heart pinch
      const heartPinch = smoothstep(0.36, 1.0, v) * heartFactor * lerp(0.28, 0.03, heartOpen);
      px *= 1 - heartPinch;
      px += asymBias * v * maxHalfWidth * 0.055;

      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.52), jewelFactor * 0.62);
      const curlAngle =
        marginRollBlend * shoulderCurlV * lerp(0.24, 0.94, t) * lerp(0.2, 1.04, openBlend);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.6;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.68;

      const tipPointPoise =
        Math.pow(smoothstep(0.74, 1.0, v), 1.6) *
        tipSpire *
        lerp(0.004, 0.014, jewelFactor) *
        openBlend *
        height;

      // Crisp refined contour with very gentle botanical wave
      const edgeMask = Math.pow(v, 1.6) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 2.8 + rufflePhase + v * 1.7) *
        ruffleAmp *
        edgeMask *
        (0.35 + 0.65 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipPointPoise + ripple;
      const tangentOffset = tipLift - flankBack * 0.32;

      let finalX = px * (1 - curlAngle * 0.065 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Delicate spiral nesting in the densely packed lilac heart
      const spiralTwist =
        twistOffset * v * lerp(0.92, 0.36, heartOpen) * (0.64 + 0.36 * heartFactor);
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

      // === Dynamic Cool Blue-Lavender / Pure Lilac Vertex Color ===
      // Keep blue channel slightly lifted in shadowed recesses so inner rosette folds glow pure cool lilac!
      let r = tierR * lerp(vShade, 1.0, 0.16);
      let g = tierG * lerp(vShade, 1.0, 0.12);
      let b = tierB * lerp(vShade, 1.0, 0.42);

      // Luminous cool silver-lavender lift along pointed 宝珠弁 tips & rims
      const rimMask = rimZone * (0.62 + 0.38 * absS) * lerp(0.36, 0.8, outerFactor);
      r = lerp(r, pal.rimR, rimMask * 0.52);
      g = lerp(g, pal.rimG, rimMask * 0.52);
      b = lerp(b, pal.rimB, rimMask * 0.58);

      // Subtle cool celadon-sage guard whisper on outermost bud petals (when bloom < 0.35)
      const budGreen = (1 - smoothstep(0.0, 0.38, bloom)) * smoothstep(0.84, 1.0, t) * (1 - smoothstep(0.25, 0.78, v));
      r = lerp(r, 0.62, budGreen * 0.36);
      g = lerp(g, 0.7, budGreen * 0.38);
      b = lerp(b, 0.64, budGreen * 0.3);

      // Soft pale pearl claw highlight at petal base
      const clawLight = (1 - smoothstep(0.0, 0.14, v)) * (1 - smoothstep(0.18, 0.48, absS));
      r = lerp(r, pal.clawR, clawLight * 0.38);
      g = lerp(g, pal.clawG, clawLight * 0.38);
      b = lerp(b, pal.clawB, clawLight * 0.34);

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[idx] = _tmpColor.r;
      colArr[idx + 1] = _tmpColor.g;
      colArr[idx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

function getNovalisReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.76),
    new THREE.Vector2(0.088, -0.58),
    new THREE.Vector2(0.142, -0.44),
    new THREE.Vector2(0.252, -0.28),
    new THREE.Vector2(0.318, -0.15),
    new THREE.Vector2(0.298, -0.054),
    new THREE.Vector2(0.222, -0.005),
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

  const length = 1.32 * lengthScale;
  const maxHalfW = 0.142 * widthScale;

  const baseTilt = lerp(0.22, 2.06, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.22, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.068, 2)) * 0.21;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.046 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.316, 0.324, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.22, bloom);
    const spineY =
      lerp(-0.158, -0.134, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.3, bloom) +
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
 * Clean, healthy semi-glossy Kordes ADR serrated leaflet geometry for Novalis.
 */
function createNovalisLeafletGeometry(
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
  const asym = (rng() - 0.5) * 0.025;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.82) * Math.PI), 0.74);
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

  const rachisLen = (leafletCount === 5 ? 1.52 : 1.04) * scale;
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
    const stipGeo = createNovalisLeafletGeometry(0.27 * scale, 0.08 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.024 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createNovalisLeafletGeometry(0.95 * scale, 0.6 * scale, seed + 1);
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
      const lGeo = createNovalisLeafletGeometry(
        0.72 * scale * latScale,
        0.47 * scale * latScale,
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
 * Clean, sturdy curved green-tan Floribunda prickle geometry for Novalis.
 */
function createNovalisThornGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 11;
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
    const cx = v * 0.13;
    const cy = -Math.pow(v, 2.0) * 0.082;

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

interface NovalisMaterials {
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

function createNovalisMaterials(maxAnisotropy: number): NovalisMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createNovalisPetalTextures(maxAnisotropy);
  const sepalTextures = createNovalisSepalTextures(maxAnisotropy);
  const leafTextures = createNovalisLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // === Signature Two-Sided Cool Blue-Lavender Porcelain-Silk Material (Novalis) ===
  // Inner face (!gl_FrontFacing): luminous, clear cool blue-lavender / wisteria-lilac
  // Outer reverse face (gl_FrontFacing): delicate pearlescent silver-lavender mist
  // Paired with cool lilac sheen so the 68 crisp pointed layers shimmer cleanly!
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.014,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    sheen: 0.72,
    sheenColor: new THREE.Color('#d2c2f8'),
    sheenRoughness: 0.48,
    clearcoat: 0.06,
    clearcoatRoughness: 0.56,
    side: THREE.DoubleSide,
  });
  petalMaterial.customProgramCacheKey = () => 'novalis-two-sided-cool-lavender-v1';
  petalMaterial.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `#include <color_fragment>
      if ( gl_FrontFacing ) {
        // Outer/reverse petal surface: delicate cool silvery-lilac pearl tint
        diffuseColor.rgb *= vec3( 0.94, 0.96, 1.04 );
      } else {
        // Inner/face petal surface: pure, luminous cool blue-lavender
        diffuseColor.rgb *= vec3( 1.01, 0.97, 1.07 );
      }`
    );
  };
  materials.push(petalMaterial);

  // Clean, vigorous Kordes ADR semi-glossy emerald-green foliage
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2eedc'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.42,
    clearcoatRoughness: 0.28,
    specularIntensity: 0.48,
    specularColor: new THREE.Color('#dcece0'),
    reflectivity: 0.38,
    sheen: 0.1,
    sheenColor: new THREE.Color('#4c8044'),
    sheenRoughness: 0.7,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e0ecd6'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.011,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.1,
    clearcoatRoughness: 0.54,
    reflectivity: 0.25,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2ecd8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.05,
    clearcoatRoughness: 0.65,
    reflectivity: 0.18,
    sheen: 0.26,
    sheenColor: new THREE.Color('#ccd8cc'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  // Subtle green-brown woody prickles
  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6f5848'),
    roughness: 0.46,
    metalness: 0.02,
    clearcoat: 0.16,
    clearcoatRoughness: 0.44,
  });
  materials.push(thornMaterial);

  // Soft champagne-gold stamens hidden deep inside the 80+ petal rosette (peeking faintly only at bloom > 0.84)
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8ca68'),
    emissive: new THREE.Color('#3c2e08'),
    emissiveIntensity: 0.24,
    roughness: 0.54,
    metalness: 0.04,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#4a380c'),
    emissiveIntensity: 0.34,
    roughness: 0.78,
    metalness: 0.0,
    sheen: 0.68,
    sheenColor: new THREE.Color('#ffe89a'),
    sheenRoughness: 0.54,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d8ddb2'),
    emissive: new THREE.Color('#22240c'),
    emissiveIntensity: 0.14,
    roughness: 0.54,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eed476'),
    emissive: new THREE.Color('#3a2e08'),
    emissiveIntensity: 0.26,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#5a4b72'),
    roughness: 0.9,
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

interface NovalisHeadLod {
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

function buildNovalisFlowerHead(mats: NovalisMaterials, lod: NovalisHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'NovalisFlowerHead';

  const rng = mulberry32(2010 + (lod.seedOffset ?? 0)); // Kordes Märchenrosen 2010
  const petals: NovalisPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < petalCount; i++) {
    const t = i / (petalCount - 1);
    const angle = i * GOLDEN_ANGLE + (rng() - 0.5) * 0.034;

    const geo = createNovalisPetalGeometry(segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `NovalisPetal_${i}`;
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
      heightScale: 0.94 + rng() * 0.12,
      tipSharpness: 0.88 + rng() * 0.34,
      cupDepthScale: 0.92 + rng() * 0.16,
      twistOffset: 0.19 * (1 - t) + 0.02 + (rng() - 0.5) * 0.044,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: lerp(0.008, 0.022, t) * (0.8 + rng() * 0.4),
      reflexBoost: 0.88 + rng() * 0.26,
      tiltJitter: (rng() - 0.5) * 0.042,
      radialJitter: (rng() - 0.5) * 0.006,
      asymBias: (rng() - 0.5) * 0.26,
      toneJitter: (((i * 43) % 13) / 12 - 0.5) * 0.042,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getNovalisReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.248, 0.184, 0.085, lod.lowPolyStamen ? 14 : 26);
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
      height: lerp(0.16, 0.26, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.07,
      antherScale: 0.85 + rng() * 0.28,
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
    : new THREE.CapsuleGeometry(0.0124, 0.014, 5, 8);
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
      lerp(0.82, 0.92, s),
      lerp(0.38, 0.54, s),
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
      radius: Math.sqrt(f) * 0.044,
      height: lerp(0.14, 0.2, rng()),
      lean: Math.sqrt(f) * 0.12 + (rng() - 0.5) * 0.04,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0036,
    0.0056,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.009, 0)
    : new THREE.SphereGeometry(0.009, 8, 6);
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
    const angle = (i / 5) * Math.PI * 2 + 0.36;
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
    // Ultra-dense 80+ petal rosette: stamens stay tucked deep inside until bloom > 0.84
    const stamenSpread = smoothstep(0.82, 1.0, bloom);
    const heightScale = lerp(0.52, 0.88, smoothstep(0.78, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.82;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.018, lerp(0.036, 0.074, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.052;

      const lean =
        lerp(0.04, lerp(0.1, 0.3, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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

      dummyScale.setScalar(sp.antherScale * lerp(0.5, 0.9, smoothstep(0.82, 1.0, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.52, 0.86, smoothstep(0.78, 1.0, bloom));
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
      dummyScale.setScalar(lerp(0.54, 0.9, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    const pal = sampleNovalisPalette(b, _paletteScratch);

    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateNovalisPetalGeometryAndColor(p, b, pal);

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
          0.0064,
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

export function createNovalisPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createNovalisMaterials(maxAnisotropy);
  let stageCounter = 0;
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const idx = stageCounter++;
      const built = buildNovalisFlowerHead(mats, {
        petalCount: 48,
        segsU: 12,
        segsV: 10,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 16,
        pistilCount: 6,
        shellCols: 88,
        shellRows: 68,
        lowPolyStamen: true,
        seedOffset: idx * 103,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.7,
        true // syncDynamicColors = true so potted blooms shift smoothly from cool lavender bud -> blue-lilac cup -> pale moonlit reflexed rosette!
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural W. Kordes' Söhne Märchenrosen 'Novalis' (ノヴァーリス)
 * cut-flower spray:
 * - Primary hero ~9.5 cm cool blue-lavender 宝珠弁カップ〜多弁ロゼット bloom with 68 crisp pointed
 *   petals that gracefully nod with their lush weight and reflex outward at full maturity
 * - Accompanied by a cupped blue-lilac companion bloom and a plump pointed dusty-lavender bud
 *   forming an authentic 3-bloom Kordes Floribunda cluster spray!
 * - Clean, vigorous semi-glossy Kordes ADR emerald-green foliage and firm upright stem
 */
export function buildNovalisRose(maxAnisotropy = 8, initialBloom = 0.66): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'NovalisRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createNovalisMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  // === Primary Hero Bloom (subtle graceful nod authentic to Novalis's heavy 80+ petal clusters!) ===
  const heroHead = buildNovalisFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 24,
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
  heroHead.flowerHead.position.set(0.0, 0.56, 0.1);
  heroHead.flowerHead.rotation.set(0.19, 0.06, -0.045);
  heroHead.flowerHead.updateMatrix();
  group.add(heroHead.flowerHead);

  const receptacleJoin = new THREE.Vector3(0, -0.7, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Straight, Firm Upright Kordes Floribunda Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.02, -0.96, receptacleJoin.z - 0.03),
    new THREE.Vector3(-0.045, -2.2, 0.035),
    new THREE.Vector3(-0.12, -3.45, 0.08),
    new THREE.Vector3(-0.16, -4.45, 0.095),
  ]);
  const stemRadius = 0.072;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#94a87a', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Companion Spray Bloom & Plump Cool-Lavender Bud (Abundant Floribunda Cluster!) ===
  interface CompanionSpec {
    attachT: number;
    offset: THREE.Vector3;
    rot: THREE.Euler;
    scale: number;
    bloomMul: number;
    seedOffset: number;
  }

  const companionSpecs: CompanionSpec[] = [
    // Deeply cupped blue-lavender companion bloom tucked behind-left
    {
      attachT: 0.16,
      offset: new THREE.Vector3(-1.62, 0.96, -0.92),
      rot: new THREE.Euler(0.24, -0.42, 0.3),
      scale: 0.86,
      bloomMul: 0.64,
      seedOffset: 311,
    },
    // Plump pointed dusty-lavender bud rising cleanly on the right
    {
      attachT: 0.21,
      offset: new THREE.Vector3(1.56, 0.82, -0.62),
      rot: new THREE.Euler(0.18, 0.34, -0.28),
      scale: 0.74,
      bloomMul: 0.16,
      seedOffset: 619,
    },
  ];

  const companions: {
    head: ReturnType<typeof buildNovalisFlowerHead>;
    bloomMul: number;
  }[] = [];
  const allFlowerCollisionMeshes: THREE.Mesh[] = [...heroHead.flowerCollisionMeshes];

  companionSpecs.forEach((spec, idx) => {
    const subHead = buildNovalisFlowerHead(mats, {
      petalCount: 44,
      segsU: 16,
      segsV: 13,
      sepalSegsU: 5,
      sepalSegsV: 10,
      stamenCount: 20,
      pistilCount: 7,
      shellCols: 98,
      shellRows: 78,
      lowPolyStamen: false,
      seedOffset: spec.seedOffset,
    });
    subHead.flowerHead.name = `NovalisCompanion_${idx}`;
    subHead.flowerHead.position.copy(spec.offset);
    subHead.flowerHead.rotation.copy(spec.rot);
    subHead.flowerHead.scale.setScalar(spec.scale);
    subHead.flowerHead.updateMatrix();
    group.add(subHead.flowerHead);

    const joinPt = new THREE.Vector3(0, -0.66, 0).applyMatrix4(subHead.flowerHead.matrix);
    const stemAttach = stemCurve.getPoint(spec.attachT);
    const midPt = stemAttach
      .clone()
      .lerp(joinPt, 0.5)
      .add(new THREE.Vector3(spec.offset.x * 0.18, -0.1, spec.offset.z * 0.18));
    const pedCurve = new THREE.CatmullRomCurve3([stemAttach, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 18, 0.032 * spec.scale + 0.01, 10, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `Pedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);

    companions.push({ head: subHead, bloomMul: spec.bloomMul });
    allFlowerCollisionMeshes.push(...subHead.flowerCollisionMeshes);
  });

  // === Moderate Upright-Bush Thorns ===
  const thornGeo = createNovalisThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.21, angle: 0.48, scale: 0.84 },
    { t: 0.33, angle: -1.42, scale: 0.9 },
    { t: 0.46, angle: 2.28, scale: 0.94 },
    { t: 0.59, angle: -0.56, scale: 0.92 },
    { t: 0.72, angle: 1.82, scale: 0.96 },
    { t: 0.84, angle: -2.14, scale: 0.88 },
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

  // === Vigorous Clean Semi-Glossy Kordes ADR Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.28, azimuth: 0.94, pitch: -0.26, scale: 0.9, leaflets: 3, seed: 20101 },
    { t: 0.5, azimuth: 3.06, pitch: -0.22, scale: 1.04, leaflets: 5, seed: 20102 },
    { t: 0.74, azimuth: -1.14, pitch: -0.2, scale: 0.98, leaflets: 5, seed: 20103 },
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
