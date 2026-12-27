import * as THREE from 'three';
import {
  createSakuyaLeafTextures,
  createSakuyaPetalTextures,
  createSakuyaSepalTextures,
} from './sakuyaTextures';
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
  barbStrength: number;
  tipSway: number;
  curlJitter: number;
  segsU: number;
  segsV: number;
}

interface SakuyaColorKeyframe {
  bloom: number;
  heart: { r: number; g: number; b: number };
  mid: { r: number; g: number; b: number };
  outerUpper: { r: number; g: number; b: number };
  outerBelly: { r: number; g: number; b: number };
  rim: { r: number; g: number; b: number };
}

interface SampledSakuyaPalette {
  heartR: number;
  heartG: number;
  heartB: number;
  midR: number;
  midG: number;
  midB: number;
  outerUpperR: number;
  outerUpperG: number;
  outerUpperB: number;
  outerBellyR: number;
  outerBellyG: number;
  outerBellyB: number;
  rimR: number;
  rimG: number;
  rimB: number;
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
const PETAL_COUNT = 30;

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
 * Botanical color progression for 'Konohanahime Sakuya' (木花姫 さくや), calibrated directly
 * to the October bloom photographs (clear sakura-pink heart fading to frosty blush-white
 * star-pointed outer petals with luminous pale rolled 剣弁 margins):
 * - 0.00..0.25 (つぼみ〜ほころび始め): Clear sakura rose-pink spiral core wrapped by soft
 *     pastel sakura-pink bud petals with crisp snow-blush edges.
 * - 0.58 (五〜七分咲き): Luminous sakura rose-pink high center radiating into clear baby-sakura
 *     mid star crown and pale frosty blush sakura-white outer pointed star petals, with snowy
 *     blush-white light catching every tightly rolled sword-petal margin.
 * - 1.00 (満開): Airy pastel sakura-white star opening gently to reveal pale-gold stamens
 *     while keeping a soft sakura-pink heart.
 */
const SAKUYA_COLOR_KEYFRAMES: SakuyaColorKeyframe[] = [
  {
    bloom: 0.0,
    heart: { r: 0.87, g: 0.3, b: 0.47 },
    mid: { r: 0.94, g: 0.49, b: 0.63 },
    outerUpper: { r: 0.96, g: 0.63, b: 0.74 },
    outerBelly: { r: 0.92, g: 0.56, b: 0.68 },
    rim: { r: 0.99, g: 0.89, b: 0.93 },
  },
  {
    bloom: 0.25,
    heart: { r: 0.89, g: 0.33, b: 0.5 },
    mid: { r: 0.95, g: 0.53, b: 0.67 },
    outerUpper: { r: 0.96, g: 0.68, b: 0.78 },
    outerBelly: { r: 0.94, g: 0.63, b: 0.74 },
    rim: { r: 1.0, g: 0.91, b: 0.95 },
  },
  {
    bloom: 0.58,
    heart: { r: 0.9, g: 0.31, b: 0.49 },
    mid: { r: 0.96, g: 0.55, b: 0.69 },
    outerUpper: { r: 0.97, g: 0.74, b: 0.83 },
    outerBelly: { r: 0.95, g: 0.69, b: 0.79 },
    rim: { r: 1.0, g: 0.94, b: 0.97 },
  },
  {
    bloom: 1.0,
    heart: { r: 0.93, g: 0.46, b: 0.62 },
    mid: { r: 0.97, g: 0.67, b: 0.78 },
    outerUpper: { r: 0.98, g: 0.82, b: 0.88 },
    outerBelly: { r: 0.96, g: 0.78, b: 0.85 },
    rim: { r: 1.0, g: 0.95, b: 0.97 },
  },
];

const _sakuyaPaletteScratch: SampledSakuyaPalette = {
  heartR: 1,
  heartG: 1,
  heartB: 1,
  midR: 1,
  midG: 1,
  midB: 1,
  outerUpperR: 1,
  outerUpperG: 1,
  outerUpperB: 1,
  outerBellyR: 1,
  outerBellyG: 1,
  outerBellyB: 1,
  rimR: 1,
  rimG: 1,
  rimB: 1,
};

function sampleSakuyaPalette(bloom: number, out: SampledSakuyaPalette): SampledSakuyaPalette {
  const b = clamp01(bloom);
  let k0 = SAKUYA_COLOR_KEYFRAMES[0];
  let k1 = SAKUYA_COLOR_KEYFRAMES[SAKUYA_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < SAKUYA_COLOR_KEYFRAMES.length - 1; i++) {
    const a = SAKUYA_COLOR_KEYFRAMES[i];
    const c = SAKUYA_COLOR_KEYFRAMES[i + 1];
    if (b >= a.bloom && b <= c.bloom) {
      k0 = a;
      k1 = c;
      break;
    }
  }
  const span = Math.max(1e-5, k1.bloom - k0.bloom);
  const rawT = clamp01((b - k0.bloom) / span);
  const f = rawT * rawT * (3 - 2 * rawT);

  out.heartR = lerp(k0.heart.r, k1.heart.r, f);
  out.heartG = lerp(k0.heart.g, k1.heart.g, f);
  out.heartB = lerp(k0.heart.b, k1.heart.b, f);

  out.midR = lerp(k0.mid.r, k1.mid.r, f);
  out.midG = lerp(k0.mid.g, k1.mid.g, f);
  out.midB = lerp(k0.mid.b, k1.mid.b, f);

  out.outerUpperR = lerp(k0.outerUpper.r, k1.outerUpper.r, f);
  out.outerUpperG = lerp(k0.outerUpper.g, k1.outerUpper.g, f);
  out.outerUpperB = lerp(k0.outerUpper.b, k1.outerUpper.b, f);

  out.outerBellyR = lerp(k0.outerBelly.r, k1.outerBelly.r, f);
  out.outerBellyG = lerp(k0.outerBelly.g, k1.outerBelly.g, f);
  out.outerBellyB = lerp(k0.outerBelly.b, k1.outerBelly.b, f);

  out.rimR = lerp(k0.rim.r, k1.rim.r, f);
  out.rimG = lerp(k0.rim.g, k1.rim.g, f);
  out.rimB = lerp(k0.rim.b, k1.rim.b, f);
  return out;
}

const _tmpSakuyaColor = new THREE.Color();

/**
 * Evaluates the FLAT (unfolded) botanical half-width profile of a Konohanahime Sakuya petal.
 * Real rose 剣弁 petals are NOT cut into skinny concave needles — they are broad, lush obovate
 * petals whose upper-left and upper-right rounded corners fold/roll smoothly backward along two
 * straight diagonal fold lines meeting at v = 1.0! Keeping the flat profile broad provides real
 * geometric petal area to form the crisp, thick rolled bevels seen in Photos 3, 4, and 5.
 */
function sakuyaPetalWidthProfile(v: number, t: number, bloom: number): number {
  const vv = clamp01(v);
  const openPoint = smoothstep(0.14, 0.58, bloom);
  const starFactor = smoothstep(0.16, 0.82, t) * lerp(0.32, 1.0, openPoint);
  const peakV = lerp(0.62, 0.54, starFactor);
  const claw = lerp(0.24, 0.3, starFactor) * Math.pow(1 - vv, 2.0);

  if (vv <= peakV) {
    const f = vv / peakV;
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), lerp(0.46, 0.54, starFactor));
    return Math.max(0, claw + roundedRise * lerp(0.98, 1.06, starFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  // Broad rounded-to-straight shoulders (power < 1) so the upper ears have generous material
  // to roll cleanly backward behind the straight origami triangle crease!
  const power = lerp(0.52, 0.78, starFactor);
  const flank = Math.pow(Math.max(0, 1 - f), power);
  return Math.max(0, flank * lerp(0.98, 1.06, starFactor));
}

/**
 * Allocates a Sakuya petal BufferGeometry with UVs and dynamic vertex color buffer
 * updated per bloom stage for true raspberry-heart -> warm coral-rose -> shell-pink rim shading.
 */
function createSakuyaPetalGeometry(segsU: number, segsV: number): THREE.BufferGeometry {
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
 * Updates BOTH the parametric geometry AND dynamic warm coral-rose vertex coloration
 * of a 'Konohanahime Sakuya' petal:
 *
 * - bloom = 0.0..0.26 (つぼみ〜ほころび始め): Slender plump-ovoid bud clasped by olive-moss
 *     red-tipped sepals; outermost 4-5 petals gently peel outward in soft coral-salmon cups
 *     while the inner spire coils tightly with a deep raspberry-rose vortex and crisp pale rims.
 * - bloom = 0.58 (五〜七分咲き): Classic '木花姫 さくや' exhibition silhouette —
 *     neat elevated high-centered spiral + airy coral-rose pointed petals with delicate inward flick.
 * - bloom = 1.0 (満開): High center gracefully opens to reveal pale-gold stamens.
 */
function updateSakuyaPetalGeometryAndColor(
  petal: SakuyaPetalData,
  bloom: number,
  pal: SampledSakuyaPalette
): void {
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
  const colAttr = mesh.geometry.getAttribute('color') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const colArr = colAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  // Inner high-center spiral core (t = 0..0.28) vs mid origami crown (0.28..0.78) vs outer star guard (0.78..1.0)
  const coneFactor = 1 - smoothstep(0.18, 0.42, t);
  const skirtFactor = smoothstep(0.24, 0.72, t);
  const starFactor = smoothstep(0.18, 0.82, t);
  const outerFactor = Math.pow(t, 1.0);
  const outerStarGuard = smoothstep(0.74, 0.98, t);

  // Inner high-center stays neatly coiled through exhibition bloom (0.58..0.68), then opens gracefully
  const skirtOpen = Math.pow(bloom, 0.85);
  const coneOpen = smoothstep(0.72, 1.0, bloom);
  const openBlend = lerp(coneOpen, skirtOpen, smoothstep(0.14, 0.52, t));

  // Strong height progression toward outer guard ring creates the unmistakable 5–6 pointed star!
  const height =
    (lerp(0.86, 1.18, Math.pow(t, 0.9)) + outerStarGuard * 0.16 * smoothstep(0.24, 0.62, bloom)) *
    heightScale *
    lerp(0.94, 1.05, bloom);
  const maxHalfWidth =
    lerp(0.38, 0.84, Math.pow(t, 0.6)) * widthScale * lerp(0.88, 1.04, bloom);

  // Neat high-centered bud base -> snug overlapping base when open (zero receptacle gap!)
  const budRBase = lerp(0.018, 0.135, Math.pow(t, 1.2));
  const openRBase = lerp(0.11, 0.215, Math.pow(t, 1.02));
  const rBase =
    lerp(budRBase, openRBase, lerp(coneOpen, smoothstep(0.06, 0.92, bloom), smoothstep(0.0, 0.52, t))) +
    radialJitter;

  // Proud elevated high center (高芯) stepping cleanly down to the flat-spreading star guard petals
  const yBase =
    lerp(0.18, -0.025, Math.pow(t, 0.84)) -
    coneOpen * coneFactor * 0.08 -
    smoothstep(0.68, 1.0, bloom) * outerFactor * 0.025;

  // Spine tilt: crisp 4-tier architectural silhouette matching October photos:
  // 1) Inner core stands upright (high center), 2) Inner-mid rises 35..58 deg,
  // 3) Outer-mid flares 62..88 deg, 4) Outermost star guard petals spread 92..120 deg!
  const budTilt =
    lerp(0.01, 0.14, Math.pow(t, 1.35)) +
    outerStarGuard * smoothstep(0.12, 0.3, bloom) * 0.24;
  const exhibitionTilt =
    lerp(0.06, 0.52, smoothstep(0.0, 0.42, t)) +
    skirtFactor * lerp(0.34, 0.96, smoothstep(0.32, 0.96, t)) +
    outerStarGuard * 0.26;
  const fullOpenTilt = lerp(0.72, 1.85, Math.pow(t, 0.78));

  const tiltStage1 = lerp(budTilt, exhibitionTilt, smoothstep(0.06, 0.58, bloom));
  const tilt =
    lerp(tiltStage1, fullOpenTilt, smoothstep(0.58, 1.0, bloom)) +
    tiltJitter * (0.25 + 0.75 * bloom);

  // Lower-half cupped belly + crisp straightened upper sword-blade (tips project cleanly outward,
  // NOT flopping into a round U-curl!) with outer guard petals gently arching downward.
  const bellyBulgeAngle =
    lerp(0.22, 0.16, skirtFactor) * lerp(1.0, 0.48, openBlend);
  const upperCupAngle =
    lerp(0.42, 0.22, skirtFactor) * lerp(1.05, 0.36, openBlend);
  const baseLipCurl =
    lerp(0.08, 0.3, Math.pow(t, 1.05)) * lerp(0.16, 0.85, openBlend) +
    outerStarGuard * smoothstep(0.2, 0.65, bloom) * 0.14;

  // Crisp subtle prow poise right at the sword-point on mid crown petals
  const tipProwAngle =
    lerp(0.08, 0.2, starFactor) *
    (1 - outerStarGuard * 0.75) *
    inwardFlickScale *
    smoothstep(0.26, 0.68, bloom) *
    (1 - smoothstep(0.88, 1.0, bloom) * 0.35);

  const baseCupRadius =
    lerp(0.16, 0.96, Math.pow(t, 0.95)) * lerp(0.74, 1.52, openBlend);

  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.08, 0.58, vv);
    const lipPhase = Math.pow(smoothstep(0.46, 0.96, vv), 1.4);
    const prowPhase = Math.pow(smoothstep(0.72, 1.0, vv), 1.5);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.4, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.88) +
      baseLipCurl * lipPhase -
      tipProwAngle * prowPhase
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

  // Precompute whorl blend factors for clear sakura-pink vertex coloring
  const innerZone = 1 - smoothstep(0.04, 0.46, t);
  const midToOuter = smoothstep(0.28, 0.94, t);
  const outerGuardFrost = smoothstep(0.72, 0.98, t);
  const outerBellyWhorl = smoothstep(0.5, 0.96, t);
  const budDeepness = 1 - smoothstep(0.18, 0.65, bloom);
  const openQuill = smoothstep(0.14, 0.56, bloom);

  // Straight-edge origami triangle reference at fold start (engages early on mid-rings too!)
  const vFoldStart = lerp(0.46, 0.34, starFactor);
  const foldStartHalfW = maxHalfWidth * sakuyaPetalWidthProfile(vFoldStart, t, bloom);
  const foldStrength = lerp(0.28, 1.0, smoothstep(0.08, 0.52, t)) * openQuill;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const widthNorm = sakuyaPetalWidthProfile(v, t, bloom);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    // Flatten the transverse cup smoothly in the upper sword-blade so mid & outer star layers
    // form nested rotated straight-edged origami triangles/stars (Photos 3, 4, 5)!
    const upperFlatten = smoothstep(0.34, 0.86, v) * lerp(0.3, 1.0, starFactor) * openQuill;
    const cupRadius =
      baseCupRadius + v * lerp(0.1, 0.52, t) * lerp(0.5, 1.52, openBlend);
    const maxWrapAngle = lerp(1.5, 0.56, outerFactor) * lerp(1.08, 0.52, openBlend);

    // === True Botanical Origami 剣弁 Fold (Straight-Edged Triangle + Rolled-Under Ears!) ===
    // Straight diagonal fold lines from (foldStartHalfW, vFoldStart) to (0, 1.0) give crisp
    // ~56..66 deg star points on both mid crown and outer guard whorls; gentle apex roll taper
    // right at v=0.92..1.0 ensures a razor-clean point with zero double-fold pinch!
    let rollHingeS = 1.0;
    let rollTotal = 0.0;
    if (v > vFoldStart && halfW > 1e-5 && foldStrength > 0.02) {
      const fTri = (v - vFoldStart) / (1 - vFoldStart);
      const triWidth = foldStartHalfW * Math.pow(Math.max(0, 1 - fTri), 0.96);
      const targetS = clamp01(triWidth / halfW);
      const creaseRamp = smoothstep(0.0, 0.2, fTri) * foldStrength;
      rollHingeS = lerp(1.0, Math.max(0.12, targetS * 0.92), creaseRamp);
      const tipCleanTaper = 1 - smoothstep(0.92, 1.0, v) * 0.65;
      rollTotal =
        smoothstep(0.0, 0.28, fTri) *
        tipCleanTaper *
        foldStrength *
        lerp(1.75, 2.58, smoothstep(0.14, 0.78, t)) *
        (0.92 + tipPointiness * 0.09);
    }

    const apexMask = Math.pow(smoothstep(0.62, 1.0, v), 1.45);

    // Vertical color envelopes
    const lowerBellyV = 1 - smoothstep(0.18, 0.72, v);
    const upperBladeV = smoothstep(0.22, 0.82, v);
    const tipRimV = smoothstep(0.88, 0.995, v);
    const clawCreamV = Math.pow(1 - smoothstep(0.0, 0.16, v), 1.6);
    const clawAO = lerp(0.84, 1.0, smoothstep(0.0, 0.28, v));

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const signS = s < 0 ? -1 : 1;
      const s2 = s * s;

      // Subtle firm central point projection (very gentle — NEVER pulls into a spike!)
      const tipDome = Math.max(0, 1 - absS * 1.15);
      const tipLift =
        apexMask * tipDome * tipPointiness * lerp(0.008, 0.028, starFactor * openQuill) * height;

      // Subtle crisp keel crest down the upper center
      const keelCrease =
        -Math.exp(-(s2) / 0.08) *
        smoothstep(0.42, 0.96, v) *
        starFactor *
        openQuill *
        0.018 *
        height;

      // 1) Base concave cup across the flat front triangle (up to the straight diagonal crease)
      const innerAbsS = Math.min(absS, rollHingeS);
      const arcInner = signS * innerAbsS * halfW;
      const wrapScale =
        (0.82 + 0.18 * Math.sin(v * Math.PI * 0.9)) *
        (0.95 + cupJitter * 0.12) *
        (1 - upperFlatten * 0.62);
      const rawTheta = (arcInner / Math.max(0.1, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arcInner, starFactor * 0.54 * openQuill);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.9, 0.36, outerFactor) *
        (1 - upperFlatten * 0.56);

      // 2) Origami C1 Cylindrical Backward Roll for the rounded outer ears (absS > rollHingeS)
      let scrollOut = 0;
      let scrollBackTan = 0;
      let scrollCrestMask = 0;
      if (absS > rollHingeS && halfW > 1e-5) {
        const wRoll = (absS - rollHingeS) / Math.max(1e-5, 1 - rollHingeS);
        const stripLen = (1 - rollHingeS) * halfW;
        if (rollTotal < 1e-4) {
          px += signS * wRoll * stripLen;
        } else {
          // Compact tight scroll radius so the rolled lip reads crisp and architectural (Photo 5!)
          const alpha = wRoll * rollTotal;
          const rRoll = (stripLen / rollTotal) * 0.88;
          // At alpha > pi/2, sin(alpha) turns back inward, cleanly tucking the ear behind the straight crease!
          const dx = rRoll * Math.sin(alpha);
          const dn = rRoll * (1 - Math.cos(alpha));
          px += signS * dx;
          scrollOut = dn * 1.05;
          scrollBackTan = -dn * 0.38;
          // Peaks right along the visible rolled bevel crest (alpha ≈ 35..105 deg)!
          scrollCrestMask =
            Math.sin(clamp01(wRoll * 1.15) * Math.PI * 0.85) * smoothstep(0.35, 1.5, rollTotal);
        }
      }

      // Tight plump spiral pinch on the innermost rosebud heart only
      const conePinch = smoothstep(0.34, 1.0, v) * coneFactor * lerp(0.28, 0.03, coneOpen);
      px *= 1 - conePinch;

      // Subtle crisp poise right at the tip on mid crown petals
      const tipPoisePull =
        -Math.pow(smoothstep(0.76, 1.0, v), 1.6) *
        tipDome *
        lerp(0.006, 0.02, starFactor) *
        (1 - outerStarGuard * 0.82) *
        inwardFlickScale *
        openQuill *
        height;

      // Whisper-light organic variation
      const edgeMask = Math.pow(v, 1.65) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 2.6 + rufflePhase + v * 1.7) *
        ruffleAmp *
        0.42 *
        edgeMask *
        (0.4 + 0.6 * outerFactor);

      const normalOffset = cupDepth + scrollOut + keelCrease + tipPoisePull + ripple;
      const tangentOffset = tipLift + scrollBackTan;

      let finalX = px;
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Graceful spiral nesting in the high center
      const spiralTwist =
        twistOffset * v * lerp(0.95, 0.3, coneOpen) * (0.7 + 0.3 * coneFactor);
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

      // === Dynamic Clear Sakura-Pink -> Pastel Blush-Sakura Star Vertex Coloring ===
      // 1. Base gradient across whorls: clear sakura-pink mid crown -> pale blush-sakura outer star
      let cr = lerp(pal.midR, pal.outerUpperR, midToOuter * (0.35 + 0.65 * upperBladeV));
      let cg = lerp(pal.midG, pal.outerUpperG, midToOuter * (0.35 + 0.65 * upperBladeV));
      let cb = lerp(pal.midB, pal.outerUpperB, midToOuter * (0.35 + 0.65 * upperBladeV));

      // 2. Outermost star petals soften gently toward frosted blush sakura-white near outer tips
      const guardPale = outerGuardFrost * smoothstep(0.42, 0.94, v) * 0.34;
      cr = lerp(cr, pal.rimR, guardPale);
      cg = lerp(cg, pal.rimG, guardPale);
      cb = lerp(cb, pal.rimB, guardPale);

      // 3. Clear sakura rose-pink spiral heart (inner whorls & cupped inner petal centers)
      const heartMask = clamp01(
        innerZone * (1 - smoothstep(0.84, 0.99, v) * 0.38) +
          (1 - midToOuter) * lowerBellyV * 0.38
      );
      cr = lerp(cr, pal.heartR, heartMask);
      cg = lerp(cg, pal.heartG, heartMask);
      cb = lerp(cb, pal.heartB, heartMask);

      // 4. Gentle deeper sakura blush on lower outer belly
      const bellyMask =
        outerBellyWhorl * lowerBellyV * lerp(0.32, 0.68, budDeepness) * (1 - absS * 0.22);
      cr = lerp(cr, pal.outerBellyR, bellyMask);
      cg = lerp(cg, pal.outerBellyG, bellyMask);
      cb = lerp(cb, pal.outerBellyB, bellyMask);

      // 5. Crisp snowy sakura-white highlight hugging the folded 剣弁 bevel crest & sharp tip!
      //    (Reproduces the luminous pale rolled edge line visible on every petal in Photos 4 & 5)
      const sideEdgeRim = smoothstep(0.84, 1.0, absS) * smoothstep(0.45, 0.92, v) * 0.42;
      const scrollRim = scrollCrestMask * 0.68;
      const rimMask = clamp01(Math.max(tipRimV * 0.72, sideEdgeRim, scrollRim));
      const rimStrength = lerp(0.58, 0.72, outerFactor);
      cr = lerp(cr, pal.rimR, rimMask * rimStrength);
      cg = lerp(cg, pal.rimG, rimMask * rimStrength);
      cb = lerp(cb, pal.rimB, rimMask * rimStrength);

      // 6. Faint natural ivory-cream claw glow right at the hidden receptacle base
      cr = lerp(cr, 0.94, clawCreamV * 0.26);
      cg = lerp(cg, 0.92, clawCreamV * 0.3);
      cb = lerp(cb, 0.82, clawCreamV * 0.24);

      // 7. Soft rosy ambient occlusion in the deep throat (stays rosy-sakura, never muddy gray)
      cr *= lerp(clawAO, 1.0, 0.74);
      cg *= lerp(clawAO, 1.0, 0.24);
      cb *= lerp(clawAO, 1.0, 0.4);

      _tmpSakuyaColor.setRGB(clamp01(cr), clamp01(cg), clamp01(cb), THREE.SRGBColorSpace);
      colArr[idx] = _tmpSakuyaColor.r;
      colArr[idx + 1] = _tmpSakuyaColor.g;
      colArr[idx + 2] = _tmpSakuyaColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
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
  const { mesh, lengthScale, widthScale, barbStrength, tipSway, curlJitter, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  // Graceful slender green rose sepals — tuck neatly beneath the open star bloom (Photo 5)
  const length = 1.18 * lengthScale;
  const maxHalfW = 0.135 * widthScale;

  // Authentic rose calyx reflex timing:
  // - bloom = 0.0..0.24: sepals clasp the bud belly & rise upright
  // - bloom = 0.25..0.60 -> 1.0: sepals reflex cleanly downward below the outer star petals
  const peelOpen = smoothstep(0.18, 0.66, bloom);
  const fullReflex = smoothstep(0.5, 1.0, bloom);
  const baseTilt = lerp(0.08, 1.72, peelOpen) + fullReflex * 0.48;
  const extraCurl = lerp(0.09, 1.02, peelOpen) + fullReflex * 0.32 + curlJitter * lerp(0.35, 1.0, peelOpen);

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    // Plump calyx clasp at the lower half tapering gracefully into a long slender whip-point
    const lowerCup = Math.pow(1 - v, 1.18) * (0.64 + 0.52 * Math.sin(Math.pow(v, 0.65) * Math.PI * 0.85));
    const whipTail = Math.pow(1 - v, 0.65) * smoothstep(0.42, 0.82, v) * 0.16;
    const barb1 = Math.exp(-Math.pow((v - 0.42) / 0.055, 2)) * barbStrength;
    const barb2 = Math.exp(-Math.pow((v - 0.62) / 0.048, 2)) * barbStrength * 0.68;
    const halfW =
      maxHalfW *
      (lerp(0.55, 1.0, baseBlend) * (lowerCup + whipTail) + (barb1 + barb2) * (1 - v * 0.45)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.38) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.15) * 0.045 * lerp(0.22, 1.0, peelOpen);

    // Hugs the ovoid bud lower half closely at low bloom, then sweeps cleanly outward
    const urnR = lerp(0.246, 0.272, baseBlend);
    const budHugCurve = Math.sin(v * Math.PI * 0.85) * 0.056 * (1 - peelOpen);
    const spineR =
      urnR +
      budHugCurve +
      Math.sin(segAngle * 0.82) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.22, peelOpen);
    const spineY =
      lerp(-0.195, -0.135, baseBlend) +
      Math.cos(segAngle * 0.9) * (v * length * 0.86) -
      Math.pow(v, 2.3) * lerp(0.0, 0.28, peelOpen) +
      sCurve;

    const swayX = Math.pow(v, 1.75) * tipSway * lerp(0.65, 1.0, 1 - peelOpen * 0.4);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW + swayX;
      const keel = (1 - Math.abs(s)) * 0.018 * (1 - v * 0.6);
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
  const sepalTextures = createSakuyaSepalTextures(maxAnisotropy);
  const leafTextures = createSakuyaLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

  // Soft powdery-velvet clear sakura-pink petals with restrained luminous sheen
  const petalBands: THREE.MeshPhysicalMaterial[] = [
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: innerTex.map,
      bumpMap: innerTex.bumpMap,
      bumpScale: 0.012,
      roughnessMap: innerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#d2547e'),
      emissiveIntensity: 0.045,
      sheen: 0.34,
      sheenColor: new THREE.Color('#ffccd9'),
      sheenRoughness: 0.66,
      clearcoat: 0.01,
      clearcoatRoughness: 0.72,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: midTex.map,
      bumpMap: midTex.bumpMap,
      bumpScale: 0.011,
      roughnessMap: midTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#e084a4'),
      emissiveIntensity: 0.032,
      sheen: 0.32,
      sheenColor: new THREE.Color('#ffdbe6'),
      sheenRoughness: 0.68,
      clearcoat: 0.01,
      clearcoatRoughness: 0.74,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: outerTex.map,
      bumpMap: outerTex.bumpMap,
      bumpScale: 0.011,
      roughnessMap: outerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#e8aec2'),
      emissiveIntensity: 0.022,
      sheen: 0.3,
      sheenColor: new THREE.Color('#ffe8f0'),
      sheenRoughness: 0.7,
      clearcoat: 0.01,
      clearcoatRoughness: 0.76,
      side: THREE.DoubleSide,
    }),
  ];
  materials.push(...petalBands);

  // Calm olive-forest soft-satin Type-0 miniature-rose foliage
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dce2d0'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.2,
    specularColor: new THREE.Color('#cbd4bc'),
    reflectivity: 0.16,
    sheen: 0.14,
    sheenColor: new THREE.Color('#5c7844'),
    sheenRoughness: 0.8,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#cfd8b8'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.009,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.54,
    reflectivity: 0.22,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d8e0c8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.03,
    reflectivity: 0.14,
    sheen: 0.28,
    sheenColor: new THREE.Color('#d0d8c4'),
    sheenRoughness: 0.82,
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
    const geo = createSakuyaPetalGeometry(segsU, segsV);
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

  const discGeo = new THREE.CylinderGeometry(0.15, 0.12, 0.06, lod.lowPolyStamen ? 14 : 24);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, -0.015, 0);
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

  // Authentic quincuncial rose calyx: 2 outer long-plumed barbed sepals, 1 mid, 2 slender inner
  const sepalMorphs = [
    { len: 1.38, wid: 1.08, barb: 0.26, sway: 0.14 },
    { len: 1.08, wid: 0.96, barb: 0.14, sway: -0.06 },
    { len: 1.24, wid: 1.04, barb: 0.24, sway: -0.1 },
    { len: 0.98, wid: 0.92, barb: 0.05, sway: 0.05 },
    { len: 1.04, wid: 0.95, barb: 0.06, sway: -0.05 },
  ];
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
    const morph = sepalMorphs[i];
    sepals.push({
      mesh: sMesh,
      angle,
      lengthScale: morph.len * (0.96 + rng() * 0.08),
      widthScale: morph.wid * (0.95 + rng() * 0.1),
      barbStrength: morph.barb,
      tipSway: morph.sway,
      curlJitter: (rng() - 0.5) * 0.14,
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
    const pal = sampleSakuyaPalette(b, _sakuyaPaletteScratch);
    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.007);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateSakuyaPetalGeometryAndColor(p, b, pal);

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
        segsU: 22,
        segsV: 16,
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
    segsU: 34,
    segsV: 28,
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
