import * as THREE from 'three';
import {
  createChaleurLeafTextures,
  createChaleurPetalTextures,
} from './chaleurTextures';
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

interface ChaleurPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (innermost heart) -> 1 (outermost guard/skirt petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  tipNotch: number;
  tipPoint: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleFreq: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
  asymBias: number;
  quarterPhase: number;
  toneJitter: number;
  warmShift: number;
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

interface ChaleurColorKeyframe {
  bloom: number;
  inner: RGBTuple;
  mid: RGBTuple;
  outer: RGBTuple;
  claw: RGBTuple;
  rim: RGBTuple;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 74; // Plush multi-layered pompon-rosette at full bloom!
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
 * Botanical color trajectory for Rosa Orientis Progressio 'Chaleur' (シャルール):
 * - 0.00 (つぼみ): Deep fiery crimson-scarlet / coral-red tight bud
 * - 0.34 (咲き始め): Radiant golden-yellow heart -> vivid tangerine-orange -> fiery coral-red cup
 * - 0.56 (咲き進み): Warm apricot-gold center -> luminous coral-pink & salmon-rose ruffled double
 * - 0.77 (満開・濃紅紫): Deep saturated berry-magenta / crimson-rose dense ruffled pompon
 * - 0.88 (満開・鮮桃): Vibrant bright rose-pink fluffy pompon
 * - 0.99 (開き切り): Soft airy powdery blush-pink / pastel lilac-pink fully opened pompon
 */
const CHALEUR_COLOR_KEYFRAMES: ChaleurColorKeyframe[] = [
  {
    bloom: 0.0,
    inner: { r: 0.98, g: 0.38, b: 0.14 },
    mid: { r: 0.88, g: 0.16, b: 0.17 },
    outer: { r: 0.74, g: 0.09, b: 0.15 },
    claw: { r: 0.96, g: 0.44, b: 0.12 },
    rim: { r: 0.95, g: 0.28, b: 0.24 },
  },
  {
    bloom: 0.34,
    inner: { r: 1.0, g: 0.76, b: 0.12 },
    mid: { r: 1.0, g: 0.4, b: 0.1 },
    outer: { r: 0.94, g: 0.2, b: 0.19 },
    claw: { r: 1.0, g: 0.82, b: 0.14 },
    rim: { r: 1.0, g: 0.56, b: 0.25 },
  },
  {
    bloom: 0.56,
    inner: { r: 1.0, g: 0.58, b: 0.22 },
    mid: { r: 0.98, g: 0.36, b: 0.44 },
    outer: { r: 0.9, g: 0.25, b: 0.46 },
    claw: { r: 1.0, g: 0.66, b: 0.2 },
    rim: { r: 0.99, g: 0.62, b: 0.62 },
  },
  {
    bloom: 0.77,
    inner: { r: 0.56, g: 0.02, b: 0.27 },
    mid: { r: 0.7, g: 0.06, b: 0.36 },
    outer: { r: 0.78, g: 0.12, b: 0.44 },
    claw: { r: 0.46, g: 0.02, b: 0.22 },
    rim: { r: 0.9, g: 0.3, b: 0.54 },
  },
  {
    bloom: 0.88,
    inner: { r: 0.84, g: 0.19, b: 0.51 },
    mid: { r: 0.93, g: 0.38, b: 0.67 },
    outer: { r: 0.96, g: 0.52, b: 0.75 },
    claw: { r: 0.74, g: 0.16, b: 0.44 },
    rim: { r: 0.99, g: 0.7, b: 0.84 },
  },
  {
    bloom: 1.0,
    inner: { r: 0.85, g: 0.47, b: 0.66 },
    mid: { r: 0.94, g: 0.67, b: 0.81 },
    outer: { r: 0.96, g: 0.77, b: 0.87 },
    claw: { r: 0.78, g: 0.42, b: 0.6 },
    rim: { r: 0.99, g: 0.87, b: 0.93 },
  },
];

interface SampledChaleurPalette {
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

const _paletteScratch: SampledChaleurPalette = {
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

function sampleChaleurPalette(bloom: number, out: SampledChaleurPalette): SampledChaleurPalette {
  const b = clamp01(bloom);
  let k0 = CHALEUR_COLOR_KEYFRAMES[0];
  let k1 = CHALEUR_COLOR_KEYFRAMES[CHALEUR_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < CHALEUR_COLOR_KEYFRAMES.length - 1; i++) {
    const a = CHALEUR_COLOR_KEYFRAMES[i];
    const c = CHALEUR_COLOR_KEYFRAMES[i + 1];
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
 * Dynamic morphing petal silhouette for Rosa Orientis Progressio 'Chaleur' (シャルール):
 * - Early bloom (bloom 0.0..0.44): 宝珠弁 (Hōju-ben) — plump rounded belly with a crisp,
 *   delicately pointed apex (`jewelPoint`)!
 * - Mid-to-Full bloom (bloom 0.55..1.00): 丸弁八重〜ポンポン咲き — the pointed tip smoothly
 *   relaxes and broadens into a plush, rounded, gently notched ruffled petal rim!
 */
function evalChaleurPetalCoords(
  s: number,
  v: number,
  t: number,
  bloom: number,
  tipNotch: number,
  tipPoint: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.495));

  // Early pointed jewel cusp fades out as the bloom transforms into a rounded ruffled pompon!
  const jewelPhase = 1 - smoothstep(0.36, 0.72, bloom);
  const pomponPhase = smoothstep(0.42, 0.84, bloom);

  const jewelCusp = Math.exp(-s2 * 15.0) * tipPoint * jewelPhase * lerp(0.72, 1.32, t);
  const softNotch = Math.exp(-s2 * 18.0) * tipNotch * (0.28 + 0.72 * pomponPhase);
  // Subtle lacy scalloped rim undulation emerging in the fluffy pompon stage
  const pomponScallop =
    Math.sin(s * Math.PI * 3.5) * 0.022 * pomponPhase * (1 - s2 * 0.7);

  // Fullness of rim shoulder increases as petals transform from sleek pointed cup -> plush pompon!
  const cosExp = lerp(lerp(0.76, 0.9, t), lerp(0.48, 0.6, t), pomponPhase);
  const rimY = Math.max(
    0.16,
    0.16 + 0.84 * Math.pow(cosTerm, cosExp) + jewelCusp - softNotch + pomponScallop
  );

  // Narrower jewel silhouette at early bloom -> broader plush obovate rim at pompon bloom
  const widthArc = lerp(lerp(0.64, 0.7, t), lerp(0.72, 0.78, t), pomponPhase);
  const rimX = Math.sin(s * Math.PI * widthArc) / Math.sin(Math.PI * 0.74);
  const vEff = v * rimY;
  const xNorm = lerp(s * 0.16, rimX, Math.pow(v, lerp(0.68, 0.56, pomponPhase)));
  return { xNorm, vEff };
}

/** Allocates a Chaleur petal BufferGeometry (positions, UVs, and dynamic vertex colors). */
function createChaleurPetalGeometry(segsU: number, segsV: number): THREE.BufferGeometry {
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

const spineYBuf = new Float32Array(SPINE_SAMPLES + 1);
const spineZBuf = new Float32Array(SPINE_SAMPLES + 1);
const spinePhiBuf = new Float32Array(SPINE_SAMPLES + 1);
const _tmpColor = new THREE.Color();

/**
 * Updates BOTH the 3D morphology AND the dynamic vertex colors of one of Chaleur's petals
 * across bloom 0.0 -> 1.0:
 *
 * - bloom = 0.00 (つぼみ): Tight pointed-ovoid fiery crimson-scarlet bud nestled inside tall sepals.
 * - bloom = 0.34 (咲き始め): Compact, sculptural **宝珠弁ディープカップ咲き** glowing golden-yellow
 *   inside -> vivid tangerine-orange -> fiery coral-vermilion outer cup, with smooth crisp pointed
 *   tips curled gently outward and low petal ruffle.
 * - bloom = 0.56 (咲き進み): Expanding **丸弁八重カップ〜ロゼット** melting from warm apricot-gold
 *   center into luminous coral-pink & salmon-rose ruffled petals.
 * - bloom = 0.77..0.88 (満開・濃マゼンタ〜鮮やかピンク): Dramatic transformation into a lush,
 *   voluminous, densely ruffled **ポンポンロゼット球 (pompon rosette sphere)**! Outer petals
 *   reflex deeply past horizontal to wrap the lower hemisphere, mid & inner petals expand and
 *   mound upward with rich multi-frequency ruffles in vivid deep magenta-rose -> bright rose-pink!
 * - bloom = 0.98..1.00 (開き切り): Airy, frothy, heavily ruffled **soft powdery blush-pink /
 *   pastel lilac-pink pompon**, ~40% fuller in diameter than the sleek early orange cup!
 */
function updateChaleurPetalGeometryAndColor(
  petal: ChaleurPetalData,
  bloom: number,
  pal: SampledChaleurPalette
): void {
  const {
    mesh,
    t,
    angle,
    widthScale,
    heightScale,
    cupDepthScale,
    tipNotch,
    tipPoint,
    twistOffset,
    rufflePhase,
    ruffleFreq,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    asymBias,
    quarterPhase,
    toneJitter,
    warmShift,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const colAttr = mesh.geometry.getAttribute('color') as THREE.BufferAttribute;
  const uvAttr = mesh.geometry.getAttribute('uv') as THREE.BufferAttribute;
  const posArr = posAttr.array as Float32Array;
  const colArr = colAttr.array as Float32Array;
  const uvArr = uvAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerCore = 1 - smoothstep(0.0, 0.42, t);
  const midZone = smoothstep(0.16, 0.5, t) * (1 - smoothstep(0.68, 0.92, t));
  const outerSkirt = smoothstep(0.58, 0.95, t);
  const outerFactor = Math.pow(t, 0.94);

  // Stage transition factors driving the dramatic cup -> pompon-rosette transformation!
  const earlyCupPhase = smoothstep(0.0, 0.4, bloom);
  const midDoublePhase = smoothstep(0.36, 0.68, bloom);
  const pomponPhase = smoothstep(0.58, 0.94, bloom);
  const lateFrothPhase = smoothstep(0.84, 1.0, bloom);

  const outerOpen = Math.pow(bloom, 0.78);
  const midOpen = Math.pow(bloom, 0.9);
  const coreOpen = smoothstep(0.28, 1.0, bloom);
  const openBlend = lerp(
    coreOpen,
    lerp(midOpen, outerOpen, smoothstep(0.42, 0.86, t)),
    smoothstep(0.08, 0.5, t)
  );

  // Dramatic bloom expansion: sleek compact early orange cup -> big lush fluffy pink/magenta pompon!
  const bloomSizeGrow = lerp(0.76, 1.15, smoothstep(0.08, 0.96, bloom));
  // Inner petals grow taller & fuller in pompon phase to build a rounded spherical dome!
  const innerPomponLift = lerp(0.56, 0.76, pomponPhase);
  const height =
    lerp(innerPomponLift, 1.14, Math.pow(t, 0.68)) * heightScale * bloomSizeGrow;
  const maxHalfWidth =
    lerp(0.27, 0.65, Math.pow(t, 0.68)) *
    widthScale *
    lerp(0.82, 1.16, smoothstep(0.1, 0.95, bloom));

  // Dense attachment ring keeps the pompon heart brimming & frothy
  const budRBase = lerp(0.026, 0.22, Math.pow(t, 1.15));
  const openRBase = lerp(0.038, 0.31, Math.pow(t, 1.02));
  const rBase = lerp(budRBase, openRBase, openBlend) + radialJitter;

  // Dome elevation: inner petals rise gently to form a plump pompon hemisphere at full bloom!
  const budYBase = lerp(0.085, -0.02, Math.pow(t, 0.88));
  const cupYBase = lerp(0.06, -0.05, Math.pow(t, 0.86));
  const pomponYBase = lerp(0.145, -0.105, Math.pow(t, 0.84));
  const yBaseStage1 = lerp(budYBase, cupYBase, earlyCupPhase);
  const yBase = lerp(yBaseStage1, pomponYBase, pomponPhase);

  // Quartered-rosette / fluffy multi-lobed swirl builds as bloom enters pompon stage!
  const quarterSwirl =
    Math.sin(angle * 4.0 + quarterPhase + t * 2.4) * innerCore * smoothstep(0.42, 0.96, bloom);
  const pomponFluff =
    Math.sin(angle * 5.0 + rufflePhase) * (0.4 + 0.6 * midZone) * pomponPhase;

  // Spine tilt trajectory:
  // 1. Bud (0.0): Tight upright ovoid (0.04..0.30)
  // 2. Early Cup (0.34): Sleek deep sculptural cup (inner 0.14..0.44, outer 0.48..0.88!)
  // 3. Mid Double (0.58): Open warm cupped rosette (inner 0.20..0.66, outer 0.82..1.38)
  // 4. Full Pompon (0.82): Plush spherical pompon! Inner petals mound upright-to-outward
  //    (0.24..0.92), mid petals fill the equator (0.95..1.52), outer petals reflex below
  //    horizontal (1.58..1.98) to create a true round ball silhouette!
  // 5. Late Frothy Pompon (1.0): Maximum full airy sphere (outer reflexing to 2.16 rad!)
  const budTilt = lerp(0.04, 0.3, Math.pow(t, 1.2));
  const earlyCupTilt =
    lerp(0.12, 0.44, smoothstep(0.0, 0.46, t)) +
    smoothstep(0.38, 1.0, t) * lerp(0.14, 0.48, smoothstep(0.38, 1.0, t));
  const midDoubleTilt =
    lerp(0.2, 0.68, smoothstep(0.0, 0.46, t)) +
    smoothstep(0.36, 1.0, t) * lerp(0.22, 0.72, smoothstep(0.36, 1.0, t));
  const fullPomponTilt =
    lerp(0.24, 0.96, smoothstep(0.0, 0.46, t)) +
    smoothstep(0.34, 1.0, t) * lerp(0.32, 1.04, smoothstep(0.34, 1.0, t)) +
    lateFrothPhase * lerp(0.08, 0.2, outerFactor);

  const tilt1 = lerp(budTilt, earlyCupTilt, earlyCupPhase);
  const tilt2 = lerp(tilt1, midDoubleTilt, midDoublePhase);
  const tilt =
    lerp(tilt2, fullPomponTilt, pomponPhase) +
    quarterSwirl * 0.22 +
    pomponFluff * 0.11 +
    tiltJitter * lerp(0.18, 1.0, bloom);

  // Curvature profile:
  // - Early cup: deep inward cup curve + crisp pointed outward lip flare on outer petals
  // - Full pompon: softer inward cup on inner dome, graceful outward reflex arch on mid/outer skirt!
  const bellyBulgeAngle =
    lerp(0.26, 0.14, outerFactor) * lerp(1.06, 0.42, pomponPhase);
  const upperInwardCup =
    (lerp(0.92, 0.56, outerFactor) * (1 - pomponPhase * outerSkirt * 0.88) -
      pomponPhase * outerSkirt * 0.18) *
    lerp(1.05, 0.48, openBlend);

  const baseLipCurl =
    lerp(0.05, 0.42, Math.pow(t, 1.05)) * lerp(0.12, 1.15, smoothstep(0.2, 0.96, bloom)) +
    pomponPhase * outerSkirt * 0.26;

  const baseCupRadius =
    lerp(0.15, 0.88, Math.pow(t, 0.88)) *
    lerp(0.72, 1.38, openBlend) *
    cupDepthScale;

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.08, 0.9, vv), 1.08);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.54, 1.0, vv), 1.38);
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

  const maxWrapAngle = lerp(1.24, 0.52, openBlend * outerFactor);
  const spiralTwist =
    twistOffset * lerp(0.92, 0.48, outerFactor) * lerp(0.45, 1.15, bloom) +
    quarterSwirl * 0.36;

  // Dramatic ruffle ramp: sleek silky edges in early orange cup -> frothy ruffled pompon edges!
  const ruffleStrength =
    ruffleAmp * lerp(0.1, lerp(0.3, 2.05, pomponPhase), smoothstep(0.15, 0.95, bloom)) *
    (1 + lateFrothPhase * 0.3);

  // Radial color zone weights for this petal
  const heartWeight = 1 - smoothstep(0.04, 0.48, t);
  const outerWeight = smoothstep(0.44, 0.96, t);
  const midWeight = clamp01(1 - heartWeight - outerWeight);

  const petalBaseR =
    pal.innerR * heartWeight + pal.midR * midWeight + pal.outerR * outerWeight;
  const petalBaseG =
    pal.innerG * heartWeight + pal.midG * midWeight + pal.outerG * outerWeight;
  const petalBaseB =
    pal.innerB * heartWeight + pal.midB * midWeight + pal.outerB * outerWeight;

  // Stronger warm golden-apricot basal glow in early/mid bloom; deeper magenta crease in full bloom
  const clawBaseStrength = lerp(0.76, 0.42, outerWeight) * lerp(1.0, 0.72, pomponPhase);
  const rimBaseStrength = lerp(0.22, 0.36, t) * lerp(0.85, 1.15, pomponPhase);

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;

      const { xNorm, vEff } = evalChaleurPetalCoords(s, v, t, bloom, tipNotch, tipPoint);

      const fIdx = clamp01(vEff) * SPINE_SAMPLES;
      const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
      const frac = fIdx - k0;
      const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
      const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
      const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

      const normY = -Math.sin(phi);
      const normZ = Math.cos(phi);

      const cupRadius = baseCupRadius + vEff * lerp(0.05, 0.36, openBlend);
      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.86 + 0.14 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = lerp(Math.sin(thetaWrap) * cupRadius, arc, openBlend * outerFactor * 0.34);

      const cupVertFade = smoothstep(0.05, 0.34, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.95, 0.36, openBlend * outerFactor) *
        cupVertFade;

      // Tuck tightly at bloom = 0 for a crisp ovoid bud
      const budDomeHug = Math.pow(smoothstep(0.3, 1.0, vEff), 1.1) * (1 - openBlend) * 0.64;
      px *= 1 - budDomeHug;

      // Natural asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.065;

      // Signature Chaleur multi-harmonic ruffled pompon margins!
      // Gentle smooth edge in early orange cup -> lush carnation/peony-like ruffles in full pink/magenta pompon!
      const edgeMask = Math.pow(v, 1.38) * smoothstep(0.22, 0.82, vEff);
      const ripple =
        (Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.9) +
          Math.sin(s * ruffleFreq * 1.92 - rufflePhase * 1.3 + vEff * 2.6) * 0.48 +
          Math.cos(s * ruffleFreq * 2.85 + rufflePhase * 0.7) * 0.22 * pomponPhase) *
        ruffleStrength *
        edgeMask;

      // Crisp jewel-corner roll on early cup -> soft billowy wave on mature pompon
      const earlyCornerRoll =
        s2 *
        smoothstep(0.52, 1.0, v) *
        lerp(0.03, 0.11, outerSkirt) *
        smoothstep(0.18, 0.55, bloom) *
        (1 - pomponPhase * 0.55);

      const normalDisp = cupDepth + ripple + earlyCornerRoll;

      let finalX = px;
      let finalY = spineY + normY * normalDisp;
      let finalZ = spineZ + normZ * normalDisp;

      const twistAngle = spiralTwist * vEff;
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

      uvArr[vIdx * 2] = clamp01(0.5 + xNorm * 0.46);
      uvArr[vIdx * 2 + 1] = clamp01(vEff);

      // === Dynamic Per-Vertex Color Shading ===
      const rimRibbon = smoothstep(0.68, 0.99, v) * (0.72 + 0.28 * (1 - absS * 0.32));
      const clawDepth = Math.exp(-Math.pow(vEff / 0.4, 1.45));

      let r = petalBaseR;
      let g = petalBaseG;
      let b = petalBaseB;

      // Basal claw warmth/depth (radiant yellow-orange glow inside cup -> rich berry shadow inside pompon)
      const clawMix = clawDepth * clawBaseStrength;
      r = lerp(r, pal.clawR, clawMix);
      g = lerp(g, pal.clawG, clawMix);
      b = lerp(b, pal.clawB, clawMix);

      // Sculptural crevice ambient occlusion between the 74 densely nested petals
      // so both the sleek orange cup AND the frothy pink/magenta pompon read with vivid 3D depth!
      const creviceOcclusion = lerp(0.56, 1.0, smoothstep(0.06, 0.78, vEff));
      const innerCrevice = lerp(0.84, 0.96, t);
      const shadeMul = lerp(creviceOcclusion * innerCrevice, 1.0, rimRibbon * 0.86);
      r *= lerp(shadeMul, 1.0, 0.34);
      g *= lerp(shadeMul, 1.0, 0.08);
      b *= lerp(shadeMul, 1.0, 0.14);

      // Luminous translucent ruffled petal lip highlight
      const rimMix = rimRibbon * rimBaseStrength;
      r = lerp(r, pal.rimR, rimMix);
      g = lerp(g, pal.rimG, rimMix);
      b = lerp(b, pal.rimB, rimMix);

      // Subtle organic petal-to-petal hue & luminance variation
      r += toneJitter * 0.48 + warmShift * 0.32;
      g += toneJitter * 0.62 + warmShift * 0.38;
      b += toneJitter * 0.56 - warmShift * 0.52;

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[pIdx] = _tmpColor.r;
      colArr[pIdx + 1] = _tmpColor.g;
      colArr[pIdx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  uvAttr.needsUpdate = true;
}

/** Trim rounded-urn receptacle matching Chaleur's medium Floribunda blooms. */
function getChaleurReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.056, -0.68),
    new THREE.Vector2(0.08, -0.54),
    new THREE.Vector2(0.17, -0.4),
    new THREE.Vector2(0.272, -0.25),
    new THREE.Vector2(0.3, -0.13),
    new THREE.Vector2(0.28, -0.04),
    new THREE.Vector2(0.22, 0.0),
    new THREE.Vector2(0.08, 0.01),
    new THREE.Vector2(0.0, 0.01),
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
 * Updates Chaleur's slender pointed sepals:
 * - Long, graceful upright foliaceous tips framing the fiery crimson bud (clearly visible
 *   rising above the closed buds in reference photos!)
 * - Reflex crisply downward underneath the expanding pompon sphere so they never poke
 *   through the reflexed lower petals!
 */
function updateSepalGeometry(sepal: SepalData, bloom: number): void {
  const { mesh, lengthScale, widthScale, curlJitter, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const length = 1.24 * lengthScale;
  const maxHalfW = 0.142 * widthScale;

  // Reflex generously downward as bloom matures into a round pompon sphere
  const baseTilt = lerp(0.14, 2.52, Math.pow(bloom, 0.62));
  const extraCurl = lerp(-0.14, 0.52, smoothstep(0.1, 0.92, bloom)) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 1.04) * (0.62 + 0.46 * Math.sin(Math.pow(v, 0.6) * Math.PI * 0.86));
    const barb =
      Math.exp(-Math.pow((v - 0.44) / 0.055, 2)) * 0.28 +
      Math.exp(-Math.pow((v - 0.64) / 0.048, 2)) * 0.18;
    const halfW =
      maxHalfW *
      (lerp(0.56, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.45)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.25) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.15) * 0.03 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.27, 0.292, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.88) * (v * length * 0.84) +
      Math.pow(v, 1.8) * lerp(-0.08, 0.08, bloom);
    const spineY =
      lerp(-0.13, -0.08, baseBlend) +
      Math.cos(segAngle * 0.94) * (v * length * 0.84) -
      Math.pow(v, 2.0) * lerp(0.0, 0.22, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.016 * (1 - v * 0.6);
      const cup = -s * s * 0.024 * (1 - v * 0.45);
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
 * Creates a healthy Type-0 Rosa Orientis Progressio 'Chaleur' serrated ovate-elliptic leaflet.
 */
function createChaleurLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 18;
  const segsV = 38;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  const teethCount = 13 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.025;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.78) * Math.PI), 0.68);
    const tipTaper = 1 - Math.pow(smoothstep(0.68, 1.0, v), 2.1) * 0.24;

    const toothMask = smoothstep(0.08, 0.2, v) * (1 - smoothstep(0.86, 0.98, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.72 ? frac / 0.72 : 1 - (frac - 0.72) / 0.28;
    const serration = 1 + (saw - 0.45) * 0.082 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipTaper * serration;
    const archY = -Math.pow(v, 1.8) * length * 0.18 + Math.sin(v * Math.PI) * length * 0.05;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.22;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.94);
      const marginRoll = -Math.pow(absS, 2.2) * width * 0.045 * Math.sin(v * Math.PI);

      const py = archY + vFold + marginRoll;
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

function createChaleurCompoundLeaf(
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

  const rachisLen = (leafletCount === 5 ? 1.56 : 1.02) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.11 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.06 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.1 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 16, 0.022 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1] as const) {
    const stipGeo = new THREE.PlaneGeometry(0.11 * scale, 0.32 * scale, 2, 4);
    stipGeo.rotateX(Math.PI * 0.5);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.045 * scale, 0.01 * scale, 0.17 * scale);
    stip.rotation.set(0.16, side * 0.18, side * -0.14);
    leafGroup.add(stip);
  }

  const termLen = 1.06 * scale;
  const termWidth = 0.68 * scale;
  const termGeo = createChaleurLeafletGeometry(termLen, termWidth, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.22 + (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.08, 0);
  termLeaflet.castShadow = true;
  termLeaflet.receiveShadow = true;
  leafGroup.add(termLeaflet);
  leaflets.push(termLeaflet);

  const pairSpecs =
    leafletCount === 5
      ? [
          { t: 0.4, scale: 0.78, yaw: 1.24 },
          { t: 0.74, scale: 0.88, yaw: 1.06 },
        ]
      : [{ t: 0.54, scale: 0.84, yaw: 1.16 }];

  pairSpecs.forEach((ps, pairIdx) => {
    const pt = rachisCurve.getPoint(ps.t);
    for (const side of [-1, 1]) {
      const lLen = 0.92 * scale * ps.scale;
      const lWidth = 0.6 * scale * ps.scale;
      const lGeo = createChaleurLeafletGeometry(
        lLen,
        lWidth,
        seed + 30 + pairIdx * 11 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.02 * scale, pt.y, pt.z);
      leaflet.rotation.order = 'YXZ';
      leaflet.rotation.y = side * (ps.yaw + (rng() - 0.5) * 0.1);
      leaflet.rotation.x = 0.18 + (rng() - 0.5) * 0.07;
      leaflet.rotation.z = side * -0.14;
      leaflet.castShadow = true;
      leaflet.receiveShadow = true;
      leafGroup.add(leaflet);
      leaflets.push(leaflet);
    }
  });

  return { group: leafGroup, leaflets };
}

function createSlenderThornGeometry(): THREE.BufferGeometry {
  const segsU = 10;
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
    const cx = v * 0.12;
    const cy = -Math.pow(v, 1.95) * 0.082;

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

interface ChaleurMaterials {
  petalMaterial: THREE.MeshPhysicalMaterial;
  leafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  sepalMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  filamentMat: THREE.MeshPhysicalMaterial;
  antherMat: THREE.MeshPhysicalMaterial;
  pistilMat: THREE.MeshPhysicalMaterial;
  dispose: () => void;
}

function createChaleurMaterials(maxAnisotropy: number): ChaleurMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createChaleurPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createChaleurLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // Neutral-sheen silk-velvet petal material preserving both fiery orange AND rich magenta/pastel pink!
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    emissive: new THREE.Color('#42121e'),
    emissiveIntensity: 0.032,
    sheen: 0.45,
    sheenColor: new THREE.Color('#ffe0ec'),
    sheenRoughness: 0.58,
    clearcoat: 0.015,
    clearcoatRoughness: 0.74,
    side: THREE.DoubleSide,
  });
  materials.push(petalMaterial);

  // Healthy deep forest-green Type-0 semi-glossy foliage (半照り葉)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ecf2e4'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.24,
    clearcoatRoughness: 0.36,
    specularIntensity: 0.48,
    specularColor: new THREE.Color('#d6e6cc'),
    reflectivity: 0.36,
    sheen: 0.16,
    sheenColor: new THREE.Color('#5a8646'),
    sheenRoughness: 0.7,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2ecd2'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.05,
    clearcoatRoughness: 0.62,
    reflectivity: 0.2,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2eed0'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.68,
    reflectivity: 0.18,
    sheen: 0.24,
    sheenColor: new THREE.Color('#c8dab4'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#8e3d3a'),
    roughness: 0.52,
    metalness: 0.02,
    clearcoat: 0.08,
    clearcoatRoughness: 0.54,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f6cc68'),
    emissive: new THREE.Color('#7a4408'),
    emissiveIntensity: 0.2,
    roughness: 0.56,
    metalness: 0.0,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#965008'),
    emissiveIntensity: 0.34,
    roughness: 0.72,
    metalness: 0.0,
  });
  materials.push(antherMat);

  const pistilMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6c070'),
    emissive: new THREE.Color('#6a4212'),
    emissiveIntensity: 0.16,
    roughness: 0.68,
    metalness: 0.0,
  });
  materials.push(pistilMat);

  return {
    petalMaterial,
    leafMaterial,
    stemMaterial,
    sepalMaterial,
    thornMaterial,
    filamentMat,
    antherMat,
    pistilMat,
    dispose: () => {
      materials.forEach((m) => m.dispose());
      textureSets.forEach((t) => t.dispose());
    },
  };
}

interface ChaleurHeadLod {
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

function buildChaleurFlowerHead(mats: ChaleurMaterials, lod: ChaleurHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'ChaleurFlowerHead';

  const rng = mulberry32(8400 + (lod.seedOffset ?? 0));
  const petals: ChaleurPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  const basePhase = rng() * Math.PI * 2;
  for (let i = 0; i < petalCount; i++) {
    const t = i / Math.max(1, petalCount - 1);
    const angle = basePhase + i * GOLDEN_ANGLE + (rng() - 0.5) * 0.048;
    const tipNotch = 0.024 + rng() * 0.052;
    const tipPoint = 0.088 + rng() * 0.062; // Crisp 宝珠弁 point in early orange cup!

    const geo = createChaleurPetalGeometry(segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `ChaleurPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.91 + rng() * 0.18,
      heightScale: 0.93 + rng() * 0.14,
      cupDepthScale: 0.9 + rng() * 0.22,
      tipNotch,
      tipPoint,
      twistOffset: (rng() - 0.5) * 0.28,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 3.1 + rng() * 2.2,
      ruffleAmp: lerp(0.02, 0.042, t) * (0.82 + rng() * 0.38),
      tiltJitter: (rng() - 0.5) * 0.11,
      radialJitter: (rng() - 0.5) * 0.008,
      asymBias: (rng() - 0.5) * 0.54,
      quarterPhase: (i % 4) * 0.35 + 0.3,
      toneJitter: (((i * 41) % 11) / 10 - 0.5) * 0.085,
      warmShift: (((i * 19) % 7) / 6 - 0.5) * 0.055,
      segsU,
      segsV,
    });
  }

  // Receptacle
  const receptacleProfile = getChaleurReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 14 : 26);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  // Deeply nestled warm golden stamens (only peeking softly at very late bloom > 0.92)
  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.15,
      ringFrac: frac,
      height: lerp(0.16, 0.25, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.8 + rng() * 0.3,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0046,
    0.0066,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.02, 0)
    : new THREE.SphereGeometry(0.019, 7, 5);
  antherGeo.scale(1.18, 0.78, 0.92);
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
      lerp(0.98, 1.0, s),
      lerp(0.74, 0.56, s),
      lerp(0.2, 0.08, s),
      THREE.SRGBColorSpace
    );
    antherInst.setColorAt(i, tmpColor);
  }
  if (antherInst.instanceColor) antherInst.instanceColor.needsUpdate = true;
  stamenGroup.add(antherInst);

  const PISTIL_COUNT = lod.pistilCount;
  const pistilSpecs: PistilSpec[] = [];
  for (let i = 0; i < PISTIL_COUNT; i++) {
    const frac = i / Math.max(1, PISTIL_COUNT);
    pistilSpecs.push({
      angle: i * GOLDEN_ANGLE,
      radius: Math.sqrt(frac) * 0.036,
      height: 0.13 + (1 - frac) * 0.04 + (rng() - 0.5) * 0.015,
      lean: frac * 0.16,
    });
  }
  const pistilGeo = new THREE.CylinderGeometry(0.0065, 0.0085, 1.0, 5);
  pistilGeo.translate(0, 0.5, 0);
  geometries.push(pistilGeo);
  const pistilInst = new THREE.InstancedMesh(pistilGeo, mats.pistilMat, PISTIL_COUNT);
  pistilInst.name = 'Pistils';
  stamenGroup.add(pistilInst);

  // 5 slender foliaceous sepals
  const sepals: SepalData[] = [];
  for (let i = 0; i < 5; i++) {
    const angle = basePhase + ((i + 0.5) / 5) * Math.PI * 2 + (rng() - 0.5) * 0.05;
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
      widthScale: 0.94 + rng() * 0.14,
      curlJitter: (rng() - 0.5) * 0.14,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.16, lod.shellCols, lod.shellRows, -0.58, 1.38);
  const flowerCollisionMeshes: THREE.Mesh[] = [
    receptacleMesh,
    ...petals.slice(Math.floor(petals.length * 0.55)).map((p) => p.mesh),
    ...sepals.map((s) => s.mesh),
  ];

  const dummyPos = new THREE.Vector3();
  const dummyTip = new THREE.Vector3();
  const dummyQuat = new THREE.Quaternion();
  const dummyScale = new THREE.Vector3();
  const dummyMat = new THREE.Matrix4();
  const yUp = new THREE.Vector3(0, 1, 0);
  const dirVec = new THREE.Vector3();

  function updateStamensAndPistils(bloom: number): number {
    // Chaleur stays a brimming ruffled pompon even at late full bloom; tiny hint only > 0.93
    const reveal = smoothstep(0.92, 1.0, bloom);
    stamenGroup.visible = bloom > 0.92;
    if (!stamenGroup.visible) return 0;

    for (let i = 0; i < PISTIL_COUNT; i++) {
      const pi = pistilSpecs[i];
      const bx = Math.sin(pi.angle) * pi.radius;
      const bz = Math.cos(pi.angle) * pi.radius;
      dirVec
        .set(
          Math.sin(pi.angle) * Math.sin(pi.lean),
          Math.cos(pi.lean),
          Math.cos(pi.angle) * Math.sin(pi.lean)
        )
        .normalize();
      dummyQuat.setFromUnitVectors(yUp, dirVec);
      dummyPos.set(bx, 0.03, bz);
      dummyScale.set(1, pi.height * lerp(0.7, 1.0, reveal), 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      pistilInst.setMatrixAt(i, dummyMat);
    }
    pistilInst.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const r = lerp(0.036, 0.078, sp.ringFrac);
      const bx = Math.sin(sp.angle) * r;
      const bz = Math.cos(sp.angle) * r;
      const lean = lerp(0.14, 0.38, sp.ringFrac) * reveal + sp.leanJitter;
      const dirAng = sp.angle + sp.swayJitter;
      dirVec
        .set(
          Math.sin(dirAng) * Math.sin(lean),
          Math.cos(lean),
          Math.cos(dirAng) * Math.sin(lean)
        )
        .normalize();
      dummyQuat.setFromUnitVectors(yUp, dirVec);
      const len = sp.height * lerp(0.65, 1.0, reveal);
      dummyPos.set(bx, 0.035, bz);
      dummyScale.set(1, len, 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      filamentInst.setMatrixAt(i, dummyMat);

      dummyTip.copy(dummyPos).addScaledVector(dirVec, len);
      dummyScale.setScalar(sp.antherScale * lerp(0.6, 1.0, reveal));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }
    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;
    return 0;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    const pal = sampleChaleurPalette(b, _paletteScratch);

    shellBuffer.setMode(b < 0.42 ? 'cylindrical' : 'spherical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateChaleurPetalGeometryAndColor(p, b, pal);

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
          b < 0.45 ? 0.005 : 0.004,
          0.16,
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
          true,
          0.0
        );
      }
    }

    const stamenClamped = updateStamensAndPistils(b);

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
        0.44,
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

/** Creates the shared potted-mode flower-head kit for Rosa Orientis Progressio 'Chaleur'. */
export function createChaleurPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createChaleurMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildChaleurFlowerHead(mats, {
        petalCount: 46,
        segsU: 9,
        segsV: 6,
        sepalSegsU: 4,
        sepalSegsV: 6,
        stamenCount: 12,
        pistilCount: 5,
        shellCols: 64,
        shellRows: 48,
        lowPolyStamen: true,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.66,
        true // syncDynamicColors = true so potted blooms shift color AND shape smoothly!
      );
    },
    dispose: mats.dispose,
  };
}

interface CutSprayBloom {
  head: ReturnType<typeof buildChaleurFlowerHead>;
  stageMode: 'hero' | 'earlyCup' | 'midCoral' | 'bud';
}

function createTaperedStemGeometry(
  curve: THREE.CatmullRomCurve3,
  rTop: number,
  rBottom: number,
  tubularSegs: number,
  radialSegs: number
): THREE.BufferGeometry {
  const rings = tubularSegs + 1;
  const cols = radialSegs + 1;
  const positions = new Float32Array(rings * cols * 3);
  const normals = new Float32Array(rings * cols * 3);
  const uvs = new Float32Array(rings * cols * 2);
  const indices: number[] = [];

  const pt = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const prevTan = new THREE.Vector3();
  const norm = new THREE.Vector3();
  const binorm = new THREE.Vector3();
  const axis = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const radial = new THREE.Vector3();

  curve.getTangent(0, prevTan).normalize();
  const ref = Math.abs(prevTan.y) < 0.92 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  norm.crossVectors(prevTan, ref).normalize();
  binorm.crossVectors(prevTan, norm).normalize();

  for (let j = 0; j <= tubularSegs; j++) {
    const t = j / tubularSegs;
    curve.getPoint(t, pt);
    curve.getTangent(t, tan).normalize();

    if (j > 0) {
      axis.crossVectors(prevTan, tan);
      const sinA = axis.length();
      const cosA = Math.max(-1, Math.min(1, prevTan.dot(tan)));
      if (sinA > 1e-6) {
        axis.divideScalar(sinA);
        q.setFromAxisAngle(axis, Math.atan2(sinA, cosA));
        norm.applyQuaternion(q).normalize();
        binorm.crossVectors(tan, norm).normalize();
      }
      prevTan.copy(tan);
    }

    const taperT = smoothstep(0.0, 0.34, t);
    const radius = lerp(rTop, rBottom, taperT);

    for (let i = 0; i <= radialSegs; i++) {
      const u = i / radialSegs;
      const a = u * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      radial.set(
        norm.x * ca + binorm.x * sa,
        norm.y * ca + binorm.y * sa,
        norm.z * ca + binorm.z * sa
      );

      const idx = j * cols + i;
      positions[idx * 3] = pt.x + radial.x * radius;
      positions[idx * 3 + 1] = pt.y + radial.y * radius;
      positions[idx * 3 + 2] = pt.z + radial.z * radius;

      normals[idx * 3] = radial.x;
      normals[idx * 3 + 1] = radial.y;
      normals[idx * 3 + 2] = radial.z;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = t * 4.0;
    }
  }

  for (let j = 0; j < tubularSegs; j++) {
    for (let i = 0; i < radialSegs; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, c, d, a, d, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

/**
 * Generates the complete procedural Rosa Orientis Progressio 'Chaleur' (シャルール)
 * cut-spray assembly showcasing its dramatic polychromatic transformation in ONE corymb:
 * - 1 high-detail 74-petal hero bloom at center: smoothly morphs across bloom 0 -> 1 from
 *   fiery crimson-red bud -> golden-tangerine & coral pointed-tip cup (宝珠弁) -> warm
 *   coral-pink double -> saturated deep magenta-rose ruffled pompon -> frothy powdery pink!
 * - 3 companion blooms on graceful arching spray pedicels (at default bloom 0.78):
 *   1. Glowing golden-orange & fiery coral-red pointed-tip cup (left)
 *   2. Warm apricot-coral-pink ruffled mid-bloom (right-back)
 *   3. Fiery crimson-red tight bud with slender tall green sepals (upper-right)
 * - Healthy Type-0 deep forest-green 3- and 5-leaflet compound leaves & slender thorns.
 */
export function buildChaleurRose(
  maxAnisotropy = 8,
  initialBloom = 0.78
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'ChaleurRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createChaleurMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const sprayBlooms: CutSprayBloom[] = [];
  const flowerCollisionMeshes: THREE.Mesh[] = [];
  const sprayGroup = new THREE.Group();
  sprayGroup.name = 'ChaleurSprayGroup';
  group.add(sprayGroup);

  // === Hero 74-Petal Morphing Bloom (Cup -> Ruffled Pompon) ===
  const heroHead = buildChaleurFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 22,
    segsV: 14,
    sepalSegsU: 6,
    sepalSegsV: 12,
    stamenCount: 24,
    pistilCount: 8,
    shellCols: 128,
    shellRows: 96,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  // Calibrated for 中輪 (7.5 cm -> ~2.17 world units at default bloom!)
  heroHead.flowerHead.scale.setScalar(0.56);
  heroHead.flowerHead.position.set(0.0, 0.52, 0.16);
  heroHead.flowerHead.rotation.set(0.32, 0.18, -0.04);
  heroHead.flowerHead.updateMatrix();
  sprayGroup.add(heroHead.flowerHead);
  sprayBlooms.push({ head: heroHead, stageMode: 'hero' });
  flowerCollisionMeshes.push(...heroHead.flowerCollisionMeshes);

  const heroJoin = new THREE.Vector3(0, -0.65, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Sturdy, Graceful Floribunda Spray Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    heroJoin,
    new THREE.Vector3(0.0, -0.14, 0.03),
    new THREE.Vector3(-0.02, -0.86, 0.0),
    new THREE.Vector3(-0.07, -1.94, 0.03),
    new THREE.Vector3(-0.13, -3.08, 0.07),
    new THREE.Vector3(-0.17, -4.2, 0.11),
  ]);
  const stemRadius = 0.062;
  const stemGeo = createTaperedStemGeometry(stemCurve, 0.042, stemRadius, 56, 14);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#a8b88a', roughness: 0.86 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === 3 Companion Blooms showcasing Red Bud -> Fiery Orange Cup -> Warm Coral-Pink -> Magenta Pompon ===
  const companionSpecs: {
    attachT: number;
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    scale: number;
    stageMode: 'earlyCup' | 'midCoral' | 'bud';
    seedOffset: number;
  }[] = [
    // 1. Sleek glowing golden-tangerine & fiery coral pointed-tip cup (left)
    {
      attachT: 0.16,
      pos: new THREE.Vector3(-1.38, 0.36, -0.52),
      dir: new THREE.Vector3(-0.52, 0.78, -0.14).normalize(),
      scale: 0.5,
      stageMode: 'earlyCup',
      seedOffset: 17,
    },
    // 2. Warm apricot-coral-pink ruffled mid-bloom (right)
    {
      attachT: 0.19,
      pos: new THREE.Vector3(1.38, 0.16, -0.46),
      dir: new THREE.Vector3(0.56, 0.74, -0.16).normalize(),
      scale: 0.49,
      stageMode: 'midCoral',
      seedOffset: 34,
    },
    // 3. Fiery crimson-red tight ovoid bud with long crisp sepals rising above (upper back-right)
    {
      attachT: 0.13,
      pos: new THREE.Vector3(0.46, 1.02, -0.74),
      dir: new THREE.Vector3(0.22, 0.93, -0.26).normalize(),
      scale: 0.46,
      stageMode: 'bud',
      seedOffset: 51,
    },
  ];

  const yUp = new THREE.Vector3(0, 1, 0);
  const qAlign = new THREE.Quaternion();
  const qSpin = new THREE.Quaternion();

  companionSpecs.forEach((cs, idx) => {
    const compHead = buildChaleurFlowerHead(mats, {
      petalCount: 48,
      segsU: 10,
      segsV: 8,
      sepalSegsU: 5,
      sepalSegsV: 10,
      stamenCount: 14,
      pistilCount: 5,
      shellCols: 80,
      shellRows: 64,
      lowPolyStamen: true,
      seedOffset: cs.seedOffset,
    });

    qAlign.setFromUnitVectors(yUp, cs.dir);
    qSpin.setFromAxisAngle(yUp, idx * 1.9 + 0.4);
    qAlign.multiply(qSpin);

    compHead.flowerHead.scale.setScalar(cs.scale);
    compHead.flowerHead.position.copy(cs.pos);
    compHead.flowerHead.quaternion.copy(qAlign);
    compHead.flowerHead.updateMatrix();
    sprayGroup.add(compHead.flowerHead);

    sprayBlooms.push({ head: compHead, stageMode: cs.stageMode });
    flowerCollisionMeshes.push(...compHead.flowerCollisionMeshes);

    const startPt = stemCurve.getPoint(cs.attachT);
    const joinPt = new THREE.Vector3(0, -0.64, 0).applyMatrix4(compHead.flowerHead.matrix);
    const midPt = startPt
      .clone()
      .lerp(joinPt, 0.5)
      .add(new THREE.Vector3((joinPt.x - startPt.x) * 0.14, 0.14, (joinPt.z - startPt.z) * 0.14));
    const pedCurve = new THREE.CatmullRomCurve3([startPt, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 12, 0.032, 9, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `CompanionPedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);
  });

  // === Refined Floribunda Thorns ===
  const thornGeo = createSlenderThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.3, angle: 0.65, scale: 0.74 },
    { t: 0.44, angle: -1.4, scale: 0.8 },
    { t: 0.58, angle: 2.35, scale: 0.84 },
    { t: 0.72, angle: -0.45, scale: 0.86 },
    { t: 0.86, angle: 1.75, scale: 0.82 },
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
    thorn.position.copy(pt).addScaledVector(radialDir, stemRadius * 0.88);
    const basis = new THREE.Matrix4().makeBasis(radialDir, axis, zAxis);
    thorn.quaternion.setFromRotationMatrix(basis);
    thorn.scale.setScalar(tp.scale);
    thorn.castShadow = true;
    thorn.receiveShadow = true;
    group.add(thorn);
  });

  // === Healthy Type-0 Semi-Glossy Compound Leaves ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.28, azimuth: 1.08, pitch: -0.24, scale: 0.9, leaflets: 3, seed: 8401 },
    { t: 0.49, azimuth: 3.06, pitch: -0.2, scale: 1.04, leaflets: 5, seed: 8402 },
    { t: 0.73, azimuth: -1.12, pitch: -0.18, scale: 1.0, leaflets: 5, seed: 8403 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createChaleurCompoundLeaf(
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

  function evalCompanionBloom(globalBloom: number, mode: CutSprayBloom['stageMode']): number {
    const b = clamp01(globalBloom);
    if (b <= 1e-4) return 0;
    switch (mode) {
      case 'hero':
        return b;
      case 'midCoral':
        return clamp01(b * 0.73);
      case 'earlyCup':
        return clamp01(b * 0.45);
      case 'bud':
        return clamp01(b * 0.13);
    }
  }

  function setBloom(bloom: number): void {
    currentBloom = clamp01(bloom);

    let petalAdjustments = 0;
    let petalMaxPush = 0;
    let sepalAdjustments = 0;
    let sepalMaxPush = 0;
    let stamenClamped = 0;

    for (const sb of sprayBlooms) {
      const localBloom = evalCompanionBloom(currentBloom, sb.stageMode);
      const stats = sb.head.updateHead(localBloom);
      petalAdjustments += stats.petalAdjustments;
      if (stats.petalMaxPush > petalMaxPush) petalMaxPush = stats.petalMaxPush;
      sepalAdjustments += stats.sepalAdjustments;
      if (stats.sepalMaxPush > sepalMaxPush) sepalMaxPush = stats.sepalMaxPush;
      stamenClamped += stats.stamenClamped;
    }

    group.updateMatrixWorld(true);
    const leafAdjustments = resolveLeafCollisions(
      leafCollisionNodes,
      stemCurve,
      stemRadius,
      sprayGroup,
      flowerCollisionMeshes
    );

    lastStats = {
      petalAdjustments,
      petalMaxPush,
      sepalAdjustments,
      sepalMaxPush,
      stamenClamped,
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
      sprayBlooms.forEach((sb) => sb.head.dispose());
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
