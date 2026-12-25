import * as THREE from 'three';
import {
  createGrahamThomasLeafTextures,
  createGrahamThomasPetalTextures,
} from './grahamThomasTextures';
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

interface GrahamPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (deep golden heart) -> 1 (outermost buttercup-cream cup petal)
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
  quarterPhase: number;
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

interface GrahamColorKeyframe {
  bloom: number;
  inner: RGBTuple;
  mid: RGBTuple;
  outer: RGBTuple;
  claw: RGBTuple;
  rim: RGBTuple;
  budFlush: number;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5)); // ~137.507764 deg
const PETAL_COUNT = 64; // Iconic ~60-petal lush English Rose cup-to-rosette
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
 * Botanical color trajectory for David Austin 'Graham Thomas' (AUSmas, 1983 — WFRS Rose Hall of Fame):
 * - 0.00 (つぼみ): Deep honey-gold / rich apricot-yellow bud with a faint warm coppery-coral kiss on outer tips
 * - 0.36 (咲き始め・濃山吹カップ): Saturated pure rich golden-yellow (濃山吹色) glowing inside a deep classic cup
 * - 0.64 (カップ咲き・標準): Iconic Graham Thomas luminous buttercup-gold heart -> vivid pure yellow mid-cup -> warm cream-yellow outer rim
 * - 1.00 (満開・ロゼット): Radiant pure yellow center softening gently to sunlit lemon-cream outer petals with a warm golden stamen peek
 */
const GRAHAM_COLOR_KEYFRAMES: GrahamColorKeyframe[] = [
  {
    bloom: 0.0,
    inner: { r: 0.96, g: 0.49, b: 0.0 },
    mid: { r: 0.96, g: 0.54, b: 0.0 },
    outer: { r: 0.93, g: 0.52, b: 0.01 },
    claw: { r: 0.88, g: 0.38, b: 0.0 },
    rim: { r: 0.98, g: 0.68, b: 0.05 },
    budFlush: 1.0,
  },
  {
    bloom: 0.36,
    inner: { r: 0.98, g: 0.53, b: 0.0 },
    mid: { r: 0.98, g: 0.62, b: 0.0 },
    outer: { r: 0.97, g: 0.7, b: 0.01 },
    claw: { r: 0.9, g: 0.42, b: 0.0 },
    rim: { r: 0.99, g: 0.79, b: 0.08 },
    budFlush: 0.22,
  },
  {
    bloom: 0.64,
    inner: { r: 0.98, g: 0.56, b: 0.0 },
    mid: { r: 0.98, g: 0.66, b: 0.0 },
    outer: { r: 0.97, g: 0.75, b: 0.03 },
    claw: { r: 0.9, g: 0.45, b: 0.0 },
    rim: { r: 1.0, g: 0.83, b: 0.14 },
    budFlush: 0.0,
  },
  {
    bloom: 1.0,
    inner: { r: 0.98, g: 0.62, b: 0.0 },
    mid: { r: 0.98, g: 0.73, b: 0.04 },
    outer: { r: 0.98, g: 0.82, b: 0.18 },
    claw: { r: 0.91, g: 0.5, b: 0.0 },
    rim: { r: 1.0, g: 0.89, b: 0.36 },
    budFlush: 0.0,
  },
];

interface SampledGrahamPalette {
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
  budFlush: number;
}

const _paletteScratch: SampledGrahamPalette = {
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
  budFlush: 0,
};

function sampleGrahamPalette(bloom: number, out: SampledGrahamPalette): SampledGrahamPalette {
  const b = clamp01(bloom);
  let k0 = GRAHAM_COLOR_KEYFRAMES[0];
  let k1 = GRAHAM_COLOR_KEYFRAMES[GRAHAM_COLOR_KEYFRAMES.length - 1];
  for (let i = 0; i < GRAHAM_COLOR_KEYFRAMES.length - 1; i++) {
    const a = GRAHAM_COLOR_KEYFRAMES[i];
    const c = GRAHAM_COLOR_KEYFRAMES[i + 1];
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

  out.budFlush = lerp(k0.budFlush, k1.budFlush, f);
  return out;
}

/**
 * Smooth rim-aligned broad English Rose obovate petal mapping (豊かな丸弁カップ咲き):
 * Produces plump, softly curved, generous buttercup petals with a gentle natural heart dimple.
 */
function evalGrahamObovateCoords(
  s: number,
  v: number,
  notchStrength: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.49));
  const notchDip = Math.exp(-s2 * 15.0) * notchStrength;
  const rimY = Math.max(0.14, 0.14 + 0.86 * Math.pow(cosTerm, 0.72) - notchDip);
  const rimX = Math.sin(s * Math.PI * 0.78);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.18, rimX, Math.pow(v, 0.7));
  return { xNorm, vEff };
}

function createGrahamPetalGeometry(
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
      const { xNorm, vEff } = evalGrahamObovateCoords(s, v, notchStrength);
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
 * Updates BOTH the 3D deep-cup-to-rosette English Rose geometry AND the dynamic rich-yellow
 * vertex coloration of David Austin 'Graham Thomas':
 *
 * - bloom = 0.00 (つぼみ): Plump ovoid golden-honey bud with a warm coral-apricot blush on outer tips.
 * - bloom = 0.36 (咲き始め): Deep, romantic, saturated buttercup-gold chalice (濃い山吹色のディープカップ).
 * - bloom = 0.64 (カップ咲き・標準): Classic Graham Thomas deep rounded cup — lush, loosely cupped
 *     pure yellow outer petals cradling a softly swirled, richly golden nested heart!
 * - bloom = 1.00 (満開・ロゼット): Generous, open cup-rosette (~9 cm) with softly reflexed cream-yellow
 *     outer petals, gently ruffled inner rosette swirls, and a charming golden-amber stamen glint at center!
 */
function updateGrahamPetalGeometryAndColor(
  petal: GrahamPetalData,
  bloom: number,
  pal: SampledGrahamPalette
): void {
  const {
    mesh,
    t,
    angle,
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
    quarterPhase,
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

  const innerHeart = 1 - smoothstep(0.0, 0.42, t);
  const midCupBand = smoothstep(0.2, 0.52, t) * (1 - smoothstep(0.74, 0.96, t));
  const outerGuard = smoothstep(0.72, 0.98, t);
  const outerFactor = Math.pow(t, 0.98);

  // Romantic, soft English-rose rosette swirl in the golden heart (more relaxed & romantic than Queen of Sweden!)
  const rosetteLobe =
    Math.sin(angle * 4.0 + quarterPhase + t * 2.0) * innerHeart * smoothstep(0.32, 1.0, bloom);
  const outerWave = Math.sin(angle * 5.0 + 0.5) * outerGuard * smoothstep(0.24, 1.0, bloom);

  const guardOpen = Math.pow(bloom, 0.78);
  const midOpen = Math.pow(bloom, 0.9);
  const coreOpen = smoothstep(0.3, 1.0, bloom);
  const openBlend = lerp(
    coreOpen,
    lerp(midOpen, guardOpen, smoothstep(0.36, 0.84, t)),
    smoothstep(0.06, 0.46, t)
  );

  // Full, generous medium-large English Rose petal proportions
  const baseHeight = lerp(0.64, 1.15, Math.pow(t, 0.66));
  const height =
    baseHeight *
    heightScale *
    lerp(0.86, 1.06, bloom) *
    (1 + rosetteLobe * 0.06 + outerWave * 0.05);

  const maxHalfWidth =
    lerp(0.29, 0.69, Math.pow(t, 0.58)) * widthScale * lerp(0.9, 1.06, bloom);

  const budRBase = lerp(0.028, 0.24, Math.pow(t, 1.12));
  const openRBase = lerp(0.055, 0.325, Math.pow(t, 1.02));
  const rBase = lerp(budRBase, openRBase, openBlend) + radialJitter;

  const yBase =
    lerp(0.11, -0.052, Math.pow(t, 0.85)) -
    coreOpen * innerHeart * 0.025 -
    outerGuard * bloom * 0.032;

  // === Spine Curvature (Classic Deep English Cup -> Open Romantic Cupped Rosette!) ===
  const budTilt = lerp(0.07, 0.38, Math.pow(t, 1.14));
  const deepCupTilt =
    lerp(0.18, 0.56, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.34, 1.0, t) * lerp(0.16, 0.68, smoothstep(0.34, 1.0, t));
  const rosetteOpenTilt =
    lerp(0.28, 0.94, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.32, 1.0, t) * lerp(0.24, 0.78, smoothstep(0.32, 1.0, t));

  const earlyPhase = smoothstep(0.0, 0.64, bloom);
  const latePhase = smoothstep(0.6, 1.0, bloom);
  const baseTilt = lerp(lerp(budTilt, deepCupTilt, earlyPhase), rosetteOpenTilt, latePhase);

  const tilt =
    baseTilt +
    rosetteLobe * 0.16 +
    outerWave * 0.1 +
    tiltJitter * lerp(0.35, 0.88, bloom);

  // Lush deep bowl belly & curved English Rose inward embrace (stronger bowl depth at 0.35..0.70!)
  const bellyBulgeAngle =
    lerp(0.24, 0.38, Math.sin(t * Math.PI * 0.86)) * lerp(0.98, 0.64, openBlend);

  const cupHugPeak =
    lerp(0.84, 1.04, midCupBand) * (1 - outerGuard * lerp(0.22, 0.68, guardOpen));
  const upperInwardCup =
    cupHugPeak * lerp(1.16, 0.54, Math.pow(bloom, 0.98)) * cupDepthScale;

  // Softly rolled, romantic outer petal lip emerging in late cup / rosette stage
  const baseLipCurl =
    (outerGuard * lerp(0.16, 0.52, guardOpen) +
      midCupBand * smoothstep(0.62, 1.0, bloom) * 0.18) *
    lerp(0.24, 1.0, bloom);

  const baseCupRadius =
    lerp(0.17, 0.7, Math.pow(t, 0.9)) *
    lerp(0.84, 1.16, openBlend) *
    (1 + outerGuard * 0.16 * guardOpen);

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.45, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.13, 0.96, vv), 1.1);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.68, 1.0, vv), 1.72);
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

  const maxWrapAngle = lerp(1.34, 0.86, outerFactor) * lerp(1.05, 0.78, openBlend);
  const guardRimStrength = outerGuard * lerp(0.02, 0.072, guardOpen) * height;

  const innerWeight = 1 - smoothstep(0.06, 0.52, t);
  const outerWeight = smoothstep(0.44, 0.96, t);
  const outerGuardClaw = smoothstep(0.76, 1.0, t);

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const guardRimV = Math.pow(smoothstep(0.56, 1.0, v), 1.55);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;

      const { xNorm, vEff } = evalGrahamObovateCoords(s, v, notchStrength);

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
        baseCupRadius + vEff * lerp(0.04, 0.2, outerGuard) * lerp(0.52, 1.18, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.8 + 0.2 * Math.sin(vEff * Math.PI * 0.92);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, outerGuard * 0.16 * guardOpen);

      const cupVertFade = smoothstep(0.06, 0.42, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.94, 0.7, outerGuard * guardOpen) *
        cupVertFade;

      const domeHug =
        smoothstep(0.4, 1.0, vEff) *
        (1 - outerGuard * lerp(0.18, 0.68, openBlend)) *
        lerp(0.36, 0.03, openBlend);
      px *= 1 - domeHug;

      px += asymBias * vEff * maxHalfWidth * 0.07;

      // Soft, natural Old-Rose rim undulation (gently organic, lusher inside the golden rosette heart)
      const upperCrownMask = smoothstep(0.32, 0.86, vEff);
      const crownEdgeMask = Math.pow(v, 1.65) * upperCrownMask * (0.3 + 0.7 * (1 - s2 * 0.45));
      const heartRuffleBoost = 1 + innerHeart * lerp(0.7, 2.2, bloom);
      const primaryWave = Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.7);
      const secondaryWave =
        Math.sin(s * (ruffleFreq * 2.05) - rufflePhase * 1.25 + vEff * 2.8) *
        lerp(0.15, 0.45, innerHeart);
      const ripple = (primaryWave + secondaryWave) * ruffleAmp * heartRuffleBoost * crownEdgeMask;

      const guardRoll = s2 * guardRimV * guardRimStrength * upperCrownMask;

      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const surfaceNormalDisp = guardRoll + ripple;
      const tangentOffset = -guardRoll * 0.18;

      let finalX = px;
      let finalY = spineY + liftCupY + normY * surfaceNormalDisp + tanY * tangentOffset;
      let finalZ = spineZ + radialCupZ + normZ * surfaceNormalDisp + tanZ * tangentOffset;

      const spiralTwist =
        (twistOffset + rosetteLobe * 0.12) *
        vEff *
        lerp(0.86, 0.44, openBlend) *
        (0.48 + 0.52 * innerHeart);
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

      // === Dynamic Pure Deep Rich Golden-Yellow (山吹色) Vertex Color ===
      let r = pal.midR;
      let g = pal.midG;
      let b = pal.midB;

      r = lerp(r, pal.innerR, innerWeight);
      g = lerp(g, pal.innerG, innerWeight);
      b = lerp(b, pal.innerB, innerWeight);

      r = lerp(r, pal.outerR, outerWeight);
      g = lerp(g, pal.outerG, outerWeight);
      b = lerp(b, pal.outerB, outerWeight);

      // Deep honey-gold multi-bounce warmth glowing from the throat of the cup!
      const clawGlow = Math.exp(-Math.pow(vEff / 0.46, 1.5)) * lerp(0.78, 0.22, outerWeight);
      r = lerp(r, pal.clawR, clawGlow);
      g = lerp(g, pal.clawG, clawGlow);
      b = lerp(b, pal.clawB, clawGlow);

      // Authentic warm coral-apricot kiss on the tips of outermost bud petals (fades as bloom opens)
      if (pal.budFlush > 0.01) {
        const budTipMask =
          smoothstep(0.65, 0.99, v) * smoothstep(0.62, 0.98, t) * (1 - absS * 0.35) * pal.budFlush;
        r = lerp(r, 0.96, budTipMask * 0.48);
        g = lerp(g, 0.46, budTipMask * 0.48);
        b = lerp(b, 0.18, budTipMask * 0.48);
      }

      // Faint chartreuse-green touch at the very base of outermost guard petals
      const guardBase = outerGuardClaw * Math.exp(-Math.pow(vEff / 0.22, 1.85));
      r = lerp(r, 0.78, guardBase * 0.32);
      g = lerp(g, 0.84, guardBase * 0.32);
      b = lerp(b, 0.32, guardBase * 0.32);

      // Rich amber-yamabuki crevice shading (keeps shadowed golden folds glowing warm honey-gold!)
      const rimRibbon = smoothstep(0.72, 0.99, v) * (0.72 + 0.28 * (1 - absS * 0.4));
      const creviceOcclusion = lerp(0.56, 1.0, smoothstep(0.06, 0.8, vEff));
      const tierShade = lerp(0.82, 0.95, t);
      const shadeMul = lerp(creviceOcclusion * tierShade, 1.0, rimRibbon * 0.88);

      // Preserve red channel strongly in crevices so yellow shadows shift warmly toward rich yamabuki-amber!
      r *= lerp(shadeMul, 1.0, 0.62);
      g *= lerp(shadeMul, 1.0, 0.12);
      b *= lerp(shadeMul, 1.0, 0.0);

      // Sunlit golden rim catchlight tracing each rounded cup petal lip (restrained so rim stays rich yellow!)
      const rimStrength = rimRibbon * lerp(0.2, 0.34, t);
      r = lerp(r, pal.rimR, rimStrength);
      g = lerp(g, pal.rimG, rimStrength);
      b = lerp(b, pal.rimB, rimStrength);

      r += toneJitter * 0.4;
      g += toneJitter * 0.75;
      b += toneJitter * 0.65;

      _tmpColor.setRGB(clamp01(r), clamp01(g), clamp01(b), THREE.SRGBColorSpace);
      colArr[idx] = _tmpColor.r;
      colArr[idx + 1] = _tmpColor.g;
      colArr[idx + 2] = _tmpColor.b;
    }
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
}

function getGrahamReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.76),
    new THREE.Vector2(0.09, -0.57),
    new THREE.Vector2(0.15, -0.43),
    new THREE.Vector2(0.262, -0.27),
    new THREE.Vector2(0.326, -0.145),
    new THREE.Vector2(0.305, -0.052),
    new THREE.Vector2(0.225, -0.005),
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

  const length = 1.02 * lengthScale;
  const maxHalfW = 0.142 * widthScale;

  const baseTilt = lerp(0.34, 2.04, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.15, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.94) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.17;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.04 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.32, 0.328, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.2, bloom);
    const spineY =
      lerp(-0.16, -0.135, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.82) -
      Math.pow(v, 2.3) * lerp(0.0, 0.26, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.019 * (1 - v * 0.6);
      const cup = -s * s * 0.035 * (1 - v * 0.45);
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

function createGrahamLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 18;
  const segsV = 40;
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
    const tipSharp = 1 - Math.pow(smoothstep(0.74, 1.0, v), 1.9) * 0.14;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.88, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.74 ? Math.pow(frac / 0.74, 0.9) : (1 - frac) / 0.26;
    const serration = 1 + (saw - 0.35) * 0.1 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.72) * length * 0.19 + Math.sin(v * Math.PI) * length * 0.04;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.34;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.038 * Math.sin(v * Math.PI);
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

function createGrahamCompoundLeaf(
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

  const rachisLen = (leafletCount === 5 ? 1.54 : 1.04) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.14 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.12 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.023 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createGrahamLeafletGeometry(0.27 * scale, 0.08 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.025 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createGrahamLeafletGeometry(0.95 * scale, 0.62 * scale, seed + 1);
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
      const lGeo = createGrahamLeafletGeometry(
        0.74 * scale * latScale,
        0.5 * scale * latScale,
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
    const cy = -Math.pow(v, 2.02) * 0.092;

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

interface GrahamThomasMaterials {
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

function createGrahamThomasMaterials(maxAnisotropy: number): GrahamThomasMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createGrahamThomasPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createGrahamThomasLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  const BAND_COUNT = 5;
  const petalBands: THREE.MeshPhysicalMaterial[] = [];
  // Deep yamabuki-amber inner glow radiating outward to rich buttercup-gold sheen!
  const innerEmissive = new THREE.Color('#c86800');
  const midEmissive = new THREE.Color('#d48400');
  const outerEmissive = new THREE.Color('#c89208');
  const innerSheen = new THREE.Color('#f5a200');
  const outerSheen = new THREE.Color('#ffca24');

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
      bumpScale: lerp(0.016, 0.012, bt),
      roughnessMap: petalTextures.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: emColor,
      emissiveIntensity: lerp(0.115, 0.016, Math.pow(bt, 0.82)),
      sheen: lerp(0.42, 0.28, bt),
      sheenColor: shColor,
      sheenRoughness: lerp(0.56, 0.66, bt),
      clearcoat: 0.02,
      clearcoatRoughness: 0.6,
      side: THREE.DoubleSide,
    });
    petalBands.push(mat);
    materials.push(mat);
  }

  // Fresh bright spring-green smooth foliage (明るい浅緑・滑らかな質感)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eef6ce'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.46,
    specularIntensity: 0.28,
    specularColor: new THREE.Color('#e8f2be'),
    reflectivity: 0.24,
    sheen: 0.16,
    sheenColor: new THREE.Color('#8ab846'),
    sheenRoughness: 0.72,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ecf6d2'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.06,
    clearcoatRoughness: 0.56,
    reflectivity: 0.22,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eaf6ce'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.03,
    reflectivity: 0.18,
    sheen: 0.22,
    sheenColor: new THREE.Color('#d8ebb8'),
    sheenRoughness: 0.78,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#7a4b34'),
    roughness: 0.48,
    metalness: 0.01,
    clearcoat: 0.18,
    clearcoatRoughness: 0.42,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e69412'),
    emissive: new THREE.Color('#662e02'),
    emissiveIntensity: 0.36,
    roughness: 0.52,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#823802'),
    emissiveIntensity: 0.52,
    roughness: 0.7,
    metalness: 0.0,
    sheen: 0.62,
    sheenColor: new THREE.Color('#ffaa1e'),
    sheenRoughness: 0.48,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ecd27c'),
    emissive: new THREE.Color('#422404'),
    emissiveIntensity: 0.22,
    roughness: 0.5,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e88a14'),
    emissive: new THREE.Color('#6a2c00'),
    emissiveIntensity: 0.4,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d89a22'),
    emissive: new THREE.Color('#5a3204'),
    emissiveIntensity: 0.36,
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

interface GrahamHeadLod {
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

function buildGrahamThomasFlowerHead(mats: GrahamThomasMaterials, lod: GrahamHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'GrahamThomasFlowerHead';

  const BAND_COUNT = mats.petalBands.length;
  const rng = mulberry32(1983); // Year of David Austin 'Graham Thomas' introduction!
  const petals: GrahamPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < petalCount; i++) {
    const t = i / (petalCount - 1);
    const angle = i * GOLDEN_ANGLE;
    const notchStrength = (0.014 + rng() * 0.022) * (t > 0.22 ? 1.0 : 0.45);
    const geo = createGrahamPetalGeometry(notchStrength, segsU, segsV);
    geometries.push(geo);

    const bandIdx = Math.min(BAND_COUNT - 1, Math.floor(t * BAND_COUNT));
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `GrahamThomasPetal_${i}`;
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
      heightScale: 0.9 + rng() * 0.18,
      cupDepthScale: 0.91 + rng() * 0.18,
      twistOffset: 0.16 * (1 - t) + 0.015 + (rng() - 0.5) * 0.048,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 2.2 + rng() * 1.6,
      ruffleAmp: 0.0075 + rng() * 0.0095,
      tiltJitter: (rng() - 0.5) * 0.068,
      radialJitter: (rng() - 0.5) * 0.0055,
      notchStrength,
      asymBias: (rng() - 0.5) * 0.55,
      quarterPhase: 0.55 + (rng() - 0.5) * 0.2,
      toneJitter: (((i * 41) % 11) / 10 - 0.5) * 0.052,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getGrahamReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.26, 0.195, 0.088, lod.lowPolyStamen ? 14 : 26);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, 0.012, 0);
  flowerHead.add(discMesh);

  // Warm amber-gold stamen boss peeking softly when fully opened (bloom > 0.72)
  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.14,
      ringFrac: frac,
      height: lerp(0.14, 0.22, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.82 + rng() * 0.28,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0034,
    0.0056,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0125, 0)
    : new THREE.CapsuleGeometry(0.011, 0.0135, 5, 8);
  antherGeo.scale(1.12, 0.85, 0.95);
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
      lerp(0.94, 1.0, s),
      lerp(0.46, 0.66, s),
      lerp(0.04, 0.14, s),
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
      radius: Math.sqrt(f) * 0.036,
      height: lerp(0.13, 0.18, rng()),
      lean: Math.sqrt(f) * 0.12 + (rng() - 0.5) * 0.04,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0038,
    0.0054,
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
    const angle = (i / 5) * Math.PI * 2 + 0.45;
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
    const heightScale = lerp(0.5, 0.92, smoothstep(0.66, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.66;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.015, lerp(0.026, 0.056, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

      const lean =
        lerp(0.03, lerp(0.08, 0.26, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.02, innerBound - 0.02);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.45, 0.95, smoothstep(0.68, 0.98, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.5, 0.88, smoothstep(0.66, 1.0, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const by = 0.055;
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
      dummyScale.setScalar(lerp(0.5, 0.9, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    const pal = sampleGrahamPalette(b, _paletteScratch);

    shellBuffer.setMode(b < 0.72 ? 'cylindrical' : 'spherical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateGrahamPetalGeometryAndColor(p, b, pal);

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
          0.0046,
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

export function createGrahamThomasPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createGrahamThomasMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildGrahamThomasFlowerHead(mats, {
        petalCount: 48,
        segsU: 11,
        segsV: 7,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 16,
        pistilCount: 6,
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
        -0.72,
        true // syncDynamicColors = true so potted blooms shift smoothly from rich gold bud/cup to soft lemon-cream!
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural David Austin 'Graham Thomas' (AUSmas, 1983 — WFRS Hall of Fame)
 * cut-flower assembly:
 * - 64 lush, broad buttercup petals forming a classic romantic deep English cup -> open rosette
 * - Pure deep rich yellow (山吹色) glowing from its amber-gold throat to creamy sunlit rims
 * - Gracefully arching flexible stem with classic slightly nodding English Rose flower poise
 * - Bright fresh mid-green smooth serrated foliage
 */
export function buildGrahamThomasRose(
  maxAnisotropy = 8,
  initialBloom = 0.64
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'GrahamThomasRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createGrahamThomasMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildGrahamThomasFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 26,
    segsV: 17,
    sepalSegsU: 8,
    sepalSegsV: 15,
    stamenCount: 38,
    pistilCount: 14,
    shellCols: 172,
    shellRows: 132,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.44, 0);
  group.add(flowerHead);

  // Classic graceful slightly nodding English Rose poise (contrasting with Queen of Sweden's vertical poise!)
  flowerHead.rotation.x = 0.24;
  flowerHead.rotation.z = -0.07;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(flowerHead.matrix);

  // === Gracefully Arching Flexible Shrub-Climber Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.08, -1.24, receptacleJoin.z - 0.09),
    new THREE.Vector3(-0.08, -2.35, 0.05),
    new THREE.Vector3(-0.24, -3.55, 0.14),
    new THREE.Vector3(-0.32, -4.48, 0.18),
  ]);
  const stemRadius = 0.072;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#acc484', roughness: 0.84 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Moderate Hooked Prickles ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.2, angle: 0.65, scale: 0.84 },
    { t: 0.34, angle: 2.75, scale: 0.92 },
    { t: 0.48, angle: -1.1, scale: 0.96 },
    { t: 0.62, angle: 1.5, scale: 0.94 },
    { t: 0.76, angle: 3.45, scale: 0.98 },
    { t: 0.88, angle: -0.35, scale: 0.88 },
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

  // === Fresh Bright Mid-Green Compound Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.24, azimuth: 1.15, pitch: -0.2, scale: 0.94, leaflets: 3, seed: 19831 },
    { t: 0.47, azimuth: 2.95, pitch: -0.18, scale: 1.08, leaflets: 5, seed: 19832 },
    { t: 0.71, azimuth: -1.25, pitch: -0.16, scale: 1.0, leaflets: 5, seed: 19833 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createGrahamCompoundLeaf(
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
