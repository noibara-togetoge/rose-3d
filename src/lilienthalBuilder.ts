import * as THREE from 'three';
import {
  createLilienthalLeafTextures,
  createLilienthalPetalTextures,
} from './lilienthalTextures';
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

interface LilienthalPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (deep wisteria-violet spiral heart) -> 1 (outer pointed mauve guard petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  tipPointiness: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleFreq: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
  asymBias: number;
  quarterPhase: number;
  toneJitter: number;
  mauveShift: number;
  budBlushSeed: number;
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
const PETAL_COUNT = 78; // Lush ultra-double wavy rosette (matches Rose-no-Ie reference photos!)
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
 * Rim-aligned petal coordinate mapping for Rosa Orientis Progressio 'Lilienthal' (リリエンタール):
 * Traces the entire upper margin smoothly across all `segsU` segments (zero faceted corners!)
 * while sculpting Lilienthal's signature dual identity:
 * - Outer & mid petals in early/half bloom: crisp triangular 剣弁 apex (`pointedCusp`) that
 *   forms unmistakable star points when the shoulders roll back.
 * - Full bloom rosette: inner & mid petals soften into lush wavy scalloped rosette crowns,
 *   while the outermost guard petals RETAIN distinct pointed star tips peeking around the rim!
 */
function evalLilienthalPetalCoords(
  s: number,
  v: number,
  t: number,
  bloom: number,
  tipPointiness: number,
  rufflePhase: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.494));

  const semiEnvelope = smoothstep(0.14, 0.48, bloom) * (1 - smoothstep(0.62, 0.94, bloom));
  const rosettePhase = smoothstep(0.56, 0.96, bloom);
  const outerGuard = smoothstep(0.68, 0.94, t);
  const starFactor = smoothstep(0.24, 0.84, t);

  // Sharp triangular cusp on semi-pointed petals; softens on inner rosette petals at full bloom
  // while staying boldly pointed on the outermost guard petals (photos 1, 2, 3, 4 & 5)!
  const cuspKeep = lerp(
    semiEnvelope * 1.15 + smoothstep(0.12, 0.42, bloom) * 0.32,
    lerp(0.14, 1.05, outerGuard),
    rosettePhase
  );
  const cuspHeight =
    Math.exp(-s2 * lerp(15.0, 8.8, outerGuard)) *
    tipPointiness *
    lerp(0.04, 0.32, starFactor) *
    cuspKeep;

  // Expressive wavy/frilled rim scallop on mid & inner rosette petals (photos 1, 2, 3, 5)
  const wavyScallop =
    (Math.sin(s * Math.PI * 3.4 + rufflePhase) * 0.036 +
      Math.cos(s * Math.PI * 5.8 - rufflePhase * 0.7) * 0.02) *
    smoothstep(0.24, 0.94, bloom) *
    (1 - s2 * 0.62) *
    (1 - outerGuard * 0.55);

  // Fullness of rim shoulder: crisp triangular taper on star petals -> plush scalloped rosette crown
  const cosExp = lerp(lerp(0.76, 1.12, starFactor), lerp(0.46, 0.92, outerGuard), rosettePhase);
  const rimY = Math.max(
    0.15,
    0.15 + 0.85 * Math.pow(cosTerm, cosExp) + cuspHeight + wavyScallop
  );

  // Generous broad petal blade (matches wide star-petals in photo 4 & lush rosette waves in photo 3)
  const widthArc = lerp(lerp(0.68, 0.75, starFactor), lerp(0.72, 0.77, t), rosettePhase);
  const rimX = Math.sin(s * Math.PI * widthArc) / Math.sin(Math.PI * 0.74);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.17, rimX, Math.pow(v, lerp(0.64, 0.56, rosettePhase)));
  return { xNorm, vEff };
}

/** Allocates a Lilienthal petal BufferGeometry (positions, dynamic UVs, dynamic vertex colors). */
function createLilienthalPetalGeometry(segsU: number, segsV: number): THREE.BufferGeometry {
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
 * Updates both 3D morphology AND dynamic vertex coloration for one of 'Lilienthal's 78 petals
 * across bloom 0.0 -> 1.0, faithfully matching the Rose-no-Ie reference photos:
 *
 * - bloom = 0.00..0.14 (つぼみ): Plump rounded-ovoid bud (photo 5) with sage-green & muted
 *   rust-rose blush on the outer guard petals tightly cupping the closed dome.
 * - bloom = 0.34..0.58 (半剣弁八重咲き — photos 1 center, 4 top-left, 5 top-left):
 *     * Tight, deep blue-wisteria spiral heart with zero hollow gap.
 *     * Broad, wide-splayed outer petals whose shoulders roll crisply back into sharp
 *       triangular star points!
 *     * Mid petals already showing graceful undulating wavy rims.
 * - bloom = 0.78..1.00 (超多弁波状ロゼット咲き — photos 1 lower-left, 2 right, 3 center, 5 lower-right):
 *     * Plush, densely packed 78-petal flat-cushioned wavy rosette with subtle 4-to-5 lobed
 *       quartered folds filling the entire face right out to the perimeter!
 *     * Rich multi-frequency ruffled rims catching cool wisteria-lilac edge light against
 *       deep mauve-violet crevice shadows.
 *     * Outermost guard petals still retain distinct pointed star tips peeking out around
 *       the ruffled rosette rim!
 */
function updateLilienthalPetalGeometryAndColor(petal: LilienthalPetalData, bloom: number): void {
  const {
    mesh,
    t,
    angle,
    widthScale,
    heightScale,
    cupDepthScale,
    tipPointiness,
    twistOffset,
    rufflePhase,
    ruffleFreq,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    asymBias,
    quarterPhase,
    toneJitter,
    mauveShift,
    budBlushSeed,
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

  // Phase curves
  const semiPhase = smoothstep(0.0, 0.56, bloom);
  const rosettePhase = smoothstep(0.54, 0.98, bloom);
  const pointedEnvelope = smoothstep(0.16, 0.48, bloom) * (1 - smoothstep(0.62, 0.94, bloom));
  const budBlushPhase = 1 - smoothstep(0.06, 0.46, bloom);

  const innerHeart = 1 - smoothstep(0.0, 0.42, t);
  const midZone = smoothstep(0.18, 0.52, t) * (1 - smoothstep(0.72, 0.94, t));
  const outerGuard = smoothstep(0.68, 0.95, t);
  const starFactor = smoothstep(0.24, 0.84, t);
  const outerFactor = Math.pow(t, 0.96);

  // Progressive opening: outer guard opens early for the dramatic star-bud silhouette (photo 4),
  // while inner core stays tightly spiraled through mid bloom then blooms into a plush rosette!
  const outerOpen = Math.pow(bloom, 0.72);
  const midOpen = Math.pow(bloom, 0.88);
  const coreOpen = smoothstep(0.36, 1.0, bloom);
  const openBlend = lerp(
    coreOpen,
    lerp(midOpen, outerOpen, smoothstep(0.42, 0.86, t)),
    smoothstep(0.08, 0.5, t)
  );

  // Balanced, dense cushion proportions:
  // - Bud: strictly nested plump sphere (inner 0.46 -> outer 0.88) so zero inner petals poke through!
  // - Semi-pointed: compact nested inner spiral (0.50..0.78) framed by bold star guard petals (0.98..1.14)
  // - Full rosette: compact ruffled inner heart (0.43..0.68 — never crosses center to form a cage!)
  //   seamlessly transitioning to plush wavy mid tiers (0.70..0.98) & pointed guard tips (1.02..1.12).
  const budHeight = lerp(0.46, 0.88, Math.pow(t, 0.85));
  const semiHeight = lerp(0.5, 1.14, Math.pow(t, 0.82));
  const rosetteHeight = lerp(0.43, 1.1, Math.pow(t, 0.64));
  const height =
    lerp(lerp(budHeight, semiHeight, semiPhase), rosetteHeight, rosettePhase) * heightScale;

  // Broad, generous petal blades so overlapping wavy edges read lush & substantial
  const budHalfW = lerp(0.22, 0.56, Math.pow(t, 0.72));
  const semiHalfW = lerp(0.24, 0.68, Math.pow(t, 0.68));
  const rosetteHalfW = lerp(0.24, 0.68, Math.pow(t, 0.6));
  const maxHalfWidth =
    lerp(lerp(budHalfW, semiHalfW, semiPhase), rosetteHalfW, rosettePhase) * widthScale;

  // Receptacle attachment ring:
  // Cleanly nested radial progression keeps buds smooth, semi-pointed spirals tight with zero hole,
  // and full rosettes densely packed without center cage clipping!
  const budRBase = lerp(0.016, 0.248, Math.pow(t, 1.08));
  const semiRBase = lerp(0.016, 0.262, Math.pow(t, 1.1));
  const rosetteRBase = lerp(0.032, 0.312, Math.pow(t, 0.98));
  const rBase =
    lerp(lerp(budRBase, semiRBase, semiPhase), rosetteRBase, rosettePhase) + radialJitter;

  // Vertical dome nesting:
  const budYBase = lerp(0.075, -0.024, Math.pow(t, 0.88));
  const semiYBase = lerp(0.115, -0.048, Math.pow(t, 0.85));
  const rosetteYBase = lerp(0.078, -0.095, Math.pow(t, 0.82));
  const yBase = lerp(lerp(budYBase, semiYBase, semiPhase), rosetteYBase, rosettePhase);

  // Expressive 4-to-5 lobed quartered-rosette clustering at full bloom (photos 2, 3, 5)
  // plus subtle organic polygonal spiral rhythm in semi-pointed bloom (breaks concentric uniformity!)
  const semiSpiralWave =
    Math.sin(angle * 3.0 + t * 5.2) * (1 - outerGuard * 0.5) * pointedEnvelope;
  const quarterSwirl =
    Math.sin(angle * 4.0 + quarterPhase + t * 2.2) *
    (innerHeart * 0.92 + midZone * 0.52) *
    smoothstep(0.46, 0.98, bloom);
  const rosetteWaveCluster =
    Math.sin(angle * 5.0 + rufflePhase * 0.7) * (0.35 + 0.65 * midZone) * rosettePhase;

  // Spine tilt trajectory:
  const budTilt = lerp(0.03, 0.34, Math.pow(t, 1.12));
  const semiTilt =
    lerp(0.04, 0.44, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.36, 1.0, t) * lerp(0.2, 0.96, smoothstep(0.36, 1.0, t));
  const rosetteTilt =
    lerp(0.18, 0.78, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.35, 1.0, t) * lerp(0.24, 0.88, smoothstep(0.35, 1.0, t));

  const tilt =
    lerp(lerp(budTilt, semiTilt, semiPhase), rosetteTilt, rosettePhase) +
    semiSpiralWave * 0.075 +
    quarterSwirl * 0.16 +
    rosetteWaveCluster * 0.095 +
    tiltJitter * lerp(0.18, 1.15, bloom);

  // Spine curvature:
  // - Bud: inner petals tuck deeper than outer shells so outer petals smoothly wrap a clean sphere!
  // - Semi-pointed: tight upright spiral heart + crisp outward flare on star guard petals
  // - Full rosette: gentle upright-cupped inner ruffled cushion (0.44 -> 0.14, never crosses center!)
  const budBelly = lerp(0.24, 0.32, outerFactor);
  const semiBelly = lerp(0.22, 0.14, outerFactor);
  const rosetteBelly = lerp(0.24, 0.15, outerFactor);
  const bellyBulgeAngle = lerp(lerp(budBelly, semiBelly, semiPhase), rosetteBelly, rosettePhase);

  const budUpperCup = lerp(1.18, 0.94, outerFactor);
  const semiUpperCup = lerp(0.68, 0.18, outerFactor);
  const rosetteUpperCup = lerp(0.44, 0.14, outerFactor);
  const upperInwardCup =
    lerp(lerp(budUpperCup, semiUpperCup, semiPhase), rosetteUpperCup, rosettePhase) *
    cupDepthScale;

  const semiLipCurl = lerp(0.05, 0.68, Math.pow(t, 1.02)) * lerp(0.04, 1.0, semiPhase);
  const rosetteLipCurl = lerp(0.1, 0.48, Math.pow(t, 1.12));
  const baseLipCurl = lerp(semiLipCurl, rosetteLipCurl, rosettePhase);

  // Transverse wrapping radius
  const budCupRadius = lerp(0.12, 0.56, Math.pow(t, 0.94));
  const semiCupRadius = lerp(0.13, 0.88, Math.pow(t, 0.94));
  const rosetteCupRadius = lerp(0.15, 1.04, Math.pow(t, 0.88));
  const baseCupRadius =
    lerp(lerp(budCupRadius, semiCupRadius, semiPhase), rosetteCupRadius, rosettePhase) *
    cupDepthScale;

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.44, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.08, 0.92, vv), 1.06);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.56, 1.0, vv), 1.44);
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

  const maxWrapAngle = lerp(1.36, 0.56, openBlend * outerFactor);
  // Crisp spiral vortex in inner heart (photos 1 & 4) softening into organic quartered rosette swirl
  const spiralTwist =
    twistOffset *
      lerp(1.05, 0.36, outerFactor) *
      lerp(0.65, lerp(1.18, 0.82, rosettePhase), semiPhase) +
    quarterSwirl * 0.24;

  // Signature Lilienthal wavy ruffled margins (波状弁):
  // Already graceful on mid petals in half-bloom (photos 1 & 4), becoming richly frilled & wavy
  // across the inner/mid rosette in full bloom (photos 2, 3, 5) — breaks concentric circle uniformity!
  const ruffleEnvelope =
    lerp(0.02, 0.95, smoothstep(0.18, 0.54, bloom)) + rosettePhase * 1.45;
  const ruffleZoneScale = lerp(0.82, 1.24, midZone) * (1 - outerGuard * 0.42);
  const ruffleStrength = ruffleAmp * ruffleEnvelope * ruffleZoneScale;

  // Dramatic star-point rolled shoulders (半剣弁の鋭い反り返り):
  // Strong on mid & outer petals in semi-pointed phase (photos 1 & 4),
  // and retained crisply on outermost guard petals in full rosette (photos 2, 3 & 5)!
  const starRollKeep = lerp(
    pointedEnvelope * lerp(0.36, 1.18, starFactor),
    lerp(0.08, 0.88, outerGuard),
    rosettePhase
  );
  const shoulderRollAmp = lerp(0.03, 0.25, Math.pow(t, 0.82)) * starRollKeep * height;

  // Dynamic color parameters for this petal
  const heartDepthWeight = 1 - smoothstep(0.04, 0.52, t);
  const midColorWeight = smoothstep(0.16, 0.56, t) * (1 - smoothstep(0.76, 0.96, t));
  const outerTintWeight = smoothstep(0.64, 1.0, t);

  // Bud blush intensity on outermost guard petals (matches photo 5's greenish & dusky-rose buds!)
  const localBudBlush =
    budBlushPhase *
    smoothstep(0.64, 0.94, t) *
    (0.72 + 0.28 * Math.sin(budBlushSeed * 6.283));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const s2 = s * s;

      const { xNorm, vEff } = evalLilienthalPetalCoords(
        s,
        v,
        t,
        bloom,
        tipPointiness,
        rufflePhase
      );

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

      const cupRadius = baseCupRadius + vEff * lerp(0.06, 0.32, openBlend);
      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.84 + 0.16 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.1, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = lerp(
        Math.sin(thetaWrap) * cupRadius,
        arc,
        openBlend * outerFactor * lerp(0.32, 0.44, rosettePhase)
      );

      const cupVertFade = smoothstep(0.05, 0.32, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.96, 0.36, openBlend * outerFactor) *
        cupVertFade;

      // Plump spherical bud closure at bloom = 0 (photo 5!) & tight inner spiral pinch in semi-pointed bloom
      const budDomeHug =
        Math.pow(smoothstep(0.24, 1.0, vEff), 1.05) * (1 - openBlend) * lerp(0.72, 0.56, outerFactor);
      const spiralHeartPinch =
        smoothstep(0.32, 1.0, vEff) * innerHeart * lerp(0.26, 0.08, rosettePhase);
      px *= 1 - clamp01(budDomeHug + spiralHeartPinch * (1 - budDomeHug));

      // Subtle botanical asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.055;

      // Rolled-back semi-pointed shoulders: curls flanks outward/backward so the central cusp points sharply!
      const rollMaskV = Math.pow(smoothstep(0.46, 0.98, v), 1.45);
      const shoulderRollOut = s2 * rollMaskV * shoulderRollAmp;
      // Subtle forward/upward keel on the pointed apex itself
      const apexKeel =
        Math.exp(-s2 * 10.0) *
        Math.pow(smoothstep(0.68, 1.0, v), 1.5) *
        starRollKeep *
        0.026 *
        height;

      // Multi-frequency organic wavy petal margins (波状弁フリル)
      const edgeMask = Math.pow(v, 1.45) * smoothstep(0.24, 0.84, vEff);
      const ripple =
        (Math.sin(s * ruffleFreq + rufflePhase + vEff * 2.1) * 0.68 +
          Math.sin(s * ruffleFreq * 1.95 - rufflePhase * 1.2 + vEff * 2.8) * 0.38 +
          Math.cos(s * ruffleFreq * 2.8 + rufflePhase * 0.6) * 0.18 * rosettePhase) *
        ruffleStrength *
        edgeMask;

      const normalDisp = cupDepth + shoulderRollOut + ripple;
      const tangentDisp = apexKeel - shoulderRollOut * 0.22;

      let finalX = px * (1 - s2 * rollMaskV * starRollKeep * 0.08);
      let finalY = spineY + normY * normalDisp + tanY * tangentDisp;
      let finalZ = spineZ + normZ * normalDisp + tanZ * tangentDisp;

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

      // === Dynamic Per-Vertex Wisteria-Mauve Color & Sculptural Crevice Shading ===
      const rimRibbon = smoothstep(0.68, 0.99, v) * (0.72 + 0.28 * (1 - absS * 0.32));
      const clawDepth = Math.exp(-Math.pow(vEff / 0.44, 1.45));

      // Base multiplier (kept moderate so textures never clip to white!)
      let r = lerp(0.92, 0.99, outerTintWeight);
      let g = lerp(0.89, 0.97, outerTintWeight);
      let b = lerp(0.96, 1.0, outerTintWeight);

      // Deep cool blue-wisteria heart (photos 1, 4 & 5: rich dark lavender-purple spiral eye!)
      const coreStrength = heartDepthWeight * (1 - rimRibbon * 0.28);
      r = lerp(r, 0.56, coreStrength * 0.78);
      g = lerp(g, 0.43, coreStrength * 0.84);
      b = lerp(b, 0.75, coreStrength * 0.6);

      // Soft muted mauve richness in middle wavy rosette folds
      r = lerp(r, 0.89, midColorWeight * 0.32);
      g = lerp(g, 0.81, midColorWeight * 0.38);
      b = lerp(b, 0.95, midColorWeight * 0.24);

      // Deep cool-violet crevice ambient occlusion between the 78 densely packed petals!
      // Preserves blue-violet saturation in shadows (never muddy gray, never washed out!)
      const creviceOcclusion = lerp(0.46, 1.0, smoothstep(0.06, 0.8, vEff));
      const innerCreviceBoost = lerp(0.7, 0.92, t);
      const shadeMul = lerp(creviceOcclusion * innerCreviceBoost, 1.0, rimRibbon * 0.82);
      r *= lerp(shadeMul, 1.0, 0.2);
      g *= lerp(shadeMul, 1.0, 0.03);
      b *= lerp(shadeMul, 1.0, 0.36);

      // Extra velvety throat depth near claw of inner & mid petals
      const throatMix = clawDepth * lerp(0.72, 0.24, t);
      r = lerp(r, 0.46, throatMix * 0.62);
      g = lerp(g, 0.34, throatMix * 0.7);
      b = lerp(b, 0.62, throatMix * 0.48);

      // Crisp cool-lilac / pale-mauve translucent petal rim highlight so every wavy fold pops!
      const rimStrength = rimRibbon * lerp(0.28, 0.34, t);
      r = lerp(r, 0.99, rimStrength);
      g = lerp(g, 0.93, rimStrength);
      b = lerp(b, 1.0, rimStrength);

      // Authentic bud outer-petal blush (photo 5: pale celadon-green base + dusky antique-rose tips!)
      if (localBudBlush > 0.01) {
        const greenZone = (1 - smoothstep(0.18, 0.78, vEff)) * localBudBlush;
        const rustRoseZone =
          smoothstep(0.28, 0.95, vEff) *
          (0.5 + 0.5 * Math.sin(s * 2.2 + budBlushSeed * 4.0) * 0.5 + 0.28) *
          localBudBlush;
        r = lerp(r, 0.7, greenZone * 0.78);
        g = lerp(g, 0.8, greenZone * 0.72);
        b = lerp(b, 0.54, greenZone * 0.82);

        r = lerp(r, 0.74, rustRoseZone * 0.66);
        g = lerp(g, 0.48, rustRoseZone * 0.7);
        b = lerp(b, 0.5, rustRoseZone * 0.72);
      }

      // Subtle organic petal-to-petal tone & cool/mauve shift
      r += toneJitter * 0.45 + mauveShift * 0.35;
      g += toneJitter * 0.52 - mauveShift * 0.22;
      b += toneJitter * 0.42 - mauveShift * 0.12;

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

function getLilienthalReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.064, -0.74),
    new THREE.Vector2(0.086, -0.56),
    new THREE.Vector2(0.145, -0.42),
    new THREE.Vector2(0.248, -0.27),
    new THREE.Vector2(0.312, -0.14),
    new THREE.Vector2(0.292, -0.052),
    new THREE.Vector2(0.218, -0.005),
    new THREE.Vector2(0.08, 0.004),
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

  // Plump, broad-based sepals cupping the spherical bud and flaring cleanly outward (photo 5!)
  const length = 1.16 * lengthScale;
  const maxHalfW = 0.155 * widthScale;

  const baseTilt = lerp(0.32, 2.08, Math.pow(bloom, 0.68));
  const extraCurl = lerp(0.18, 1.24, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.94) * (0.6 + 0.52 * Math.sin(Math.pow(v, 0.7) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.18;
    const halfW =
      maxHalfW *
      (lerp(0.5, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.042 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.305, 0.315, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.21, bloom);
    const spineY =
      lerp(-0.155, -0.13, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.28, bloom) +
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

  const rachisLen = (leafletCount === 5 ? 1.48 : 1.0) * scale;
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

  const termGeo = createSerratedLeafletGeometry(0.92 * scale, 0.58 * scale, seed + 1);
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
        0.7 * scale * latScale,
        0.46 * scale * latScale,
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

interface LilienthalMaterials {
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

function createLilienthalMaterials(maxAnisotropy: number): LilienthalMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const innerTex = createLilienthalPetalTextures(maxAnisotropy, {
    whorlFactor: 0.06,
    seedOffset: 0,
  });
  const midTex = createLilienthalPetalTextures(maxAnisotropy, {
    whorlFactor: 0.48,
    seedOffset: 31,
  });
  const outerTex = createLilienthalPetalTextures(maxAnisotropy, {
    whorlFactor: 0.92,
    seedOffset: 67,
  });
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createLilienthalLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

  // Authentic velvety-satin wisteria-mauve petals with restrained emissive so deep crevice shadows
  // carve out every ruffled fold (matching the rich cool-wisteria depth in the reference photos!)
  const petalBands: THREE.MeshPhysicalMaterial[] = [
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: innerTex.map,
      bumpMap: innerTex.bumpMap,
      bumpScale: 0.015,
      roughnessMap: innerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#4a2d68'),
      emissiveIntensity: 0.045,
      sheen: 0.56,
      sheenColor: new THREE.Color('#d9c2eb'),
      sheenRoughness: 0.56,
      clearcoat: 0.03,
      clearcoatRoughness: 0.58,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: midTex.map,
      bumpMap: midTex.bumpMap,
      bumpScale: 0.015,
      roughnessMap: midTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#5a3e78'),
      emissiveIntensity: 0.028,
      sheen: 0.52,
      sheenColor: new THREE.Color('#e2d0f0'),
      sheenRoughness: 0.58,
      clearcoat: 0.03,
      clearcoatRoughness: 0.6,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: outerTex.map,
      bumpMap: outerTex.bumpMap,
      bumpScale: 0.014,
      roughnessMap: outerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#685082'),
      emissiveIntensity: 0.016,
      sheen: 0.48,
      sheenColor: new THREE.Color('#e8daf2'),
      sheenRoughness: 0.6,
      clearcoat: 0.025,
      clearcoatRoughness: 0.62,
      side: THREE.DoubleSide,
    }),
  ];
  materials.push(...petalBands);

  // Healthy dark-emerald semi-glossy leaves (photos 4 & 5)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dde8d4'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.2,
    clearcoatRoughness: 0.44,
    specularIntensity: 0.34,
    specularColor: new THREE.Color('#d8e6c8'),
    reflectivity: 0.28,
    sheen: 0.14,
    sheenColor: new THREE.Color('#4f783b'),
    sheenRoughness: 0.72,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dce9d0'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.09,
    clearcoatRoughness: 0.52,
    reflectivity: 0.24,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d8e6cc'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    reflectivity: 0.16,
    sheen: 0.25,
    sheenColor: new THREE.Color('#c8d8c2'),
    sheenRoughness: 0.8,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6e3a42'),
    roughness: 0.42,
    metalness: 0.02,
    clearcoat: 0.24,
    clearcoatRoughness: 0.36,
  });
  materials.push(thornMaterial);

  // Subtle muted amber-gold stamens tucked deep inside the fully opened rosette (photo 5)
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#b88c38'),
    emissive: new THREE.Color('#2c1c06'),
    emissiveIntensity: 0.16,
    roughness: 0.56,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#342208'),
    emissiveIntensity: 0.22,
    roughness: 0.8,
    metalness: 0.0,
    sheen: 0.55,
    sheenColor: new THREE.Color('#d8b868'),
    sheenRoughness: 0.55,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#b6a874'),
    emissive: new THREE.Color('#221c0a'),
    emissiveIntensity: 0.12,
    roughness: 0.56,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#c4a454'),
    emissive: new THREE.Color('#2c2008'),
    emissiveIntensity: 0.18,
    roughness: 0.48,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  // Dark muted plum-olive disc so even deep inside tight folds no bright yellow spot peeks out!
  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#5a4654'),
    emissive: new THREE.Color('#221428'),
    emissiveIntensity: 0.12,
    roughness: 0.88,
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

interface LilienthalHeadLod {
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

function buildLilienthalFlowerHead(mats: LilienthalMaterials, lod: LilienthalHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'LilienthalFlowerHead';

  const rng = mulberry32(20240901);
  const petals: LilienthalPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const geo = createLilienthalPetalGeometry(segsU, segsV);
    geometries.push(geo);

    const bandIdx = t < 0.34 ? 0 : t < 0.7 ? 1 : 2;
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `LilienthalPetal_${i}`;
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
      heightScale: 0.95 + rng() * 0.1,
      cupDepthScale: 0.92 + rng() * 0.16,
      tipPointiness: 0.86 + t * 0.34 + rng() * 0.18,
      twistOffset: 0.24 * (1 - t * 0.72) + (rng() - 0.5) * 0.05,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 3.5 + rng() * 2.4,
      ruffleAmp: 0.02 + rng() * 0.02,
      tiltJitter: (rng() - 0.5) * 0.048,
      radialJitter: (rng() - 0.5) * 0.005,
      asymBias: (rng() - 0.5) * 2.0,
      quarterPhase: 0.5 + (i % 4) * 0.12 + (rng() - 0.5) * 0.25,
      toneJitter: (rng() - 0.5) * 0.085,
      mauveShift: (rng() - 0.5) * 0.065,
      budBlushSeed: rng(),
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getLilienthalReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.16, 0.12, 0.065, lod.lowPolyStamen ? 12 : 22);
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  discMesh.position.set(0, -0.005, 0);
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
      height: lerp(0.11, 0.17, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.78 + rng() * 0.26,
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
    ? new THREE.IcosahedronGeometry(0.012, 0)
    : new THREE.CapsuleGeometry(0.011, 0.013, 5, 8);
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
      lerp(0.76, 0.88, s),
      lerp(0.56, 0.7, s),
      lerp(0.18, 0.3, s),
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
      radius: Math.sqrt(f) * 0.032,
      height: lerp(0.11, 0.15, rng()),
      lean: Math.sqrt(f) * 0.1 + (rng() - 0.5) * 0.04,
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
    ? new THREE.IcosahedronGeometry(0.0085, 0)
    : new THREE.SphereGeometry(0.0085, 8, 6);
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
    const angle = (i / 5) * Math.PI * 2 + 0.22;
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
    // Only faintly peeks deep inside the fully opened rosette eye (photo 5 lower-right)
    const stamenSpread = smoothstep(0.9, 1.0, bloom);
    const heightScale = lerp(0.5, 0.8, smoothstep(0.86, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.88;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.012, lerp(0.02, 0.04, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.032;

      const lean =
        lerp(0.03, lerp(0.08, 0.2, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.018, innerBound - 0.024);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.45, 0.88, stamenSpread));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.5, 0.82, smoothstep(0.86, 1.0, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const by = 0.032;
      const lean = ps.lean * lerp(0.28, 1.0, stamenSpread);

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
      dummyScale.setScalar(lerp(0.5, 0.88, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    // Cylindrical shell for upright plump bud -> semi-pointed double;
    // Spherical shell for lush multi-tiered wavy rosette!
    shellBuffer.setMode(b > 0.68 ? 'spherical' : 'cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.007);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateLilienthalPetalGeometryAndColor(p, b);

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
          0.006,
          b < 0.68 ? 0.2 : 0.14,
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
          i < 18,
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
        0.016,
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

export function createLilienthalPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createLilienthalMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildLilienthalFlowerHead(mats, {
        segsU: 12,
        segsV: 12,
        sepalSegsU: 5,
        sepalSegsV: 10,
        stamenCount: 20,
        pistilCount: 8,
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
        -0.68
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Rosa Orientis Progressio 'Lilienthal'
 * (リリエンタール) cut-flower assembly:
 * - 78 wisteria-mauve wavy petals morphing from a plump greenish-blushed spherical bud ->
 *   formal star-pointed semi-pointed double (半剣弁八重咲き) -> lush ultra-double wavy
 *   rosette (波状弁ロゼット咲き) framed by pointed guard tips!
 * - Vigorous Type-0 deep emerald semi-glossy foliage and sturdy shrub-rose stem.
 */
export function buildLilienthalRose(maxAnisotropy = 8, initialBloom = 0.62): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'LilienthalRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createLilienthalMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildLilienthalFlowerHead(mats, {
    segsU: 22,
    segsV: 22,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 48,
    pistilCount: 16,
    shellCols: 160,
    shellRows: 128,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  // Graceful upright shrub-rose cut-flower poise
  flowerHead.rotation.x = 0.08;
  flowerHead.rotation.z = -0.035;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.68, 0).applyMatrix4(flowerHead.matrix);

  // === Supple Vigorous Shrub-Rose Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.03, -1.24, receptacleJoin.z - 0.02),
    new THREE.Vector3(-0.07, -2.32, 0.05),
    new THREE.Vector3(-0.18, -3.5, 0.11),
    new THREE.Vector3(-0.23, -4.38, 0.13),
  ]);
  const stemRadius = 0.066;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#98ac7c', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Standard Rose Thorns (トゲの量: 普通) ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.18, angle: 0.5, scale: 0.9 },
    { t: 0.31, angle: 2.7, scale: 0.96 },
    { t: 0.44, angle: -1.15, scale: 1.0 },
    { t: 0.58, angle: 1.45, scale: 0.98 },
    { t: 0.72, angle: 3.55, scale: 1.02 },
    { t: 0.84, angle: -0.25, scale: 0.94 },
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

  // === Vigorous Type-0 Compound Leaves ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.23, azimuth: 1.04, pitch: -0.22, scale: 0.92, leaflets: 3, seed: 9301 },
    { t: 0.47, azimuth: 2.9, pitch: -0.2, scale: 1.05, leaflets: 5, seed: 9402 },
    { t: 0.71, azimuth: -1.28, pitch: -0.18, scale: 0.98, leaflets: 5, seed: 9503 },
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
