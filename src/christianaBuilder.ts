import * as THREE from 'three';
import { createChristianaLeafTextures, createChristianaPetalTextures } from './christianaTextures';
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

interface ChristianaPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (innermost pink heart) -> 1 (outermost white guard petal)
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
const PETAL_COUNT = 76;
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
 * Smooth rim-aligned obovate petal mapping (丸弁):
 * Maps (s in [-1, 1], v in [0, 1]) smoothly onto a plump, semicircular-crowned rose petal
 * so the top row (v = 1) traces the entire upper rounded silhouette across all `segsU`
 * segments with zero polygonal faceting or apex pinch.
 */
function evalObovateCoords(s: number, v: number, notchStrength: number): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.492));
  // Subtle natural central heart-dimple on rounded rose petals
  const notchDip = Math.exp(-s2 * 16.0) * notchStrength;
  const rimY = Math.max(0.14, 0.14 + 0.86 * Math.pow(cosTerm, 0.74) - notchDip);
  const rimX = Math.sin(s * Math.PI * 0.76);

  // Strictly monotonic in v from claw (0) to rounded rim (rimY)
  const vEff = v * rimY;
  // Smoothly widens from narrow claw (0.18) to plump rounded shoulder (1.0 at |s|~0.66)
  const xNorm = lerp(s * 0.18, rimX, Math.pow(v, 0.72));
  return { xNorm, vEff };
}

/**
 * Creates a BufferGeometry with smooth obovate UVs and Kordes Herzogin Christiana's
 * signature sweet pastel rose-pink heart -> shell blush -> creamy porcelain-white gradient.
 */
function createChristianaPetalGeometry(
  t: number,
  petalIndex: number,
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

  // Radial color progression across 76 densely nested whorls (matching Photo 2!):
  // t = 0.00..0.52 : brimming ruffled pastel rose-pink quartered heart filling the cup mouth
  // t = 0.46..0.76 : soft shell-blush transitioning into sculpted pearl-white globe
  // t = 0.72..1.00 : luminous creamy-white outer cup & floppy flared scalloped guard wings
  const deepHeart = 1 - smoothstep(0.06, 0.48, t);
  const heartPink = 1 - smoothstep(0.14, 0.68, t);
  const midBlush = 1 - smoothstep(0.44, 0.82, t);
  const outerGuard = smoothstep(0.76, 1.0, t);
  const petalToneJitter = (((petalIndex * 41) % 11) / 10 - 0.5) * 0.068;

  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const { xNorm, vEff } = evalObovateCoords(s, v, notchStrength);
      const idx = j * cols + i;

      uvs[idx * 2] = 0.5 + xNorm * 0.48;
      uvs[idx * 2 + 1] = clamp01(vEff);

      const rimRibbon = smoothstep(0.72, 0.99, v) * (0.7 + 0.3 * (1 - absS * 0.42));
      const rimFade = smoothstep(0.56, 0.98, v) * 0.32 + Math.pow(absS, 2.2) * 0.12;
      const localDeep = clamp01(deepHeart * (1 - rimFade * 0.28));
      const localPink = clamp01(heartPink * (1 - rimFade * 0.36));
      const localBlush = clamp01(midBlush * (1 - rimFade * 0.46));

      // Warm creamy porcelain-white outer base (sculptural tone so shaded globes look like Photo 2!)
      let r = 0.958;
      let g = 0.942;
      let b = 0.934;

      // Middle shell-pink wash
      r = lerp(r, 0.968, localBlush);
      g = lerp(g, 0.79, localBlush);
      b = lerp(b, 0.835, localBlush);

      // Sweet pastel rose-pink ruffled rosette heart (clearly readable across ~60% of cup mouth!)
      r = lerp(r, 0.942, localPink * 0.9);
      g = lerp(g, 0.57, localPink * 0.9);
      b = lerp(b, 0.672, localPink * 0.9);

      // Deeper rosy crevice glow tucked inside the ruffled pink rosette folds (Photo 2!)
      r = lerp(r, 0.885, localDeep * 0.78);
      g = lerp(g, 0.415, localDeep * 0.78);
      b = lerp(b, 0.54, localDeep * 0.78);

      // Warm rosy-blush multi-bounce depth inside the heart claw
      const clawDepth = Math.exp(-Math.pow(vEff / 0.42, 1.55));
      const heartWarm = clawDepth * lerp(0.66, 0.08, smoothstep(0.0, 0.65, t));
      r = lerp(r, 0.865, heartWarm);
      g = lerp(g, 0.42, heartWarm);
      b = lerp(b, 0.51, heartWarm);

      // Subtle pale celadon-cream blush right at the claw of outermost white guard petals
      const guardBase = outerGuard * Math.exp(-Math.pow(vEff / 0.26, 1.8));
      r = lerp(r, 0.86, guardBase * 0.44);
      g = lerp(g, 0.89, guardBase * 0.44);
      b = lerp(b, 0.82, guardBase * 0.44);

      // Crisp sculptural crevice shading + pearl-silk rim catchlight so every ruffled petal
      // inside the white porcelain globe reads clearly from afar (Photo 2!)
      const creviceOcclusion = lerp(0.58, 1.0, smoothstep(0.06, 0.78, vEff));
      const innerCreviceBoost = lerp(0.84, 0.94, t);
      const shadeMul = lerp(creviceOcclusion * innerCreviceBoost, 1.0, rimRibbon * 0.88);
      r *= lerp(shadeMul, 1.0, 0.25);
      g *= lerp(shadeMul, 1.0, 0.04);
      b *= lerp(shadeMul, 1.0, 0.1);

      // Keep pink rim catchlight delicately shell-pink on inner petals, crisp porcelain on outer!
      const rimStrength = rimRibbon * lerp(0.32, 0.46, t);
      r = lerp(r, 0.988, rimStrength);
      g = lerp(g, lerp(0.82, 0.975, Math.pow(t, 1.3)), rimStrength);
      b = lerp(b, lerp(0.865, 0.972, Math.pow(t, 1.3)), rimStrength);

      r += petalToneJitter * 0.65;
      g += petalToneJitter * 0.9;
      b += petalToneJitter * 0.85;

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

// Reusable spine lookup arrays (avoids per-petal allocations during bloom dragging)
const spineYBuf = new Float32Array(SPINE_SAMPLES + 1);
const spineZBuf = new Float32Array(SPINE_SAMPLES + 1);
const spinePhiBuf = new Float32Array(SPINE_SAMPLES + 1);

/**
 * Updates a Herzogin Christiana petal's parametric deep-cup / cupped-rosette geometry:
 *
 * - bloom = 0.0: Plump globular ovoid bud cradled by green sepals.
 * - bloom = 0.55: Iconic Kordes Christiana round globular deep cup (Photos 2 & 3):
 *     * Plump spherical ball of creamy-white & shell-blush deeply cupped petals.
 *     * Outermost white guard petals cradle and softly frame the globe (never flat saucer).
 *     * Sweet luminous rose-pink nested heart peeking from inside the chalice.
 * - bloom = 1.0: Lush 76-petal cupped rosette (Photo 1) with densely ruffled, gently
 *     quartered inner pink petals and a delicate apricot-orange stamen glint deep within.
 */
function updateChristianaPetalGeometry(petal: ChristianaPetalData, bloom: number): void {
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
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerHeart = 1 - smoothstep(0.0, 0.46, t);
  const midCupBand = smoothstep(0.22, 0.5, t) * (1 - smoothstep(0.76, 0.95, t));
  const guardOuter = smoothstep(0.76, 0.97, t);
  const outerFactor = Math.pow(t, 1.05);

  // Expressive 4-lobe quartered-rosette cushion inside the white porcelain globe (Photo 2!)
  const quarterLobe = Math.sin(angle * 4.0 + 0.6) * innerHeart * smoothstep(0.28, 1.0, bloom);
  // 5-petal scalloped outer white guard wings flaring organically around the round globe (Photo 2!)
  const outerScallop = Math.sin(angle * 5.0 + 0.4) * guardOuter * smoothstep(0.2, 1.0, bloom);

  const guardOpen = Math.pow(bloom, 0.78);
  const midOpen = Math.pow(bloom, 0.92);
  const coreOpen = smoothstep(0.36, 1.0, bloom);
  const openBlend = lerp(
    lerp(coreOpen, midOpen, smoothstep(0.0, 0.44, t)),
    guardOpen,
    guardOuter
  );

  // Brimming ruffled pink rosette packed right up to the mouth of the white globe (Photo 2!)
  const baseHeight = lerp(0.7, 1.08, Math.pow(t, 0.7));
  const guardHeightTrim = 1 - guardOuter * 0.03;
  const height =
    baseHeight *
    guardHeightTrim *
    heightScale *
    lerp(0.88, 1.04, bloom) *
    (1 + quarterLobe * 0.09 + outerScallop * 0.08);

  const maxHalfWidth =
    lerp(0.28, 0.66, Math.pow(t, 0.58)) * widthScale * lerp(0.92, 1.04, bloom);

  const budRBase = lerp(0.026, 0.245, Math.pow(t, 1.12));
  const openRBase = lerp(0.044, 0.312, Math.pow(t, 1.04));
  const rBase =
    lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.5, t))) + radialJitter;

  const yBase =
    lerp(0.13, -0.046, Math.pow(t, 0.86)) -
    coreOpen * innerHeart * 0.026 -
    guardOuter * bloom * 0.028;

  // === Spine Curvature (Plump Pearl-White Globe + Loose Wavy Guard Wings, Photo 2!) ===
  const budTilt = lerp(0.09, 0.42, Math.pow(t, 1.12));
  const midOpenTilt = lerp(0.26, 0.98, Math.pow(t, 0.88));
  // Loose, organically scalloped outer white guard petals flaring around the plump globe!
  const guardExtraFlare = guardOuter * lerp(0.22, 0.66, guardOpen) + outerScallop * 0.16;
  const tilt =
    lerp(budTilt, midOpenTilt, openBlend) +
    guardExtraFlare +
    quarterLobe * 0.2 +
    tiltJitter * (0.52 + 0.82 * bloom);

  const bellyBulgeAngle =
    lerp(0.2, 0.4, Math.sin(t * Math.PI * 0.86)) * lerp(0.96, 0.78, openBlend);

  const cupHugPeak =
    lerp(0.76, 1.06, midCupBand) * (1 - guardOuter * lerp(0.38, 0.86, guardOpen));
  const upperInwardCup =
    cupHugPeak * lerp(1.16, 0.68, Math.pow(bloom, 1.0)) * cupDepthScale;

  const baseLipCurl =
    (guardOuter * lerp(0.22, 0.68, guardOpen) +
      midCupBand * smoothstep(0.58, 1.0, bloom) * 0.18) *
    lerp(0.28, 1.0, bloom);

  // Deep spoon-cupping transverse radius
  const baseCupRadius =
    lerp(0.16, 0.66, Math.pow(t, 0.9)) *
    lerp(0.84, 1.15, openBlend) *
    (1 + guardOuter * 0.18 * guardOpen);

  // Pre-integrate fine 64-step spine lookup table
  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.44, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.14, 0.96, vv), 1.12);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.68, 1.0, vv), 1.7);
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

  const maxWrapAngle = lerp(1.36, 0.86, outerFactor) * lerp(1.05, 0.8, openBlend);
  const guardRimStrength = guardOuter * lerp(0.025, 0.095, guardOpen) * height;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const guardRimV = Math.pow(smoothstep(0.55, 1.0, v), 1.55);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1; // -1 .. +1
      const s2 = s * s;

      // Evaluate smooth obovate rim-aligned coordinates (zero faceting!)
      const { xNorm, vEff } = evalObovateCoords(s, v, notchStrength);

      // Interpolate spine position & tangent cleanly at vEff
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
        baseCupRadius + vEff * lerp(0.04, 0.2, guardOuter) * lerp(0.5, 1.2, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.8 + 0.2 * Math.sin(vEff * Math.PI * 0.92);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, guardOuter * 0.18 * guardOpen);

      // Deep concave bowl depth pulling sides cleanly inward around the sphere.
      // Taper cleanly near the low claw and project mostly radially (Z) rather than vertical (Y)
      // so steep lower belly angles never yank the side corners upward into sharp horns!
      const cupVertFade = smoothstep(0.06, 0.42, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.94, 0.68, guardOuter * guardOpen) *
        cupVertFade;

      // Gentle inward dome closure when bud is closed (plump ovoid bud at bloom = 0)
      const domeHug =
        smoothstep(0.4, 1.0, vEff) *
        (1 - guardOuter * lerp(0.2, 0.72, openBlend)) *
        lerp(0.36, 0.04, openBlend);
      px *= 1 - domeHug;

      // Subtle natural asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.08;

      // Soft outward wing roll along the upper crown of outer guard petals
      const upperCrownMask = smoothstep(0.32, 0.85, vEff);
      const guardRoll = s2 * guardRimV * guardRimStrength * upperCrownMask;

      // Organic silky rim undulation & lush ruffled inner rosette folds:
      // - Outer porcelain shells: gentle 2-3 lobe organic wave along the upper crown (Photo 1 & 3)
      // - Innermost pink heart: rich, delicate antique-rose rosette crinkles (Photo 1!)
      const crownEdgeMask = Math.pow(v, 1.65) * upperCrownMask * (0.3 + 0.7 * (1 - s2 * 0.45));
      const heartRuffleBoost = 1 + innerHeart * lerp(1.1, 3.6, bloom);
      const primaryWave = Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.8);
      const secondaryWave =
        Math.sin(s * (ruffleFreq * 2.15) - rufflePhase * 1.35 + vEff * 3.1) *
        lerp(0.18, 0.58, innerHeart);
      const ripple = (primaryWave + secondaryWave) * ruffleAmp * heartRuffleBoost * crownEdgeMask;

      // Delicate inward-and-outward rosette tuck on innermost pink heart petals at fuller bloom
      const innerPocketFold =
        innerHeart *
        Math.pow(v, 1.5) *
        upperCrownMask *
        Math.sin(s * Math.PI * 2.2 + rufflePhase) *
        0.032 *
        lerp(0.35, 1.0, bloom);

      // Keep transverse cup wrapping predominantly radial (+Z) with only gentle vertical lift (0.22)
      // so every petal crown forms a silky, continuous rounded arch from every viewing angle!
      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const surfaceNormalDisp = guardRoll + ripple + innerPocketFold;
      const tangentOffset = -guardRoll * 0.18;

      let finalX = px;
      let finalY = spineY + liftCupY + normY * surfaceNormalDisp + tanY * tangentOffset;
      let finalZ = spineZ + radialCupZ + normZ * surfaceNormalDisp + tanZ * tangentOffset;

      // Subtle spiral nesting twist
      const spiralTwist =
        (twistOffset + quarterLobe * 0.14) *
        vEff *
        lerp(0.85, 0.42, openBlend) *
        (0.5 + 0.5 * innerHeart);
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

function getChristianaReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.78),
    new THREE.Vector2(0.09, -0.58),
    new THREE.Vector2(0.15, -0.44),
    new THREE.Vector2(0.26, -0.28),
    new THREE.Vector2(0.325, -0.15),
    new THREE.Vector2(0.305, -0.055),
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

  const length = 1.24 * lengthScale;
  const maxHalfW = 0.145 * widthScale;

  const baseTilt = lerp(0.34, 2.08, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.18, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.94) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.18;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.045 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.322, 0.33, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.22, bloom);
    const spineY =
      lerp(-0.165, -0.138, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.82) -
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

function createSerratedLeafletGeometry(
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
  const asym = (rng() - 0.5) * 0.03;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.82) * Math.PI), 0.74);
    const tipSharp = 1 - Math.pow(smoothstep(0.74, 1.0, v), 1.9) * 0.14;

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
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.04 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.6 + seed) * width * 0.013 * toothMask;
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

  const rachisLen = (leafletCount === 5 ? 1.55 : 1.05) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.14 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.12 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.024 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createSerratedLeafletGeometry(0.28 * scale, 0.08 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.025 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createSerratedLeafletGeometry(0.96 * scale, 0.62 * scale, seed + 1);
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
        0.74 * scale * latScale,
        0.5 * scale * latScale,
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
    const radY = 0.076 * radiusFactor;
    const radZ = 0.03 * radiusFactor;
    const cx = v * 0.145;
    const cy = -Math.pow(v, 2.05) * 0.095;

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

/**
 * Generates the complete procedural Kordes 'Herzogin Christiana' (クリスティアーナ) rose assembly:
 * - 76 silky rim-aligned rounded deep-cup / cupped-rosette petals (zero polygonal faceting)
 * - Luminous gradient from sweet rose-blush heart to creamy porcelain-white outer guard petals
 * - Translucent subsurface warmth across 5 smooth material bands so cup shadows glow rosy
 * - Delicate warm tangerine-gold stamen peek nestled deep inside the full-bloom ruffled rosette
 * - Kordes glossy deep-green ADR serrated foliage & graceful curved pedicel
 */
interface ChristianaMaterials {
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

function createChristianaMaterials(maxAnisotropy: number): ChristianaMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createChristianaPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createChristianaLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  const BAND_COUNT = 5;
  const petalBands: THREE.MeshPhysicalMaterial[] = [];
  const innerEmissive = new THREE.Color('#c84c74');
  const midEmissive = new THREE.Color('#c68496');
  const outerEmissive = new THREE.Color('#b4a8a6');
  const innerSheen = new THREE.Color('#f7a4be');
  const outerSheen = new THREE.Color('#f6efec');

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
      bumpScale: lerp(0.017, 0.013, bt),
      roughnessMap: petalTextures.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: emColor,
      emissiveIntensity: lerp(0.11, 0.01, Math.pow(bt, 0.82)),
      sheen: lerp(0.4, 0.24, bt),
      sheenColor: shColor,
      sheenRoughness: lerp(0.62, 0.72, bt),
      clearcoat: 0.02,
      clearcoatRoughness: 0.64,
      side: THREE.DoubleSide,
    });
    petalBands.push(mat);
    materials.push(mat);
  }

  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#edeed6'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.22,
    specularColor: new THREE.Color('#e0e4bc'),
    reflectivity: 0.18,
    sheen: 0.18,
    sheenColor: new THREE.Color('#76923c'),
    sheenRoughness: 0.78,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8f0de'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.06,
    clearcoatRoughness: 0.6,
    reflectivity: 0.24,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2eed8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.02,
    reflectivity: 0.16,
    sheen: 0.24,
    sheenColor: new THREE.Color('#cfe0c4'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6a3b2e'),
    roughness: 0.44,
    metalness: 0.02,
    clearcoat: 0.22,
    clearcoatRoughness: 0.38,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e88424'),
    emissive: new THREE.Color('#5a2002'),
    emissiveIntensity: 0.38,
    roughness: 0.52,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#7a2c02'),
    emissiveIntensity: 0.58,
    roughness: 0.72,
    metalness: 0.0,
    sheen: 0.65,
    sheenColor: new THREE.Color('#ff9a2e'),
    sheenRoughness: 0.5,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8c88c'),
    emissive: new THREE.Color('#3b1e06'),
    emissiveIntensity: 0.22,
    roughness: 0.5,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8781a'),
    emissive: new THREE.Color('#662200'),
    emissiveIntensity: 0.44,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#cb667c'),
    emissive: new THREE.Color('#541a2a'),
    emissiveIntensity: 0.38,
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

interface ChristianaHeadLod {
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

function buildChristianaFlowerHead(mats: ChristianaMaterials, lod: ChristianaHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'ChristianaFlowerHead';

  const BAND_COUNT = mats.petalBands.length;
  const rng = mulberry32(2013);
  const petals: ChristianaPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const notchStrength = (0.015 + rng() * 0.025) * (t > 0.22 ? 1.0 : 0.45);
    const geo = createChristianaPetalGeometry(t, i, notchStrength, segsU, segsV);
    geometries.push(geo);

    const bandIdx = Math.min(BAND_COUNT - 1, Math.floor(t * BAND_COUNT));
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `ChristianaPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.9 + rng() * 0.2,
      heightScale: 0.88 + rng() * 0.22,
      cupDepthScale: 0.9 + rng() * 0.2,
      twistOffset: 0.15 * (1 - t) + 0.015 + (rng() - 0.5) * 0.052,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 2.3 + rng() * 1.7,
      ruffleAmp: 0.009 + rng() * 0.012,
      tiltJitter: (rng() - 0.5) * 0.075,
      radialJitter: (rng() - 0.5) * 0.006,
      notchStrength,
      asymBias: (rng() - 0.5) * 0.6,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getChristianaReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 18 : 32);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.265, 0.2, 0.09, lod.lowPolyStamen ? 16 : 28);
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
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.14,
      ringFrac: frac,
      height: lerp(0.14, 0.22, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.8 + rng() * 0.3,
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
    ? new THREE.IcosahedronGeometry(0.013, 0)
    : new THREE.CapsuleGeometry(0.0115, 0.014, 5, 8);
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
      lerp(0.92, 1.0, s),
      lerp(0.36, 0.56, s),
      lerp(0.04, 0.12, s),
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
      widthScale: 0.92 + rng() * 0.18,
      curlJitter: (rng() - 0.5) * 0.18,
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
    const heightScale = lerp(0.48, 0.92, smoothstep(0.62, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.62;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.014, lerp(0.024, 0.052, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

      const lean =
        lerp(0.03, lerp(0.08, 0.24, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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

      dummyScale.setScalar(sp.antherScale * lerp(0.45, 0.95, smoothstep(0.66, 0.98, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.5, 0.88, smoothstep(0.62, 1.0, bloom));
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
    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateChristianaPetalGeometry(p, b);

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

export function createChristianaPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createChristianaMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildChristianaFlowerHead(mats, {
        segsU: 11,
        segsV: 7,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 16,
        pistilCount: 6,
        shellCols: 90,
        shellRows: 70,
        lowPolyStamen: true,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.72
      );
    },
    dispose: mats.dispose,
  };
}

export function buildChristianaRose(maxAnisotropy = 8, initialBloom = 0.56): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'ChristianaRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createChristianaMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildChristianaFlowerHead(mats, {
    segsU: 28,
    segsV: 18,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 38,
    pistilCount: 14,
    shellCols: 180,
    shellRows: 140,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  flowerHead.rotation.x = 0.13;
  flowerHead.rotation.z = -0.05;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(flowerHead.matrix);

  // === Gracefully Curved Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.06, -1.24, receptacleJoin.z - 0.06),
    new THREE.Vector3(-0.06, -2.35, 0.04),
    new THREE.Vector3(-0.2, -3.55, 0.12),
    new THREE.Vector3(-0.26, -4.45, 0.15),
  ]);
  const stemRadius = 0.07;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#9ab078', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Thorns ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.18, angle: 0.65, scale: 0.82 },
    { t: 0.29, angle: 2.85, scale: 0.92 },
    { t: 0.42, angle: -1.0, scale: 1.0 },
    { t: 0.54, angle: 1.55, scale: 0.96 },
    { t: 0.66, angle: 3.55, scale: 1.04 },
    { t: 0.79, angle: -0.35, scale: 0.94 },
    { t: 0.88, angle: 2.25, scale: 0.88 },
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

  // === Lush Compound Serrated Kordes Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.24, azimuth: 1.15, pitch: -0.2, scale: 0.92, leaflets: 3, seed: 3301 },
    { t: 0.47, azimuth: 2.95, pitch: -0.18, scale: 1.08, leaflets: 5, seed: 3402 },
    { t: 0.71, azimuth: -1.25, pitch: -0.16, scale: 0.98, leaflets: 5, seed: 3503 },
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
