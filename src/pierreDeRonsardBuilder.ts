import * as THREE from 'three';
import {
  createPierreDeRonsardLeafTextures,
  createPierreDeRonsardPetalTextures,
} from './pierreDeRonsardTextures';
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

interface PierrePetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (deepest carmine-rose heart) -> 1 (outermost creamy-ivory guard petal)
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
const PETAL_COUNT = 84;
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
 * Smooth rim-aligned broad obovate petal mapping (大輪丸弁・カップ咲き):
 * Traces a lush, broad antique-rose petal crown across all `segsU` segments with a
 * subtle organic heart dimple and zero polygonal faceting.
 */
function evalObovateCoords(
  s: number,
  v: number,
  notchStrength: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.49));
  const notchDip = Math.exp(-s2 * 15.0) * notchStrength;
  const rimY = Math.max(0.14, 0.14 + 0.86 * Math.pow(cosTerm, 0.72) - notchDip);
  const rimX = Math.sin(s * Math.PI * 0.77);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.19, rimX, Math.pow(v, 0.7));
  return { xNorm, vEff };
}

/**
 * Creates BufferGeometry with smooth obovate UVs and Meilland 'Pierre de Ronsard's
 * iconic coloration:
 * - Inner heart (t = 0.00..0.40): rich, glowing antique carmine-rose / strawberry-rose pink
 * - Middle chalice (t = 0.36..0.76): lush romantic pink inside melting to soft shell-cream
 * - Outer guard shells (t = 0.74..1.00): warm creamy milk-ivory with faint celadon claw
 *   and a whisper of romantic rose-pink picotee blush along the outer rolled margin.
 */
function createPierrePetalGeometry(
  t: number,
  petalIndex: number,
  notchStrength: number,
  edgePicoteeStrength: number,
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

  // Broad, luminous warm antique-rose -> peachy shell-pink -> warm butter-cream outer guard
  // matching Photo 1 (Pierre de Ronsard reads as a warm romantic pink-and-cream peony rose
  // from afar, NOT a stark white bowl with a small center dot!)
  const coreAntiqueRose = 1 - smoothstep(0.06, 0.56, t);
  const heartWarmPink = 1 - smoothstep(0.18, 0.84, t);
  const midCreamBlush = 1 - smoothstep(0.66, 0.96, t);
  const outerGuard = smoothstep(0.82, 1.0, t);

  // Noticeable organic petal-to-petal tone rhythm so overlapping layers stay distinct from afar
  const petalToneJitter = (((petalIndex * 37) % 11) / 10 - 0.5) * 0.075;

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

      // Crisp petal-lip highlight vs deep warm rosy crevice troughs so every whorl & ruffle
      // reads unmistakably from 3 meters away (引きで見ても花弁の重なりがくっきり見える陰影!)
      const rimRibbon = smoothstep(0.72, 0.99, v) * (0.72 + 0.28 * (1 - absS * 0.4));
      const rimFade = smoothstep(0.62, 0.99, v) * 0.28 + Math.pow(absS, 2.2) * 0.1;
      const localCore = clamp01(coreAntiqueRose * (1 - rimFade * 0.28));
      const localHeart = clamp01(heartWarmPink * (1 - rimFade * 0.3));
      const localMid = clamp01(midCreamBlush * (1 - rimFade * 0.36));

      // Warm antique butter-cream outer guard base
      let r = 0.955;
      let g = 0.902;
      let b = 0.84;

      // Soft warm peachy-shell blush wrapping the outer-middle chalice (Photo 1 warmth!)
      r = lerp(r, 0.965, localMid);
      g = lerp(g, 0.775, localMid);
      b = lerp(b, 0.748, localMid);

      // Lush warm antique rose-pink filling the brimming ruffled cushion (~75% of visible face!)
      r = lerp(r, 0.935, localHeart * 0.88);
      g = lerp(g, 0.59, localHeart * 0.88);
      b = lerp(b, 0.625, localHeart * 0.88);

      // Deeper velvety warm-rose / coral-carmine shadow glow inside the swirled heart folds
      r = lerp(r, 0.86, localCore * 0.78);
      g = lerp(g, 0.405, localCore * 0.78);
      b = lerp(b, 0.485, localCore * 0.78);

      // Warm rosy-coral multi-bounce depth in the deep cup throat
      const clawDepth = Math.exp(-Math.pow(vEff / 0.45, 1.5));
      const heartClaw = clawDepth * lerp(0.7, 0.18, smoothstep(0.0, 0.78, t));
      r = lerp(r, 0.82, heartClaw);
      g = lerp(g, 0.38, heartClaw);
      b = lerp(b, 0.42, heartClaw);

      // Subtle pale celadon-cream kiss right at the claw of outermost creamy guard petals
      const guardBase = outerGuard * Math.exp(-Math.pow(vEff / 0.28, 1.75));
      r = lerp(r, 0.835, guardBase * 0.45);
      g = lerp(g, 0.87, guardBase * 0.45);
      b = lerp(b, 0.76, guardBase * 0.45);

      // Romantic rose-blush picotee kiss on the curled edge of outermost cream petals
      const outerMarginBand =
        smoothstep(0.76, 0.99, v) * (1 - absS * 0.25) * smoothstep(0.68, 0.96, t);
      const picotee = outerMarginBand * edgePicoteeStrength;
      r = lerp(r, 0.945, picotee * 0.52);
      g = lerp(g, 0.67, picotee * 0.52);
      b = lerp(b, 0.68, picotee * 0.52);

      // Strong sculptural inter-petal crevice shading (deepens lower/mid folds while keeping
      // shadows warm & rosy so distant blooms look richly layered instead of flat!)
      const creviceOcclusion = lerp(0.56, 1.0, smoothstep(0.06, 0.8, vEff));
      const innerCreviceBoost = lerp(0.84, 0.95, t);
      const shadeMul = lerp(creviceOcclusion * innerCreviceBoost, 1.0, rimRibbon * 0.9);
      r *= lerp(shadeMul, 1.0, 0.3);
      g *= lerp(shadeMul, 1.0, 0.02);
      b *= lerp(shadeMul, 1.0, 0.05);

      // Luminous petal-lip ribbon: warm shell-pink on inner/mid petals (NEVER washing them white!),
      // warming to sunlit antique cream on the outermost guard petals!
      const rimTargetR = lerp(0.985, 0.98, outerGuard);
      const rimTargetG = lerp(0.82, 0.94, Math.pow(t, 1.55));
      const rimTargetB = lerp(0.82, 0.89, Math.pow(t, 1.55));
      const rimStrength = rimRibbon * lerp(0.36, 0.46, t);
      r = lerp(r, rimTargetR, rimStrength);
      g = lerp(g, rimTargetG, rimStrength);
      b = lerp(b, rimTargetB, rimStrength);

      r += petalToneJitter * 0.65;
      g += petalToneJitter * 0.95;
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
 * Updates a Pierre de Ronsard petal's opulent antique deep-cup -> quartered-rosette geometry:
 *
 * - bloom = 0.0: Large plump ovoid antique bud with creamy ivory shells cradling a rosy tip.
 * - bloom = 0.62: Iconic Pierre de Ronsard sumptuous deep-cup chalice:
 *     * Grand creamy-ivory cupped outer petals curling softly at their lips.
 *     * Thick overlapping blush shells hugging inward around a richly folded carmine-rose heart.
 * - bloom = 1.0: Lush 84-petal large quartered rosette with deeply swirled inner rose-pink
 *     pockets and an expansive, romantic creamy bowl.
 */
function updatePierrePetalGeometry(petal: PierrePetalData, bloom: number): void {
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
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerHeart = 1 - smoothstep(0.0, 0.5, t);
  const midCupBand = smoothstep(0.22, 0.54, t) * (1 - smoothstep(0.76, 0.94, t));
  const guardOuter = smoothstep(0.74, 0.97, t);
  const outerFactor = Math.pow(t, 1.02);

  // Expressive 4-to-5 lobe antique quartered-rosette cushion inside the rose heart
  // breaks the circular "teacup" look so every bloom has rich romantic petal clusters!
  const quarterLobe =
    Math.sin(angle * 4.0 + quarterPhase) * innerHeart * smoothstep(0.24, 1.0, bloom);
  const outerScallop =
    Math.sin(angle * 5.0 + 0.7) * guardOuter * smoothstep(0.2, 1.0, bloom);

  const guardOpen = Math.pow(bloom, 0.76);
  const midOpen = Math.pow(bloom, 0.88);
  const coreOpen = smoothstep(0.32, 1.0, bloom);
  const openBlend = lerp(
    lerp(coreOpen, midOpen, smoothstep(0.0, 0.46, t)),
    guardOpen,
    guardOuter
  );

  // Brimming full antique cabbage-rose proportions:
  // Inner ruffled pink petals rise HIGH & PLUMP right to the brim of the cup (0.76..1.18)
  // rather than sinking into a hollow white bucket!
  const baseHeight = lerp(0.76, 1.18, Math.pow(t, 0.72));
  const guardHeightTrim = 1 - guardOuter * 0.03;
  const height =
    baseHeight *
    guardHeightTrim *
    heightScale *
    lerp(0.88, 1.05, bloom) *
    (1 + quarterLobe * 0.1 + outerScallop * 0.075);

  const maxHalfWidth =
    lerp(0.32, 0.76, Math.pow(t, 0.58)) * widthScale * lerp(0.92, 1.05, bloom);

  // Attachment ring on receptacle: keeps inner rosette densely packed & brimming
  const budRBase = lerp(0.026, 0.272, Math.pow(t, 1.12));
  const openRBase = lerp(0.036, 0.345, Math.pow(t, 1.05));
  const rBase =
    lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.48, t))) + radialJitter;

  const yBase =
    lerp(0.14, -0.056, Math.pow(t, 0.85)) -
    coreOpen * innerHeart * 0.032 -
    guardOuter * bloom * 0.034;

  // === Spine Curvature (Brimming Ruffled Cushion + Loose Scalloped Outer Guard Petals) ===
  const budTilt = lerp(0.09, 0.44, Math.pow(t, 1.12));
  const midOpenTilt = lerp(0.26, 1.06, Math.pow(t, 0.86));
  // Outermost guard petals flare loosely & asymmetrically in 5-lobe floral scallops (breaks round bowl!)
  const guardExtraFlare = guardOuter * lerp(0.16, 0.56, guardOpen) + outerScallop * 0.14;
  const tilt =
    lerp(budTilt, midOpenTilt, openBlend) +
    guardExtraFlare +
    quarterLobe * 0.22 +
    tiltJitter * (0.55 + 0.85 * bloom);

  // Lush lower belly fullness (cabbage-rose silhouette)
  const bellyBulgeAngle =
    lerp(0.22, 0.42, Math.sin(t * Math.PI * 0.86)) * lerp(0.96, 0.76, openBlend);

  // Deep inward chalice hug (`抱え込み`) on middle petals while outer guards release gracefully
  const cupHugPeak =
    lerp(0.76, 1.04, midCupBand) * (1 - guardOuter * lerp(0.36, 0.82, guardOpen));
  const upperInwardCup =
    cupHugPeak * lerp(1.14, 0.66, Math.pow(bloom, 1.0)) * cupDepthScale;

  // Graceful wavy lip roll on outer guard shells & mid-outer petals (gives organic scalloped silhouette!)
  const baseLipCurl =
    (guardOuter * lerp(0.2, 0.64, guardOpen) +
      midCupBand * smoothstep(0.42, 1.0, bloom) * 0.24) *
    lerp(0.3, 1.0, bloom);

  // Broad, spoon-cupped transverse radius
  const baseCupRadius =
    lerp(0.18, 0.78, Math.pow(t, 0.88)) *
    lerp(0.84, 1.18, openBlend) *
    (1 + guardOuter * 0.22 * guardOpen);

  // Pre-integrate fine 64-step spine lookup table
  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.44, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.14, 0.96, vv), 1.12);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.64, 1.0, vv), 1.65);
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

  const maxWrapAngle = lerp(1.38, 0.84, outerFactor) * lerp(1.06, 0.78, openBlend);
  const guardRimStrength = guardOuter * lerp(0.032, 0.12, guardOpen) * height;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const guardRimV = Math.pow(smoothstep(0.52, 1.0, v), 1.5);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;

      const { xNorm, vEff } = evalObovateCoords(s, v, notchStrength);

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
        baseCupRadius + vEff * lerp(0.05, 0.24, guardOuter) * lerp(0.5, 1.22, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.8 + 0.2 * Math.sin(vEff * Math.PI * 0.92);
      const rawTheta = (arc / Math.max(0.12, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, guardOuter * 0.22 * guardOpen);

      const cupVertFade = smoothstep(0.06, 0.42, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.95, 0.66, guardOuter * guardOpen) *
        cupVertFade;

      const domeHug =
        smoothstep(0.4, 1.0, vEff) *
        (1 - guardOuter * lerp(0.2, 0.74, openBlend)) *
        lerp(0.38, 0.04, openBlend);
      px *= 1 - domeHug;

      px += asymBias * vEff * maxHalfWidth * 0.085;

      const upperCrownMask = smoothstep(0.32, 0.85, vEff);
      const guardRoll = s2 * guardRimV * guardRimStrength * upperCrownMask;

      // Silky, liquid-smooth antique rosette edge undulation (zero harsh jaggies on inner rims)
      const crownEdgeMask = Math.pow(v, 1.65) * upperCrownMask * (0.36 + 0.64 * (1 - s2 * 0.55));
      const heartRuffleBoost = 1 + innerHeart * lerp(0.75, 2.0, bloom);
      const primaryWave = Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.45);
      const secondaryWave =
        Math.sin(s * (ruffleFreq * 1.65) - rufflePhase * 1.2 + vEff * 2.2) *
        lerp(0.12, 0.36, innerHeart);
      const ripple = (primaryWave + secondaryWave) * ruffleAmp * heartRuffleBoost * crownEdgeMask;

      const innerPocketFold =
        innerHeart *
        Math.pow(v, 1.55) *
        upperCrownMask *
        (1 - s2 * 0.45) *
        Math.sin(s * Math.PI * 1.65 + rufflePhase) *
        0.024 *
        lerp(0.35, 1.0, bloom);

      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const surfaceNormalDisp = guardRoll + ripple + innerPocketFold;
      const tangentOffset = -guardRoll * 0.18;

      let finalX = px;
      let finalY = spineY + liftCupY + normY * surfaceNormalDisp + tanY * tangentOffset;
      let finalZ = spineZ + radialCupZ + normZ * surfaceNormalDisp + tanZ * tangentOffset;

      const spiralTwist =
        (twistOffset + quarterLobe * 0.18) *
        vEff *
        lerp(0.88, 0.46, openBlend) *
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

function getPierreReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.074, -0.78),
    new THREE.Vector2(0.1, -0.58),
    new THREE.Vector2(0.175, -0.44),
    new THREE.Vector2(0.295, -0.28),
    new THREE.Vector2(0.365, -0.15),
    new THREE.Vector2(0.34, -0.055),
    new THREE.Vector2(0.255, -0.005),
    new THREE.Vector2(0.09, 0.005),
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

  const length = 1.38 * lengthScale;
  const maxHalfW = 0.16 * widthScale;

  const baseTilt = lerp(0.34, 2.14, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.22, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.94) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.2;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.048 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.36, 0.368, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.24, bloom);
    const spineY =
      lerp(-0.168, -0.14, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.82) -
      Math.pow(v, 2.3) * lerp(0.0, 0.32, bloom) +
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

  const rachisLen = (leafletCount === 5 ? 1.6 : 1.08) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.14 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.12 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.025 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createSerratedLeafletGeometry(0.28 * scale, 0.085 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.025 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createSerratedLeafletGeometry(1.0 * scale, 0.65 * scale, seed + 1);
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
        0.78 * scale * latScale,
        0.53 * scale * latScale,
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
    const radY = 0.08 * radiusFactor;
    const radZ = 0.032 * radiusFactor;
    const cx = v * 0.15;
    const cy = -Math.pow(v, 2.05) * 0.098;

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

interface PierreMaterials {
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

function createPierreMaterials(maxAnisotropy: number): PierreMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createPierreDeRonsardPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createPierreDeRonsardLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // 5 smooth material bands with restrained subsurface glow & sheen so directional shadows
  // carve deep, readable antique-rose petal folds even when viewed from afar!
  const BAND_COUNT = 5;
  const petalBands: THREE.MeshPhysicalMaterial[] = [];
  const innerEmissive = new THREE.Color('#c44666');
  const midEmissive = new THREE.Color('#cc848e');
  const outerEmissive = new THREE.Color('#b8aa98');
  const innerSheen = new THREE.Color('#f7a2b4');
  const outerSheen = new THREE.Color('#f8eedf');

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
      bumpScale: lerp(0.018, 0.014, bt),
      roughnessMap: petalTextures.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: emColor,
      emissiveIntensity: lerp(0.11, 0.012, Math.pow(bt, 0.8)),
      sheen: lerp(0.42, 0.26, bt),
      sheenColor: shColor,
      sheenRoughness: lerp(0.62, 0.72, bt),
      clearcoat: 0.02,
      clearcoatRoughness: 0.64,
      side: THREE.DoubleSide,
    });
    petalBands.push(mat);
    materials.push(mat);
  }

  // Natural satin-matte climbing-rose foliage (zero plastic clearcoat glare under strong rim light)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ececd4'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.24,
    specularColor: new THREE.Color('#dde2b8'),
    reflectivity: 0.2,
    sheen: 0.18,
    sheenColor: new THREE.Color('#728c3a'),
    sheenRoughness: 0.78,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8f0dc'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.64,
    reflectivity: 0.22,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e4efd6'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    reflectivity: 0.16,
    sheen: 0.24,
    sheenColor: new THREE.Color('#cfe0c0'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6e3a2e'),
    roughness: 0.46,
    metalness: 0.02,
    clearcoat: 0.16,
    clearcoatRoughness: 0.44,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e88a28'),
    emissive: new THREE.Color('#5a2002'),
    emissiveIntensity: 0.36,
    roughness: 0.52,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#7a2c02'),
    emissiveIntensity: 0.55,
    roughness: 0.72,
    metalness: 0.0,
    sheen: 0.62,
    sheenColor: new THREE.Color('#ffa234'),
    sheenRoughness: 0.5,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ead096'),
    emissive: new THREE.Color('#3b1e06'),
    emissiveIntensity: 0.2,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e67c1e'),
    emissive: new THREE.Color('#662200'),
    emissiveIntensity: 0.42,
    roughness: 0.46,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#c6506e'),
    emissive: new THREE.Color('#521428'),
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

interface PierreHeadLod {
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

function buildPierreFlowerHead(mats: PierreMaterials, lod: PierreHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'PierreDeRonsardFlowerHead';

  const BAND_COUNT = mats.petalBands.length;
  const rng = mulberry32(1985);
  const petals: PierrePetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const notchStrength = (0.016 + rng() * 0.028) * (t > 0.2 ? 1.0 : 0.48);
    const edgePicoteeStrength = 0.22 + rng() * 0.56;
    const geo = createPierrePetalGeometry(t, i, notchStrength, edgePicoteeStrength, segsU, segsV);
    geometries.push(geo);

    const bandIdx = Math.min(BAND_COUNT - 1, Math.floor(t * BAND_COUNT));
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `PierrePetal_${i}`;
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
      heightScale: 0.87 + rng() * 0.24,
      cupDepthScale: 0.9 + rng() * 0.2,
      twistOffset: 0.16 * (1 - t) + 0.018 + (rng() - 0.5) * 0.055,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 1.9 + rng() * 1.3,
      ruffleAmp: 0.0085 + rng() * 0.011,
      tiltJitter: (rng() - 0.5) * 0.085,
      radialJitter: (rng() - 0.5) * 0.006,
      notchStrength,
      asymBias: (rng() - 0.5) * 0.62,
      quarterPhase: 0.45 + (rng() - 0.5) * 0.25,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getPierreReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 18 : 32);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.295, 0.22, 0.095, lod.lowPolyStamen ? 16 : 28);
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
      lerp(0.38, 0.58, s),
      lerp(0.05, 0.13, s),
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
    const angle = (i / 5) * Math.PI * 2 + 0.32;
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

  const shellBuffer = new SphericalShellBuffer(-0.18, lod.shellCols, lod.shellRows, -0.45, 1.55);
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
    const heightScale = lerp(0.4, 0.74, smoothstep(0.82, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.84;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.014, lerp(0.022, 0.048, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

      const lean =
        lerp(0.03, lerp(0.07, 0.22, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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

      dummyScale.setScalar(sp.antherScale * lerp(0.45, 0.92, smoothstep(0.74, 0.98, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.48, 0.85, smoothstep(0.7, 1.0, bloom));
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
    shellBuffer.setMode('cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updatePierrePetalGeometry(p, b);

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
          0.15,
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
        0.022,
        0.5,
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

export function createPierreDeRonsardPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createPierreMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildPierreFlowerHead(mats, {
        segsU: 11,
        segsV: 7,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 14,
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

/**
 * Generates the complete procedural Meilland 'Pierre de Ronsard' (ピエール ドゥ ロンサール)
 * cut-flower rose assembly:
 * - 84 lush, broad rim-aligned deep-cup / quartered-rosette petals (large antique bloom!)
 * - Iconic warm creamy milk-ivory outer guard shells embracing a rich antique carmine-rose heart
 * - Subtle graceful nod capturing the opulent weight of a heavy cabbage-rose bloom
 * - Healthy climbing-rose foliage with natural matte-satin finish
 */
export function buildPierreDeRonsardRose(
  maxAnisotropy = 8,
  initialBloom = 0.62
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'PierreDeRonsardRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createPierreMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildPierreFlowerHead(mats, {
    segsU: 36,
    segsV: 20,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 34,
    pistilCount: 12,
    shellCols: 180,
    shellRows: 140,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  // Characteristic romantic nodding poise of heavy large Pierre de Ronsard blooms
  flowerHead.rotation.x = 0.18;
  flowerHead.rotation.z = -0.06;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(flowerHead.matrix);

  // === Sturdy Gracefully Arching Climbing-Rose Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.06, -1.24, receptacleJoin.z - 0.08),
    new THREE.Vector3(-0.07, -2.35, 0.04),
    new THREE.Vector3(-0.22, -3.55, 0.13),
    new THREE.Vector3(-0.28, -4.48, 0.16),
  ]);
  const stemRadius = 0.075;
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

  // === Sturdy Climbing-Rose Thorns ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.19, angle: 0.55, scale: 0.86 },
    { t: 0.31, angle: 2.75, scale: 0.96 },
    { t: 0.44, angle: -1.05, scale: 1.05 },
    { t: 0.56, angle: 1.5, scale: 0.98 },
    { t: 0.68, angle: 3.45, scale: 1.08 },
    { t: 0.8, angle: -0.4, scale: 0.96 },
    { t: 0.89, angle: 2.2, scale: 0.9 },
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

  // === Lush Compound Serrated Meilland Climbing Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.25, azimuth: 1.18, pitch: -0.22, scale: 0.95, leaflets: 3, seed: 8501 },
    { t: 0.48, azimuth: 2.98, pitch: -0.18, scale: 1.12, leaflets: 5, seed: 8502 },
    { t: 0.72, azimuth: -1.2, pitch: -0.16, scale: 1.02, leaflets: 5, seed: 8503 },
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
