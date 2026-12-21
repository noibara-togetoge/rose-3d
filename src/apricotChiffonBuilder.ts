import * as THREE from 'three';
import {
  createApricotChiffonLeafTextures,
  createApricotChiffonPetalTextures,
} from './apricotChiffonTextures';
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

interface ApricotPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (innermost glowing mango-apricot core) -> 1 (outermost wavy apricot-peach guard)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  twistOffset: number;
  // True multi-harmonic chiffon wave parameters (frequencies scaled in PI cycles over s in [-1, 1])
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
  tiltJitter: number;
  radialJitter: number;
  asymBias: number;
  coralTint: number; // -1 (more golden mango-apricot) .. +1 (more rosy coral-peach)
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
const PETAL_COUNT = 54;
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

interface ScallopParams {
  notchStrength: number;
  scallopFreq1: number;
  scallopPhase1: number;
  scallopFreq2: number;
  scallopPhase2: number;
  scallopAmp: number;
}

/**
 * Rim-aligned wavy obovate petal mapping (波状弁・スカラップ輪郭):
 * Maps (s in [-1, 1], v in [0, 1]) smoothly onto a broad chiffon petal whose entire upper
 * border (v = 1) traces a lively 3..6-lobe wavy contour across all 52 segments with zero faceting.
 */
function evalWavyObovateCoords(
  s: number,
  v: number,
  sp: ScallopParams
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.494));
  // Smooth bell-shaped edge fade reaching 0 cleanly at |s| -> 1 so lateral corners stay silky round!
  const edgeFade = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.49)), 1.15);

  // Graceful silky scalloped wave contour (round rose-petal undulations, never jagged carnation teeth!)
  const notchDip = Math.exp(-s2 * 13.0) * sp.notchStrength;
  const scallop =
    (Math.sin(s * sp.scallopFreq1 + sp.scallopPhase1) * 0.048 +
      Math.sin(s * sp.scallopFreq2 + sp.scallopPhase2) * 0.015) *
    edgeFade *
    sp.scallopAmp;

  const baseRimY = 0.14 + 0.86 * Math.pow(cosTerm, 0.72) - notchDip;
  const rimY = Math.max(0.14, Math.min(1.07, baseRimY + scallop));

  // Soft lateral shoulder wave fading cleanly toward the claw
  const sideScallop =
    Math.sin(s * sp.scallopFreq1 * 0.8 + sp.scallopPhase2) * 0.024 * edgeFade * sp.scallopAmp;
  const rimX = Math.sin(s * Math.PI * 0.76) + sideScallop * Math.sign(s || 1) * Math.abs(s);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.17, rimX, Math.pow(v, 0.68));
  return { xNorm, vEff };
}

/**
 * Creates BufferGeometry with wavy rim-aligned UVs and vivid warm Apricot Chiffon vertex color
 * modulation so inner whorls glow rich mango-apricot, middle tiers show warm coral-peach ruffles,
 * and outer petals soften gently with bright champagne-peach ruffled edges.
 */
function createApricotPetalGeometry(
  t: number,
  coralTint: number,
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

  const innerHeart = 1 - smoothstep(0.05, 0.4, t);
  const midBand = smoothstep(0.14, 0.45, t) * (1 - smoothstep(0.72, 0.96, t));
  const outerGuard = smoothstep(0.76, 1.0, t);

  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const { xNorm, vEff } = evalWavyObovateCoords(s, v, sp);
      const idx = j * cols + i;

      uvs[idx * 2] = clamp01(0.5 + xNorm * 0.48);
      uvs[idx * 2 + 1] = clamp01(vEff);

      // Rich warm saturation multiplier (avoids pale beige washout under studio lighting!)
      let r = 1.0;
      let g = lerp(0.92, 0.975, smoothstep(0.1, 0.72, v));
      let b = lerp(0.84, 0.94, smoothstep(0.1, 0.72, v));

      // Natural petal-to-petal cultivar hue shift (coral-salmon vs glowing golden apricot)
      if (coralTint > 0) {
        const ct = coralTint * (0.4 + 0.6 * midBand);
        r = lerp(r, 1.0, ct * 0.42);
        g = lerp(g, 0.81, ct * 0.42);
        b = lerp(b, 0.87, ct * 0.32);
      } else {
        const gt = -coralTint * (0.45 + 0.55 * (1 - outerGuard));
        r = lerp(r, 1.0, gt * 0.35);
        g = lerp(g, 0.95, gt * 0.35);
        b = lerp(b, 0.74, gt * 0.42);
      }

      // Deep glowing tangerine-mango heart (Photos 1 & 3!)
      const heartDepth = innerHeart * (1 - smoothstep(0.62, 0.98, v) * 0.55);
      r = lerp(r, 1.0, heartDepth * 0.65);
      g = lerp(g, 0.78, heartDepth * 0.6);
      b = lerp(b, 0.56, heartDepth * 0.68);

      // Crisp pale champagne-apricot highlight only right along the ruffled lip (v > 0.84)
      const rimGlow =
        smoothstep(0.84, 1.0, v) * (0.76 + 0.24 * absS) * lerp(0.42, 0.78, outerGuard);
      r = lerp(r, 1.0, rimGlow * 0.58);
      g = lerp(g, 0.985, rimGlow * 0.58);
      b = lerp(b, 0.955, rimGlow * 0.58);

      // Soft outer guard petal lightening near tips (Photo 4!)
      const guardSoft = outerGuard * smoothstep(0.4, 0.96, v);
      r = lerp(r, 0.99, guardSoft * 0.32);
      g = lerp(g, 0.96, guardSoft * 0.32);
      b = lerp(b, 0.93, guardSoft * 0.32);

      // Warm tangerine-amber shadow floor at the claw (keeps deep ruffle folds vibrant!)
      const clawAO = lerp(0.8, 1.0, smoothstep(0.0, 0.35, vEff));
      r *= lerp(clawAO, 1.0, 0.6);
      g *= lerp(clawAO, 1.0, 0.16);
      b *= clawAO * 0.82;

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

// Reusable spine lookup arrays
const spineYBuf = new Float32Array(SPINE_SAMPLES + 1);
const spineZBuf = new Float32Array(SPINE_SAMPLES + 1);
const spinePhiBuf = new Float32Array(SPINE_SAMPLES + 1);

/**
 * Updates a Kordes 'Apricot Chiffon' petal's parametric wavy-cup / ruffled-rosette geometry:
 *
 * - True multi-harmonic chiffon buckling waves (3..5.5 clear wave lobes across each petal width)
 *   coupled with outward crest-flip and subtle cloth gathering so every petal looks like
 *   delicate ruffled silk chiffon rather than a smooth cup.
 * - Airy whorl spacing gives the 3D waves room to undulate freely without being flattened.
 * - Plump chalice volume from side views (Photo 4) with ruffled inner rosette folding (Photo 3).
 */
function updateApricotPetalGeometry(petal: ApricotPetalData, bloom: number): void {
  const {
    mesh,
    t,
    angle,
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
    tiltJitter,
    radialJitter,
    asymBias,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerHeart = 1 - smoothstep(0.0, 0.34, t);
  const midChiffon = smoothstep(0.16, 0.44, t) * (1 - smoothstep(0.76, 0.96, t));
  const outerGuard = smoothstep(0.76, 0.98, t);
  const outerFactor = Math.pow(t, 1.0);

  // Organic 3-cluster wavy rosette irregularity in the inner heart (breaks rigid concentric rings! Photo 3)
  const heartCluster =
    (Math.sin(angle * 3.0 + 0.75) * 0.65 + Math.cos(angle * 2.0 - 0.5) * 0.35) *
    innerHeart *
    smoothstep(0.25, 1.0, bloom);

  // Opening choreography
  const guardOpen = Math.pow(bloom, 0.78);
  const midOpen = Math.pow(bloom, 0.9);
  const coreOpen = smoothstep(0.36, 1.0, bloom);
  const openBlend = lerp(
    lerp(coreOpen, midOpen, smoothstep(0.0, 0.42, t)),
    guardOpen,
    outerGuard
  );

  // Generous plump height so the bloom has rich vertical chalice presence (Photo 4!)
  const baseHeight = lerp(0.64, 1.2, Math.pow(t, 0.64));
  const height =
    baseHeight *
    heightScale *
    lerp(0.88, 1.05, bloom) *
    (1 + heartCluster * 0.08);

  const maxHalfWidth =
    lerp(0.3, 0.8, Math.pow(t, 0.55)) * widthScale * lerp(0.88, 1.06, bloom);

  // Generous radial ring progression giving every tier's 3D chiffon waves breathing room!
  const budRBase = lerp(0.032, 0.255, Math.pow(t, 1.12));
  const openRBase = lerp(0.088, 0.355, Math.pow(t, 1.0));
  const rBase =
    lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.5, t))) + radialJitter;

  const yBase =
    lerp(0.11, -0.055, Math.pow(t, 0.86)) -
    coreOpen * innerHeart * 0.032 -
    outerGuard * bloom * 0.028;

  // === Spine Curvature (Plump Buoyant Cup with Airy Ruffled Tiers) ===
  const budTilt = lerp(0.06, 0.36, Math.pow(t, 1.16));
  // Generous progressive flare from upright crinkled heart -> lofty wavy mid-cup -> graceful ruffled skirt
  const midStageTilt =
    lerp(0.18, 1.02, Math.pow(t, 0.88)) +
    outerGuard * lerp(0.1, 0.32, guardOpen);
  const fullStageTilt =
    lerp(0.32, 1.26, Math.pow(t, 0.82)) +
    outerGuard * lerp(0.14, 0.38, guardOpen);

  const targetTilt = lerp(midStageTilt, fullStageTilt, smoothstep(0.55, 1.0, bloom));
  const tilt =
    lerp(budTilt, targetTilt, openBlend) +
    heartCluster * 0.16 +
    tiltJitter * (0.4 + 0.6 * bloom);

  // Plump rounded lower chalice belly (gives Photo 4's lush teacup silhouette from the side)
  const bellyBulgeAngle =
    lerp(0.24, 0.38, Math.sin(t * Math.PI * 0.86)) * lerp(0.98, 0.78, openBlend);

  // Cup hug keeps the bloom tall & fluffy rather than flat saucer
  const cupHugPeak =
    lerp(0.76, 0.88, midChiffon) * (1 - outerGuard * lerp(0.28, 0.72, guardOpen));
  const upperInwardCup =
    cupHugPeak * lerp(1.16, 0.56, Math.pow(bloom, 0.96)) * cupDepthScale;

  // Expressive chiffon lip curl so wave crests flip gracefully outward to catch light!
  const baseLipCurl =
    (outerGuard * lerp(0.14, 0.56, guardOpen) +
      midChiffon * lerp(0.12, 0.4, openBlend) +
      innerHeart * smoothstep(0.45, 1.0, bloom) * 0.22) *
    lerp(0.2, 1.08, bloom);

  // Transverse cup radius
  const baseCupRadius =
    lerp(0.18, 0.82, Math.pow(t, 0.88)) *
    lerp(0.84, 1.24, openBlend) *
    (1 + outerGuard * 0.22 * guardOpen);

  // Pre-integrate fine 64-step spine lookup table
  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.44, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.14, 0.84, vv), 1.06);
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

  const maxWrapAngle = lerp(1.3, 0.7, outerFactor) * lerp(1.06, 0.72, openBlend);
  // Keep gentle hints of wavy tips even in bud (bloom = 0.0), blooming into bold dramatic chiffon waves!
  const ruffleBloomScale = lerp(0.24, 1.15, Math.pow(bloom, 0.65));
  const tierRuffleGain = lerp(0.95, 1.24, midChiffon) * lerp(1.0, 1.16, outerGuard);

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Exponential physical edge buckling: smooth cup below v=0.22, rich flowing pleats above v=0.45!
    const macroEnv = Math.pow(smoothstep(0.18, 1.0, v), 1.25);
    const mesoEnv = Math.pow(smoothstep(0.24, 1.0, v), 1.48);
    const microEnv = Math.pow(smoothstep(0.52, 1.0, v), 1.75);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1; // -1 .. +1

      // Evaluate wavy scalloped obovate coordinates
      const { xNorm, vEff } = evalWavyObovateCoords(s, v, petal);

      // Interpolate spine position & tangent at vEff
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
        baseCupRadius + vEff * lerp(0.05, 0.28, outerGuard) * lerp(0.5, 1.25, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.78 + 0.22 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, outerGuard * 0.3 * guardOpen);

      const cupVertFade = smoothstep(0.06, 0.38, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.86, 0.5, outerGuard * guardOpen) *
        cupVertFade;

      // Plump ovoid bud closure at bloom -> 0
      const domeHug =
        smoothstep(0.38, 1.0, vEff) *
        (1 - outerGuard * lerp(0.22, 0.78, openBlend)) *
        lerp(0.36, 0.02, openBlend);
      px *= 1 - domeHug;

      // Natural organic asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.1;

      // === Smooth Silky Multi-Harmonic Chiffon Ruffle (波状弁) ===
      // Diagonal phase drift along v creates flowing silk drapery rather than stiff creases.
      const driftS = s + asymBias * 0.11 * vEff;
      // Smoothly taper wave amplitude near extreme lateral corners so petal edges stay fluid & round!
      const cornerSoften = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.485)), 0.68);
      const edgePresence = 0.18 + 0.82 * cornerSoften;

      // 1) Macro sculptural S-bend (1.0..1.6 broad waves across width)
      const wMacro = Math.sin(driftS * macroFreq + macroPhase + vEff * 0.9);
      // 2) Meso signature Apricot Chiffon wave (2.2..3.8 graceful rounded silk ruffles! Photos 1, 2 & 3!)
      const wMeso = Math.sin(driftS * ruffleFreq + rufflePhase + vEff * 1.25);
      // 3) Micro sheer-rim undulation (4.6..6.2 gentle ripples right along the margin)
      const wMicro = Math.sin(driftS * microFreq + microPhase - vEff * 1.75);

      // Slope of the meso wave for realistic cloth-like gathering
      const dwMeso = Math.cos(driftS * ruffleFreq + rufflePhase + vEff * 1.25);

      const ruffleScale = height * ruffleBloomScale * tierRuffleGain;

      // Smooth outward-biased chiffon wave (+0.18) lets troughs clear inner tiers cleanly
      // while rounded crests ripple gracefully outward into open air!
      const outwardWave =
        (wMacro * macroAmp * macroEnv * (0.35 + 0.65 * cornerSoften) +
          (wMeso + 0.18) * ruffleAmp * mesoEnv * edgePresence +
          wMicro * microAmp * microEnv * edgePresence) *
        ruffleScale;

      // Coupled vertical / tangent lip flip:
      // Outward crests roll gently back & down exposing luminous chiffon rims,
      // while inward troughs lift softly upward like real ruffled silk!
      const tangentCurl =
        (wMeso * ruffleAmp * 0.56 * mesoEnv * edgePresence +
          wMacro * macroAmp * 0.4 * macroEnv * (0.35 + 0.65 * cornerSoften) +
          wMicro * microAmp * 0.32 * microEnv * edgePresence) *
        ruffleScale *
        smoothstep(0.42, 1.0, v);

      // Gentle lateral cloth gathering where wave slope is steepest
      const gather = 1 - Math.min(0.085, dwMeso * dwMeso * mesoEnv * ruffleAmp * 0.95);
      px *= gather;

      // Expressive inner heart softly-folded rosette curl (Photo 3 close-up!)
      const innerCrinkle =
        innerHeart *
        mesoEnv *
        cornerSoften *
        (Math.sin(s * Math.PI * 2.2 + rufflePhase) * 0.036 +
          Math.cos(s * Math.PI * 1.3 + macroPhase) * 0.026) *
        lerp(0.35, 1.05, bloom);

      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const totalNormalDisp = outwardWave + innerCrinkle;
      const totalTangentDisp = -tangentCurl * 0.58;

      let finalX = px;
      let finalY = spineY + liftCupY + normY * totalNormalDisp + tanY * totalTangentDisp;
      let finalZ = spineZ + radialCupZ + normZ * totalNormalDisp + tanZ * totalTangentDisp;

      // Subtle organic spiral nesting twist
      const spiralTwist =
        (twistOffset + heartCluster * 0.16) *
        vEff *
        lerp(0.88, 0.42, openBlend) *
        (0.55 + 0.45 * innerHeart);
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

function getApricotReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.78),
    new THREE.Vector2(0.09, -0.58),
    new THREE.Vector2(0.148, -0.44),
    new THREE.Vector2(0.258, -0.28),
    new THREE.Vector2(0.322, -0.15),
    new THREE.Vector2(0.302, -0.055),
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

  const length = 1.32 * lengthScale;
  const maxHalfW = 0.142 * widthScale;

  const baseTilt = lerp(0.3, 2.08, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.2, 1.2, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.56 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.52) / 0.068, 2)) * 0.2;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.046 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.32, 0.328, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.22, bloom);
    const spineY =
      lerp(-0.165, -0.138, baseBlend) +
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
    const radY = 0.074 * radiusFactor;
    const radZ = 0.029 * radiusFactor;
    const cx = v * 0.142;
    const cy = -Math.pow(v, 2.05) * 0.092;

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
 * Generates the complete procedural Kordes 'Apricot Chiffon' (アプリコットシフォン) rose assembly:
 * - 54 ultra-smooth high-resolution wavy-rim chiffon petals (segsU=52, segsV=22)
 * - True multi-harmonic 3D wave buckling (3..5.5 distinct chiffon ruffles per petal)
 * - Saturated warm mango-apricot -> coral-peach -> sheer champagne-edged tri-band textures
 * - Warm amber-gold stamens tucked inside the ruffled rosette heart at fuller bloom
 * - Kordes glossy deep-green serrated foliage & gracefully arched stem
 */
interface ApricotMaterials {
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

function createApricotMaterials(maxAnisotropy: number): ApricotMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const innerTex = createApricotChiffonPetalTextures(maxAnisotropy, {
    whorlFactor: 0.06,
    seedOffset: 0,
  });
  const midTex = createApricotChiffonPetalTextures(maxAnisotropy, {
    whorlFactor: 0.46,
    seedOffset: 211,
  });
  const outerTex = createApricotChiffonPetalTextures(maxAnisotropy, {
    whorlFactor: 0.9,
    seedOffset: 433,
  });
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createApricotChiffonLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

  const BAND_COUNT = 5;
  const petalBands: THREE.MeshPhysicalMaterial[] = [];
  const innerEmissive = new THREE.Color('#e6580c');
  const midEmissive = new THREE.Color('#de682c');
  const outerEmissive = new THREE.Color('#cc7e54');
  const innerSheen = new THREE.Color('#ffb876');
  const outerSheen = new THREE.Color('#ffdbb8');

  for (let b = 0; b < BAND_COUNT; b++) {
    const bt = b / (BAND_COUNT - 1);
    const texSet = b <= 1 ? innerTex : b <= 3 ? midTex : outerTex;
    const emColor = new THREE.Color().copy(innerEmissive);
    if (bt < 0.5) {
      emColor.lerp(midEmissive, bt * 2);
    } else {
      emColor.copy(midEmissive).lerp(outerEmissive, (bt - 0.5) * 2);
    }
    const shColor = new THREE.Color().copy(innerSheen).lerp(outerSheen, bt);

    const mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: texSet.map,
      bumpMap: texSet.bumpMap,
      bumpScale: lerp(0.017, 0.013, bt),
      roughnessMap: texSet.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: emColor,
      emissiveIntensity: lerp(0.28, 0.068, Math.pow(bt, 0.82)),
      sheen: lerp(0.66, 0.48, bt),
      sheenColor: shColor,
      sheenRoughness: lerp(0.5, 0.6, bt),
      clearcoat: 0.03,
      clearcoatRoughness: 0.6,
      side: THREE.DoubleSide,
    });
    petalBands.push(mat);
    materials.push(mat);
  }

  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8ede0'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.24,
    specularColor: new THREE.Color('#d8e2c4'),
    reflectivity: 0.2,
    sheen: 0.18,
    sheenColor: new THREE.Color('#648a42'),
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
    color: new THREE.Color('#e8841c'),
    emissive: new THREE.Color('#682604'),
    emissiveIntensity: 0.44,
    roughness: 0.5,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#8c3804'),
    emissiveIntensity: 0.62,
    roughness: 0.68,
    metalness: 0.0,
    sheen: 0.68,
    sheenColor: new THREE.Color('#ffb238'),
    sheenRoughness: 0.48,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eac87c'),
    emissive: new THREE.Color('#442206'),
    emissiveIntensity: 0.25,
    roughness: 0.5,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e87c18'),
    emissive: new THREE.Color('#702800'),
    emissiveIntensity: 0.48,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#d87022'),
    emissive: new THREE.Color('#6a2204'),
    emissiveIntensity: 0.45,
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

interface ApricotHeadLod {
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

function buildApricotFlowerHead(mats: ApricotMaterials, lod: ApricotHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'ApricotChiffonFlowerHead';

  const BAND_COUNT = mats.petalBands.length;
  const rng = mulberry32(202405);
  const petals: ApricotPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;

    const notchStrength = (0.014 + rng() * 0.024) * (t > 0.16 ? 1.0 : 0.45);
    const scallopFreq1 = Math.PI * (2.0 + rng() * 1.05);
    const scallopPhase1 = rng() * Math.PI * 2;
    const scallopFreq2 = Math.PI * (3.8 + rng() * 1.4);
    const scallopPhase2 = rng() * Math.PI * 2;
    const scallopAmp = (0.78 + rng() * 0.44) * lerp(0.75, 1.15, smoothstep(0.12, 0.85, t));
    const coralTint = (rng() - 0.38) * 1.5;

    const sp: ScallopParams = {
      notchStrength,
      scallopFreq1,
      scallopPhase1,
      scallopFreq2,
      scallopPhase2,
      scallopAmp,
    };

    const geo = createApricotPetalGeometry(t, coralTint, sp, segsU, segsV);
    geometries.push(geo);

    const bandIdx = Math.min(BAND_COUNT - 1, Math.floor(t * BAND_COUNT));
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `ApricotChiffonPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.91 + rng() * 0.17,
      heightScale: 0.93 + rng() * 0.13,
      cupDepthScale: 0.88 + rng() * 0.2,
      twistOffset: 0.15 * (1 - t) + 0.022 + (rng() - 0.5) * 0.06,
      macroFreq: Math.PI * (1.0 + rng() * 0.62),
      macroPhase: rng() * Math.PI * 2,
      macroAmp: 0.038 + rng() * 0.022,
      ruffleFreq: Math.PI * (lerp(2.15, 3.15, t) + rng() * 0.85),
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.048 + rng() * 0.024,
      microFreq: Math.PI * (4.6 + rng() * 1.6),
      microPhase: rng() * Math.PI * 2,
      microAmp: 0.008 + rng() * 0.005,
      scallopFreq1,
      scallopPhase1,
      scallopFreq2,
      scallopPhase2,
      scallopAmp,
      notchStrength,
      tiltJitter: (rng() - 0.5) * 0.052,
      radialJitter: (rng() - 0.5) * 0.007,
      asymBias: (rng() - 0.5) * 0.72,
      coralTint,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getApricotReceptacleProfile();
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
      height: lerp(0.16, 0.25, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.13,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.82 + rng() * 0.32,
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
      lerp(0.94, 1.0, s),
      lerp(0.42, 0.64, s),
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
      radius: Math.sqrt(f) * 0.04,
      height: lerp(0.14, 0.19, rng()),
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
      lengthScale: 0.94 + rng() * 0.15,
      widthScale: 0.92 + rng() * 0.16,
      curlJitter: (rng() - 0.5) * 0.18,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.18, lod.shellCols, lod.shellRows, -0.45, 1.65);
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
    const stamenSpread = smoothstep(0.64, 1.0, bloom);
    const heightScale = lerp(0.5, 0.96, smoothstep(0.58, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.58;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.016, lerp(0.028, 0.068, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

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
        const maxAllowed = Math.max(0.022, innerBound - 0.02);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.48, 0.98, smoothstep(0.62, 0.98, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.3));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.52, 0.9, smoothstep(0.58, 1.0, bloom));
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
      dummyScale.setScalar(lerp(0.5, 0.92, stamenSpread));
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
      updateApricotPetalGeometry(p, b);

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
          0.34,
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
          0.004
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

export function createApricotChiffonPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createApricotMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildApricotFlowerHead(mats, {
        segsU: 16,
        segsV: 8,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 20,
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

export function buildApricotChiffonRose(maxAnisotropy = 8, initialBloom = 0.62): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'ApricotChiffonRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createApricotMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildApricotFlowerHead(mats, {
    segsU: 44,
    segsV: 18,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 46,
    pistilCount: 16,
    shellCols: 180,
    shellRows: 140,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  flowerHead.rotation.x = 0.14;
  flowerHead.rotation.z = -0.04;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(flowerHead.matrix);

  // === Gracefully Curved Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.05, -1.24, receptacleJoin.z - 0.06),
    new THREE.Vector3(-0.05, -2.35, 0.04),
    new THREE.Vector3(-0.18, -3.55, 0.12),
    new THREE.Vector3(-0.24, -4.45, 0.15),
  ]);
  const stemRadius = 0.069;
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
    { t: 0.19, angle: 0.7, scale: 0.8 },
    { t: 0.31, angle: 2.9, scale: 0.9 },
    { t: 0.43, angle: -0.95, scale: 0.98 },
    { t: 0.55, angle: 1.6, scale: 0.94 },
    { t: 0.67, angle: 3.6, scale: 1.0 },
    { t: 0.8, angle: -0.3, scale: 0.92 },
    { t: 0.89, angle: 2.2, scale: 0.86 },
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

  // === Glossy Deep-Green Kordes Compound Foliage ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.24, azimuth: 1.12, pitch: -0.2, scale: 0.92, leaflets: 3, seed: 7301 },
    { t: 0.47, azimuth: 2.92, pitch: -0.18, scale: 1.08, leaflets: 5, seed: 7402 },
    { t: 0.71, azimuth: -1.22, pitch: -0.16, scale: 0.98, leaflets: 5, seed: 7503 },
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
