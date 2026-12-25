import * as THREE from 'three';
import {
  createHommageABarbaraLeafTextures,
  createHommageABarbaraPetalTextures,
  createHommageABarbaraSepalTextures,
} from './hommageABarbaraTextures';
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

interface BarbaraPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (inner core) -> 1 (outermost ruffled guard petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  twistOffset: number;
  // Heavy fluted velvet wave parameters (オマージュアバルバラ特有の肉厚な波状弁フリル)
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
const PETAL_COUNT = 34; // Authentic Delbard Hommage à Barbara (~25-35 thick ruffled petals)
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

interface ScallopParams {
  notchStrength: number;
  scallopFreq1: number;
  scallopPhase1: number;
  scallopFreq2: number;
  scallopPhase2: number;
  scallopAmp: number;
}

/**
 * Rim-aligned wavy obovate-fluted petal contour for Delbard 'Hommage à Barbara':
 * Broad, substantial velvet petals with dramatic rounded-wavy lobed upper borders (波状弁).
 */
function evalBarbaraWavyCoords(
  s: number,
  v: number,
  sp: ScallopParams
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.492));
  const edgeFade = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.488)), 1.08);

  // Expressive sculpted velvet wave lobes along the upper margin (not jagged — rich bold flutes!)
  const notchDip = Math.exp(-s2 * 14.0) * sp.notchStrength;
  const scallop =
    (Math.sin(s * sp.scallopFreq1 + sp.scallopPhase1) * 0.052 +
      Math.sin(s * sp.scallopFreq2 + sp.scallopPhase2) * 0.018) *
    edgeFade *
    sp.scallopAmp;

  const baseRimY = 0.16 + 0.84 * Math.pow(cosTerm, 0.66) - notchDip;
  const rimY = Math.max(0.15, Math.min(1.08, baseRimY + scallop));

  const sideScallop =
    Math.sin(s * sp.scallopFreq1 * 0.82 + sp.scallopPhase2) * 0.026 * edgeFade * sp.scallopAmp;
  const rimX = Math.sin(s * Math.PI * 0.77) + sideScallop * Math.sign(s || 1) * Math.abs(s);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.19, rimX, Math.pow(v, 0.64));
  return { xNorm, vEff };
}

/**
 * Creates a BufferGeometry with wavy rim-aligned UVs and theatrical velvet vertex colors:
 * - Deep wine-black shadow depth in the inner folds
 * - Saturated crimson-ruby mid-body so the inner face glows vividly under light
 * - Subtle blackened-cassis darkening along the outermost wave rim & guard petals
 */
function createBarbaraPetalGeometry(
  t: number,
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

  const innerHeart = 1 - smoothstep(0.0, 0.36, t);
  const outerGuard = smoothstep(0.72, 1.0, t);
  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const { xNorm, vEff } = evalBarbaraWavyCoords(s, v, sp);
      const idx = j * cols + i;

      uvs[idx * 2] = clamp01(0.5 + xNorm * 0.48);
      uvs[idx * 2 + 1] = clamp01(vEff);

      // Rich crimson modulation across tier & blade height
      const vLift = smoothstep(0.06, 0.62, v);
      const baseAO = lerp(0.56, 0.8, t);

      let r = lerp(baseAO, 1.0, vLift);
      let g = lerp(baseAO * 0.68, 0.94, vLift);
      let b = lerp(baseAO * 0.78, 0.96, vLift);

      // Inner core glows deep passionate ruby-crimson
      r = lerp(r, Math.min(1.0, r * 1.06), innerHeart * smoothstep(0.2, 0.8, v));

      // Outermost guard petals & extreme ruffled tips carry Barbara's iconic smoky dark-blackened patina
      const smokyEdge =
        smoothstep(0.84, 1.0, v) * (0.65 + 0.35 * absS) * lerp(0.28, 0.68, outerGuard);
      const guardShade = outerGuard * smoothstep(0.45, 0.96, v) * 0.2;
      const darken = clamp01(smokyEdge * 0.42 + guardShade);
      r *= 1 - darken * 0.56;
      g *= 1 - darken * 0.68;
      b *= 1 - darken * 0.46;

      // Preserve the subtle pale-ivory basal fleck right at v < 0.14
      const clawLight = (1 - smoothstep(0.0, 0.15, v)) * (1 - smoothstep(0.18, 0.52, absS));
      r = lerp(r, 0.94, clawLight * 0.45);
      g = lerp(g, 0.88, clawLight * 0.45);
      b = lerp(b, 0.84, clawLight * 0.42);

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
      // Winding order: +Z faces outward (abaxial/reverse face = gl_FrontFacing),
      // -Z faces inward (adaxial/inner crimson face = !gl_FrontFacing).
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

/**
 * Updates a Delbard 'Hommage à Barbara' wavy-velvet petal (波状弁・丸弁抱え〜外反りフリル):
 *
 * Key bloom choreography:
 * - bloom = 0.0: Sculptural dark black-red velvet ovoid bud (dark reverse faces wrap tightly).
 * - bloom = 0.40..0.72: Signature Hommage à Barbara form — cupped inner heart surrounded by
 *   dramatically fluted, heavily ruffled, outward-curving thick velvet petals whose rolling edges
 *   reveal the contrast between vivid blood-crimson faces and smoky near-black velvet reverses!
 * - bloom = 0.82..1.0: Inner ruffles unfurl gently to unveil the glowing eye of golden-yellow stamens.
 */
function updateBarbaraPetalGeometry(petal: BarbaraPetalData, bloom: number): void {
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
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerCore = 1 - smoothstep(0.0, 0.34, t);
  const midFlute = smoothstep(0.14, 0.44, t) * (1 - smoothstep(0.76, 0.96, t));
  const outerGuard = smoothstep(0.74, 0.98, t);
  const outerFactor = Math.pow(t, 1.0);

  // Staged opening: outer & mid fluted tiers unfurl proudly while the central heart stays
  // poetically cupped until bloom > 0.68, then opens cleanly to showcase golden stamens!
  const outerOpen = Math.pow(bloom, 0.8);
  const midOpen = Math.pow(bloom, 0.92);
  const coreOpen = smoothstep(0.64, 1.0, bloom);
  const openBlend = lerp(
    lerp(coreOpen, midOpen, smoothstep(0.0, 0.44, t)),
    outerOpen,
    outerGuard
  );

  // Medium-sized substantial bloom (~7.5 cm true-to-scale calibrated diameter)
  const baseHeight = lerp(0.74, 1.12, Math.pow(t, 0.72));
  const height = baseHeight * heightScale * lerp(0.9, 1.06, bloom);
  const maxHalfWidth = lerp(0.34, 0.76, Math.pow(t, 0.62)) * widthScale * lerp(0.9, 1.06, bloom);

  // Receptacle ring placement: tight dark bud -> spacious golden-stamen eye at bloom = 1.0
  const budRBase = lerp(0.036, 0.245, Math.pow(t, 1.15));
  const openRBase = lerp(0.185, 0.325, Math.pow(t, 1.02));
  const rBase =
    lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.46, t))) + radialJitter;

  const yBase =
    lerp(0.115, -0.045, Math.pow(t, 0.86)) -
    coreOpen * innerCore * 0.068 -
    outerGuard * smoothstep(0.5, 1.0, bloom) * 0.032;

  // Spine inclination: cupped upright inner heart -> bold gracefully flared wavy middle & skirt
  const budTilt = lerp(0.07, 0.33, Math.pow(t, 1.2));
  const midStageTilt = lerp(0.24, 1.08, Math.pow(t, 0.86)) + outerGuard * lerp(0.08, 0.24, outerOpen);
  const fullStageTilt = lerp(0.76, 1.38, Math.pow(t, 0.84)) + outerGuard * lerp(0.1, 0.24, outerOpen);
  const targetTilt = lerp(midStageTilt, fullStageTilt, smoothstep(0.64, 1.0, bloom));
  const tilt = lerp(budTilt, targetTilt, openBlend) + tiltJitter * (0.35 + 0.65 * bloom);

  // Substantial cupped belly at base -> proud outward-curving velvet lip (signature Barbara flare!)
  const bellyBulgeAngle =
    lerp(0.2, 0.3, Math.sin(t * Math.PI * 0.86)) * lerp(1.0, 0.65, openBlend);
  const upperInwardCup =
    lerp(0.66, 0.32, outerFactor) *
    lerp(1.12, 0.44, openBlend) *
    cupDepthScale;

  // Pronounced rolled-back fluted lip so dark reverse & crimson face play off each other!
  const baseLipCurl =
    (lerp(0.22, 0.78, Math.pow(t, 0.82)) * lerp(0.14, 1.04, openBlend) +
      innerCore * smoothstep(0.58, 1.0, bloom) * 0.24) *
    lipCurlBoost;

  const baseCupRadius =
    lerp(0.19, 0.84, Math.pow(t, 0.9)) *
    lerp(0.84, 1.28, openBlend) *
    (1 + outerGuard * 0.18 * outerOpen);

  // Pre-integrate spine lookup table
  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.12, 0.76, vv), 1.05);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.48, 1.0, vv), 1.44);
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

  const maxWrapAngle = lerp(1.42, 0.72, outerFactor) * lerp(1.06, 0.7, openBlend);
  // Rich sculptural velvet waves awaken early as the bud unfurls and hold crisp body at full bloom!
  const ruffleBloomScale = lerp(0.22, 1.18, Math.pow(bloom, 0.62));
  const tierRuffleGain = lerp(0.84, 1.24, midFlute) * lerp(1.0, 1.18, outerGuard);

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const macroEnv = Math.pow(smoothstep(0.18, 1.0, v), 1.22);
    const mesoEnv = Math.pow(smoothstep(0.24, 1.0, v), 1.42);
    const microEnv = Math.pow(smoothstep(0.56, 1.0, v), 1.72);
    const shoulderRollV = Math.pow(smoothstep(0.46, 0.98, v), 1.48);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;

      const { xNorm, vEff } = evalBarbaraWavyCoords(s, v, petal);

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
        baseCupRadius + vEff * lerp(0.06, 0.28, outerFactor) * lerp(0.52, 1.28, openBlend);

      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.78 + 0.22 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, outerGuard * 0.34 * outerOpen);

      const cupVertFade = smoothstep(0.06, 0.36, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.86, 0.48, outerGuard * outerOpen) *
        cupVertFade;

      // Plump dark-velvet bud closure when bloom -> 0
      const budHug =
        smoothstep(0.38, 1.0, vEff) *
        (1 - outerGuard * lerp(0.2, 0.75, openBlend)) *
        lerp(0.34, 0.02, openBlend);
      px *= 1 - budHug;
      px += asymBias * vEff * maxHalfWidth * 0.09;

      // === Signature Hommage à Barbara Thick Fluted Velvet Waves (波状弁) ===
      const driftS = s + asymBias * 0.1 * vEff;
      const cornerSoften = Math.pow(Math.max(0, Math.cos(s * Math.PI * 0.485)), 0.62);
      const edgePresence = 0.2 + 0.8 * cornerSoften;

      const wMacro = Math.sin(driftS * macroFreq + macroPhase + vEff * 0.85);
      const wMeso = Math.sin(driftS * ruffleFreq + rufflePhase + vEff * 1.18);
      const wMicro = Math.sin(driftS * microFreq + microPhase - vEff * 1.55);
      const dwMeso = Math.cos(driftS * ruffleFreq + rufflePhase + vEff * 1.18);

      const ruffleScale = height * ruffleBloomScale * tierRuffleGain;

      // Bold outward-biased velvet fluting (sculptural dramatic troughs & crests!)
      const outwardWave =
        (wMacro * macroAmp * macroEnv * (0.35 + 0.65 * cornerSoften) +
          (wMeso + 0.22) * ruffleAmp * mesoEnv * edgePresence +
          wMicro * microAmp * microEnv * edgePresence) *
        ruffleScale;

      // Coupled rolled-back velvet lip along the fluted edge + lateral shoulder recurve
      const shoulderRecurve =
        s2 * shoulderRollV * lerp(0.03, 0.16, Math.pow(t, 0.9)) * openBlend * height;
      const tangentCurl =
        (wMeso * ruffleAmp * 0.58 * mesoEnv * edgePresence +
          wMacro * macroAmp * 0.38 * macroEnv * (0.35 + 0.65 * cornerSoften) +
          wMicro * microAmp * 0.28 * microEnv * edgePresence) *
        ruffleScale *
        smoothstep(0.42, 1.0, v);

      const gather = 1 - Math.min(0.08, dwMeso * dwMeso * mesoEnv * ruffleAmp * 0.88);
      px *= gather;

      const radialCupZ = cupDepth * (0.82 + 0.18 * Math.abs(normZ));
      const liftCupY = normY * cupDepth * 0.22;

      const totalNormalDisp = outwardWave + shoulderRecurve * 0.65;
      const totalTangentDisp = -tangentCurl * 0.56 - shoulderRecurve * 0.24;

      let finalX = px * (1 - shoulderRollV * s2 * 0.05 * outerFactor);
      let finalY = spineY + liftCupY + normY * totalNormalDisp + tanY * totalTangentDisp;
      let finalZ = spineZ + radialCupZ + normZ * totalNormalDisp + tanZ * totalTangentDisp;

      // Graceful spiral nesting twist
      const spiralTwist =
        twistOffset * vEff * lerp(0.88, 0.36, coreOpen) * (0.58 + 0.42 * innerCore);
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

function getBarbaraReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.74),
    new THREE.Vector2(0.09, -0.56),
    new THREE.Vector2(0.145, -0.42),
    new THREE.Vector2(0.252, -0.27),
    new THREE.Vector2(0.312, -0.145),
    new THREE.Vector2(0.292, -0.052),
    new THREE.Vector2(0.218, -0.005),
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

  const length = 1.28 * lengthScale;
  const maxHalfW = 0.142 * widthScale;

  const baseTilt = lerp(0.26, 2.06, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.24, 1.22, bloom) + curlJitter;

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
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.046 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.31, 0.318, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.22, bloom);
    const spineY =
      lerp(-0.155, -0.132, baseBlend) +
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
 * Thick, firm, deep-green serrated leaflet geometry characteristic of Delbard 'Hommage à Barbara'.
 */
function createBarbaraLeafletGeometry(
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
  const asym = (rng() - 0.5) * 0.028;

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
    const serration = 1 + (saw - 0.35) * 0.11 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.74) * length * 0.19 + Math.sin(v * Math.PI) * length * 0.04;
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
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.4 + seed) * width * 0.012 * toothMask;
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

  const rachisLen = (leafletCount === 5 ? 1.54 : 1.04) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.13 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.11 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.02 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 18, 0.025 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  for (const side of [-1, 1]) {
    const stipGeo = createBarbaraLeafletGeometry(0.28 * scale, 0.08 * scale, seed + side * 13);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.025 * scale, 0.01 * scale, 0.05 * scale);
    stip.rotation.set(0.32, side * 0.42, side * -0.15);
    leafGroup.add(stip);
  }

  const termGeo = createBarbaraLeafletGeometry(0.98 * scale, 0.62 * scale, seed + 1);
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
      const lGeo = createBarbaraLeafletGeometry(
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
 * Builds a firm, slightly compact recurved thorn — Hommage à Barbara is known for its
 * abundant dense thorns along stems and around nodes!
 */
function createBarbaraThornGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 11;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.32);
    const radY = 0.072 * radiusFactor;
    const radZ = 0.028 * radiusFactor;
    const cx = v * 0.142;
    const cy = -Math.pow(v, 2.0) * 0.092;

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

interface BarbaraMaterials {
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

function createBarbaraMaterials(maxAnisotropy: number): BarbaraMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createHommageABarbaraPetalTextures(maxAnisotropy);
  const sepalTextures = createHommageABarbaraSepalTextures(maxAnisotropy);
  const leafTextures = createHommageABarbaraLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // === Signature Two-Sided Velvet Petal Material (Hommage à Barbara) ===
  // Inner face (!gl_FrontFacing): glowing theatrical deep crimson-red velvet
  // Outer reverse face (gl_FrontFacing): smoky near-black cassis-burgundy velvet!
  // Paired with sheen=1.0 so fluted wave crests shimmer with deep ruby-velvet highlights.
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.022,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    sheen: 1.0,
    sheenColor: new THREE.Color('#b8142a'),
    sheenRoughness: 0.54,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  petalMaterial.customProgramCacheKey = () => 'hommage-a-barbara-two-sided-velvet-v1';
  petalMaterial.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `#include <color_fragment>
      if ( gl_FrontFacing ) {
        // Outer/reverse petal surface: smoky blackened-cassis velvet sheen
        diffuseColor.rgb *= vec3( 0.34, 0.25, 0.40 );
      } else {
        // Inner/face petal surface: vivid velvety deep blood-crimson
        diffuseColor.rgb *= vec3( 1.15, 0.90, 0.94 );
      }`
    );
  };
  materials.push(petalMaterial);

  // Thick, deep forest-green semi-matte foliage
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2ead8'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.02,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.14,
    clearcoatRoughness: 0.48,
    specularIntensity: 0.3,
    specularColor: new THREE.Color('#cddbc2'),
    reflectivity: 0.24,
    sheen: 0.16,
    sheenColor: new THREE.Color('#4a723a'),
    sheenRoughness: 0.78,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e4ecd6'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.011,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.05,
    clearcoatRoughness: 0.62,
    reflectivity: 0.22,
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
    clearcoat: 0.02,
    clearcoatRoughness: 0.72,
    reflectivity: 0.16,
    sheen: 0.28,
    sheenColor: new THREE.Color('#c8d4be'),
    sheenRoughness: 0.84,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  // Firm reddish-mahogany thorns (abundant on Hommage à Barbara canes)
  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6b2828'),
    roughness: 0.44,
    metalness: 0.02,
    clearcoat: 0.2,
    clearcoatRoughness: 0.38,
  });
  materials.push(thornMaterial);

  // Glowing golden-yellow stamens revealed when fully open
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f0ad22'),
    emissive: new THREE.Color('#4a2400'),
    emissiveIntensity: 0.34,
    roughness: 0.54,
    metalness: 0.04,
    sheen: 0.42,
    sheenColor: new THREE.Color('#ffd868'),
    sheenRoughness: 0.52,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#623000'),
    emissiveIntensity: 0.5,
    roughness: 0.8,
    metalness: 0.0,
    sheen: 0.8,
    sheenColor: new THREE.Color('#ffdf62'),
    sheenRoughness: 0.54,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ded892'),
    emissive: new THREE.Color('#2c2204'),
    emissiveIntensity: 0.2,
    roughness: 0.54,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f7c63c'),
    emissive: new THREE.Color('#4a2800'),
    emissiveIntensity: 0.36,
    roughness: 0.42,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#220408'),
    roughness: 0.95,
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

interface BarbaraHeadLod {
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

function buildHommageABarbaraFlowerHead(mats: BarbaraMaterials, lod: BarbaraHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'HommageABarbaraFlowerHead';

  const rng = mulberry32(2004 + (lod.seedOffset ?? 0)); // Delbard 2004
  const petals: BarbaraPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE + (rng() - 0.5) * 0.04;

    // Dramatic fluted velvet wave harmonics (2.2..4.2 sculptural lobes per petal)
    const scallopParams: ScallopParams = {
      notchStrength: lerp(0.014, 0.044, t) * (0.7 + rng() * 0.6),
      scallopFreq1: Math.PI * (1.8 + rng() * 1.4),
      scallopPhase1: rng() * Math.PI * 2,
      scallopFreq2: Math.PI * (3.2 + rng() * 1.6),
      scallopPhase2: rng() * Math.PI * 2,
      scallopAmp: lerp(0.68, 1.18, t) * (0.85 + rng() * 0.3),
    };

    const geo = createBarbaraPetalGeometry(t, scallopParams, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `HommageABarbaraPetal_${i}`;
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
      cupDepthScale: 0.92 + rng() * 0.18,
      twistOffset: 0.14 * (1 - t) + 0.02 + (rng() - 0.5) * 0.06,
      macroFreq: Math.PI * (1.05 + rng() * 0.55),
      macroPhase: rng() * Math.PI * 2,
      macroAmp: lerp(0.028, 0.056, t) * (0.82 + rng() * 0.36),
      ruffleFreq: Math.PI * (2.35 + rng() * 1.35),
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: lerp(0.036, 0.072, t) * (0.84 + rng() * 0.34),
      microFreq: Math.PI * (4.4 + rng() * 1.4),
      microPhase: rng() * Math.PI * 2,
      microAmp: lerp(0.008, 0.017, t) * (0.8 + rng() * 0.4),
      ...scallopParams,
      lipCurlBoost: 0.88 + rng() * 0.28,
      tiltJitter: (rng() - 0.5) * 0.055,
      radialJitter: (rng() - 0.5) * 0.008,
      asymBias: (rng() - 0.5) * 0.46,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getBarbaraReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 16 : 30);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.248, 0.185, 0.085, lod.lowPolyStamen ? 14 : 26);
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
      height: lerp(0.22, 0.36, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.16,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.9 + rng() * 0.36,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0042,
    0.007,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0175, 0)
    : new THREE.CapsuleGeometry(0.015, 0.017, 5, 8);
  antherGeo.scale(1.16, 0.82, 0.95);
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
      lerp(0.68, 0.86, s),
      lerp(0.08, 0.24, s),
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
      radius: Math.sqrt(f) * 0.058,
      height: lerp(0.19, 0.25, rng()),
      lean: Math.sqrt(f) * 0.17 + (rng() - 0.5) * 0.05,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0044,
    0.0066,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.011, 0)
    : new THREE.SphereGeometry(0.011, 8, 6);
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
      widthScale: 0.92 + rng() * 0.16,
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
    const stamenSpread = smoothstep(0.52, 1.0, bloom);
    const heightScale = lerp(0.66, 1.04, smoothstep(0.32, 0.94, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.16;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.032, lerp(0.064, 0.14, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.052;

      const lean =
        lerp(0.06, lerp(0.18, 0.54, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.035, innerBound - 0.032);
        if (tipRad > maxAllowed) {
          const shrink = Math.max(0.24, maxAllowed / tipRad);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.55, 1.06, smoothstep(0.45, 0.9, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.62, 1.0, smoothstep(0.35, 0.92, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.6, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.6, 1.0, stamenSpread);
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
      dummyScale.setScalar(lerp(0.6, 1.0, stamenSpread));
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
      updateBarbaraPetalGeometry(p, b);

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
          0.011,
          b < 0.72 ? 0.28 : 0.16,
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
          i < 10,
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

export function createHommageABarbaraPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createBarbaraMaterials(maxAnisotropy);
  let stageCounter = 0;
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const idx = stageCounter++;
      const built = buildHommageABarbaraFlowerHead(mats, {
        segsU: 14,
        segsV: 11,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 30,
        pistilCount: 8,
        shellCols: 90,
        shellRows: 70,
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
        -0.68
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Delbard 'Hommage à Barbara' (オマージュ・ア・バルバラ) cut-flower spray:
 * - Primary hero wavy-velvet crimson bloom (~7.5 cm calibrated diameter) with glowing deep blood-red
 *   inner face and smoky near-black velvet reverse + fluted ruffled outer petals
 * - Accompanied by an opening ruffled side bloom and a dark black-red velvet bud (poised 3-bloom FL spray)
 * - Sturdy dark-green semi-matte foliage and characteristic abundant firm thorns along the cane
 */
export function buildHommageABarbaraRose(maxAnisotropy = 8, initialBloom = 0.68): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'HommageABarbaraRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createBarbaraMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  // === Primary Hero Bloom ===
  const heroHead = buildHommageABarbaraFlowerHead(mats, {
    segsU: 28,
    segsV: 22,
    sepalSegsU: 7,
    sepalSegsV: 14,
    stamenCount: 72,
    pistilCount: 20,
    shellCols: 150,
    shellRows: 120,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  heroHead.flowerHead.position.set(0.0, 0.56, 0.08);
  heroHead.flowerHead.rotation.set(0.14, 0.08, -0.05);
  heroHead.flowerHead.updateMatrix();
  group.add(heroHead.flowerHead);

  const receptacleJoin = new THREE.Vector3(0, -0.68, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Sturdy Floribunda Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.03, -0.95, receptacleJoin.z - 0.03),
    new THREE.Vector3(-0.06, -2.15, 0.05),
    new THREE.Vector3(-0.18, -3.4, 0.12),
    new THREE.Vector3(-0.24, -4.35, 0.14),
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#96a674', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Companion Spray Bloom & Smoky-Black Bud (Classic Poised Delbard FL Cluster) ===
  interface CompanionSpec {
    attachT: number;
    offset: THREE.Vector3;
    rot: THREE.Euler;
    scale: number;
    bloomMul: number;
    seedOffset: number;
  }

  const companionSpecs: CompanionSpec[] = [
    // Opening wavy crimson-velvet side bloom tucked gracefully behind-left
    {
      attachT: 0.16,
      offset: new THREE.Vector3(-1.46, 0.88, -0.78),
      rot: new THREE.Euler(0.24, -0.45, 0.34),
      scale: 0.88,
      bloomMul: 0.78,
      seedOffset: 311,
    },
    // Tight blackened-crimson ovoid velvet bud rising gently on the right
    {
      attachT: 0.2,
      offset: new THREE.Vector3(1.24, 0.72, -0.58),
      rot: new THREE.Euler(0.22, 0.36, -0.32),
      scale: 0.74,
      bloomMul: 0.22,
      seedOffset: 617,
    },
  ];

  const companions: {
    head: ReturnType<typeof buildHommageABarbaraFlowerHead>;
    bloomMul: number;
  }[] = [];
  const allFlowerCollisionMeshes: THREE.Mesh[] = [...heroHead.flowerCollisionMeshes];

  companionSpecs.forEach((spec, idx) => {
    const subHead = buildHommageABarbaraFlowerHead(mats, {
      segsU: 18,
      segsV: 15,
      sepalSegsU: 5,
      sepalSegsV: 11,
      stamenCount: 40,
      pistilCount: 10,
      shellCols: 104,
      shellRows: 84,
      lowPolyStamen: false,
      seedOffset: spec.seedOffset,
    });
    subHead.flowerHead.name = `HommageABarbaraCompanion_${idx}`;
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
    const pedGeo = new THREE.TubeGeometry(pedCurve, 18, 0.034 * spec.scale + 0.01, 10, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `Pedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);

    companions.push({ head: subHead, bloomMul: spec.bloomMul });
    allFlowerCollisionMeshes.push(...subHead.flowerCollisionMeshes);
  });

  // === Characteristic Abundant Firm Thorns along the stem & around nodes ===
  const thornGeo = createBarbaraThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.14, angle: 0.4, scale: 0.84 },
    { t: 0.19, angle: 2.6, scale: 0.88 },
    { t: 0.24, angle: -1.3, scale: 0.92 },
    { t: 0.29, angle: 1.05, scale: 0.95 },
    { t: 0.35, angle: 3.45, scale: 1.02 },
    { t: 0.41, angle: -0.45, scale: 0.98 },
    { t: 0.47, angle: 2.05, scale: 1.05 },
    { t: 0.52, angle: -2.15, scale: 0.96 },
    { t: 0.58, angle: 0.85, scale: 1.08 },
    { t: 0.64, angle: 3.15, scale: 1.02 },
    { t: 0.7, angle: -1.0, scale: 1.04 },
    { t: 0.76, angle: 1.75, scale: 0.98 },
    { t: 0.82, angle: -2.55, scale: 0.94 },
    { t: 0.88, angle: 0.2, scale: 0.9 },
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

  // === Thick Dark-Green Compound Leaves (4 nodes along stem) ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.27, azimuth: 0.95, pitch: -0.22, scale: 0.9, leaflets: 3, seed: 20401 },
    { t: 0.45, azimuth: 2.88, pitch: -0.2, scale: 1.04, leaflets: 5, seed: 20402 },
    { t: 0.64, azimuth: -1.42, pitch: -0.18, scale: 1.02, leaflets: 5, seed: 20403 },
    { t: 0.81, azimuth: 0.35, pitch: -0.16, scale: 0.92, leaflets: 5, seed: 20404 },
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

    for (const c of companions) {
      c.head.updateHead(clamp01(currentBloom * c.bloomMul));
    }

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
