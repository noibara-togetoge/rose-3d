import * as THREE from 'three';
import {
  createNoibaraLeafTextures,
  createNoibaraPetalTextures,
} from './noibaraTextures';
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

interface NoibaraPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  angle: number;
  widthScale: number;
  heightScale: number;
  notchStrength: number;
  twistSign: number;
  rufflePhase: number;
  ruffleFreq: number;
  ruffleAmp: number;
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
  hasBarbs: boolean;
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

interface StigmaSpec {
  angle: number;
  radius: number;
  heightOffset: number;
  scale: number;
}

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const PETAL_COUNT = 5;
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
 * Rim-aligned obcordate (倒心形・ハート型の浅い切れ込み) petal mapping for
 * Rosa multiflora (ノイバラ):
 * - Narrow basal claw expanding smoothly into two rounded upper cheeks
 * - Distinctive shallow apical notch (先端の浅い凹み) at s = 0
 */
function evalNoibaraObcordateCoords(
  s: number,
  v: number,
  notchStrength: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.495));
  const notchDip = Math.exp(-s2 * 16.5) * notchStrength;
  const rimY = Math.max(0.15, 0.15 + 0.85 * Math.pow(cosTerm, 0.44) - notchDip);
  const rimX = Math.sin(s * Math.PI * 0.77);

  const vEff = v * rimY;
  const xNorm = lerp(s * 0.14, rimX, Math.pow(v, 0.64));
  return { xNorm, vEff };
}

/**
 * Creates a single Rosa multiflora petal BufferGeometry with obcordate UVs and
 * pure snow-white vertex shading warming subtly to pale creamy-lemon at the basal claw.
 */
function createNoibaraPetalGeometry(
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

  const toneJitter = (((petalIndex * 29) % 7) / 6 - 0.5) * 0.025;
  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const { xNorm, vEff } = evalNoibaraObcordateCoords(s, v, notchStrength);
      const idx = j * cols + i;

      uvs[idx * 2] = 0.5 + xNorm * 0.48;
      uvs[idx * 2 + 1] = clamp01(vEff);

      // Luminous pure snow-white blade with soft creamy-lemon basal glow
      let r = 0.968;
      let g = 0.966;
      let b = 0.955;

      // Subtle warm lemon-ivory / pale greenish-cream wash right at the narrow claw
      const clawGlow = Math.exp(-Math.pow(vEff / 0.24, 1.7));
      r = lerp(r, 0.94, clawGlow * 0.65);
      g = lerp(g, 0.915, clawGlow * 0.65);
      b = lerp(b, 0.72, clawGlow * 0.72);

      // Delicate luminous rim along the thin heart-notched upper margin
      const rimGlow = smoothstep(0.68, 0.99, v) * (0.75 + 0.25 * (1 - absS * 0.35));
      r = lerp(r, 0.995, rimGlow * 0.45);
      g = lerp(g, 0.994, rimGlow * 0.45);
      b = lerp(b, 0.988, rimGlow * 0.42);

      // Subtle warm petal-center depth near the fold creases
      const foldShade = lerp(0.93, 1.0, smoothstep(0.05, 0.55, vEff));
      r *= lerp(foldShade, 1.0, 0.42);
      g *= lerp(foldShade, 1.0, 0.36);
      b *= lerp(foldShade, 1.0, 0.25);

      r += toneJitter * 0.7;
      g += toneJitter * 0.7;
      b += toneJitter * 0.5;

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

const spineYBuf = new Float32Array(SPINE_SAMPLES + 1);
const spineZBuf = new Float32Array(SPINE_SAMPLES + 1);
const spinePhiBuf = new Float32Array(SPINE_SAMPLES + 1);

/**
 * Updates one of Rosa multiflora's 5 single-flowered petals across bloom 0 -> 1:
 * - bloom = 0.0: Neat pointed ovoid white bud with imbricate spiral petal overlap.
 * - bloom = 0.35: Sweet wild-rose white teacup peeking golden anthers inside.
 * - bloom = 0.65..0.75: Crisp open 5-petal wild-rose saucer showcasing the golden stamen crown.
 * - bloom = 1.0: Wide-open flat to softly reflexed snowy wild-rose star.
 */
function updateNoibaraPetalGeometry(petal: NoibaraPetalData, bloom: number): void {
  const {
    mesh,
    index,
    widthScale,
    heightScale,
    notchStrength,
    twistSign,
    rufflePhase,
    ruffleFreq,
    ruffleAmp,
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

  const openCurve = smoothstep(0.0, 0.72, bloom);
  const wideFlare = smoothstep(0.62, 1.0, bloom);

  // Normalized head diameter ~2.12 units at scale 1.0 (scaled down to ~0.32 in potted, ~1.10 in cut)
  const height = 0.94 * heightScale * lerp(0.76, 1.03, Math.pow(bloom, 0.68));
  const maxHalfWidth = 0.485 * widthScale * lerp(0.76, 1.02, Math.pow(bloom, 0.62));

  // Imbricate radial & vertical staggering so the 5 petals overlap cleanly with zero Z-fighting
  const imbricateLayer = index / (PETAL_COUNT - 1);
  const rBase =
    lerp(0.115, 0.168, openCurve) + imbricateLayer * lerp(0.028, 0.012, openCurve) + radialJitter;
  const yBase = lerp(0.052, 0.028, openCurve) - imbricateLayer * lerp(0.008, 0.014, openCurve);

  // Spine tilt: tight upright ovoid bud -> airy saucer -> wide flat/gently reflexed star
  const budTilt = 0.14 + imbricateLayer * 0.045;
  const saucerTilt = 1.32;
  const fullTilt = 1.62;
  const tilt =
    lerp(lerp(budTilt, saucerTilt, openCurve), fullTilt, wideFlare) +
    tiltJitter * (0.25 + 0.75 * bloom);

  // Ovoid belly fullness in bud easing to clean, slender wild-rose claw poise when open
  const bellyBulgeAngle = lerp(0.24, 0.04, openCurve);

  // Strong inward dome hug in tight bud -> gentle saucer concavity -> near-flat when fully open
  const upperInwardCup = lerp(1.12, 0.24, Math.pow(bloom, 0.64)) * (1 - wideFlare * 0.68);

  // Delicate relaxed lip wave / gentle reflex at the notched tips when wide open
  const baseLipCurl = lerp(0.0, 0.16, openCurve) + wideFlare * 0.22;

  // Transverse spoon-cup radius: tightly curved around the bud -> gently dished open petal
  const baseCupRadius = lerp(0.22, 1.15, Math.pow(bloom, 0.76)) + wideFlare * 0.45;

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.1, 0.94, vv), 1.12);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.58, 1.0, vv), 1.5);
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

  const maxWrapAngle = lerp(1.22, 0.52, openCurve);
  const spiralBudTwist = 0.32 * twistSign * (1 - smoothstep(0.0, 0.58, bloom));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;

      const { xNorm, vEff } = evalNoibaraObcordateCoords(s, v, notchStrength);

      const fIdx = clamp01(vEff) * SPINE_SAMPLES;
      const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
      const frac = fIdx - k0;
      const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
      const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
      const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

      const normY = -Math.sin(phi);
      const normZ = Math.cos(phi);

      const cupRadius = baseCupRadius + vEff * lerp(0.04, 0.35, openCurve);
      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.84 + 0.16 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.14, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = lerp(Math.sin(thetaWrap) * cupRadius, arc, openCurve * 0.35);

      const cupVertFade = smoothstep(0.06, 0.38, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.92, 0.42, openCurve) *
        cupVertFade;

      // In tight bud, tuck upper cheeks softly into an ovoid teardrop cone
      const budDomeHug = smoothstep(0.38, 1.0, vEff) * (1 - openCurve) * 0.38;
      px *= 1 - budDomeHug;

      // Subtle organic asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.06;

      // Delicate thin papery wild-rose undulation along the notched upper cheeks
      const crownEdgeMask = Math.pow(v, 1.55) * smoothstep(0.28, 0.85, vEff);
      const ripple =
        (Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.4) +
          Math.sin(s * ruffleFreq * 1.8 - rufflePhase + vEff * 2.1) * 0.32) *
        ruffleAmp *
        lerp(0.25, 1.0, bloom) *
        crownEdgeMask;

      // Gentle upward cupping of the heart-notch lobes in saucer bloom
      const lobeLift =
        -Math.exp(-s2 * 10.0) * 0.016 * smoothstep(0.45, 1.0, v) * openCurve;

      const normalDisp = cupDepth + ripple + lobeLift;

      let finalX = px;
      let finalY = spineY + normY * normalDisp;
      let finalZ = spineZ + normZ * normalDisp;

      // Contorted bud spiral twist that unwinds smoothly as the 5 petals open
      const twistAngle = spiralBudTwist * vEff + asymBias * 0.05 * vEff * openCurve;
      if (Math.abs(twistAngle) > 1e-5) {
        const cosTw = Math.cos(twistAngle);
        const sinTw = Math.sin(twistAngle);
        const tx = finalX * cosTw - finalZ * sinTw;
        const tz = finalX * sinTw + finalZ * cosTw;
        finalX = tx;
        finalZ = tz;
      }

      const idx = (j * cols + i) * 3;
      arr[idx] = finalX;
      arr[idx + 1] = finalY + yBase;
      arr[idx + 2] = finalZ + rBase;
    }
  }

  posAttr.needsUpdate = true;
}

/** Slender ovoid-ellipsoid wild-rose hypanthium / receptacle profile (rose hip precursor). */
function getNoibaraReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.044, -0.58),
    new THREE.Vector2(0.058, -0.45),
    new THREE.Vector2(0.115, -0.34),
    new THREE.Vector2(0.178, -0.22),
    new THREE.Vector2(0.194, -0.12),
    new THREE.Vector2(0.175, -0.045),
    new THREE.Vector2(0.145, -0.005),
    new THREE.Vector2(0.05, 0.005),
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

/**
 * Slender lanceolate-acuminate Rosa multiflora sepal that cradles the ovoid bud
 * tightly at bloom = 0 and reflexes decisively backward along the receptacle when open.
 */
function updateSepalGeometry(sepal: SepalData, bloom: number): void {
  const { mesh, lengthScale, widthScale, curlJitter, hasBarbs, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const length = 0.88 * lengthScale;
  const maxHalfW = 0.115 * widthScale;

  // Reflex cleanly backward as the single flower opens flat (反り返る萼片)
  const baseTilt = lerp(0.18, 2.38, Math.pow(bloom, 0.66));
  const extraCurl = lerp(-0.18, 0.72, smoothstep(0.05, 0.95, bloom)) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    // Broad at base, tapering smoothly into a slender acuminate wild-rose tip
    const bodyWidth = Math.pow(1 - v, 1.08) * (0.64 + 0.44 * Math.sin(Math.pow(v, 0.65) * Math.PI * 0.86));
    const barb =
      hasBarbs
        ? Math.exp(-Math.pow((v - 0.44) / 0.06, 2)) * 0.28 +
          Math.exp(-Math.pow((v - 0.64) / 0.05, 2)) * 0.18
        : 0;
    const halfW =
      maxHalfW *
      (lerp(0.55, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.45)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.32) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.15) * 0.032 * lerp(0.15, 1.0, bloom);

    const urnR = lerp(0.186, 0.194, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.88) * (v * length * 0.82) +
      Math.pow(v, 1.8) * lerp(-0.08, 0.12, bloom);
    const spineY =
      lerp(-0.075, -0.05, baseBlend) +
      Math.cos(segAngle * 0.94) * (v * length * 0.84) -
      Math.pow(v, 2.1) * lerp(0.0, 0.18, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.015 * (1 - v * 0.6);
      const cup = -s * s * 0.025 * (1 - v * 0.45);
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
 * Creates a subtly arched slender filament geometry (origin at base, tip at (0, 1, +bow))
 * so the golden stamen crown curves outward with graceful botanical poise!
 */
function createArchedFilamentGeometry(lowPoly: boolean): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.36, 0.025),
    new THREE.Vector3(0, 0.72, 0.085),
    new THREE.Vector3(0, 1.0, 0.12),
  ]);
  const tubularSegs = lowPoly ? 3 : 6;
  const radialSegs = lowPoly ? 4 : 6;
  const rStart = lowPoly ? 0.0095 : 0.0072;
  const rEnd = lowPoly ? 0.0062 : 0.0046;

  const rings = tubularSegs + 1;
  const cols = radialSegs + 1;
  const positions = new Float32Array(rings * cols * 3);
  const indices: number[] = [];
  const pt = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const xAxis = new THREE.Vector3(1, 0, 0);
  const zNorm = new THREE.Vector3();

  for (let j = 0; j <= tubularSegs; j++) {
    const t = j / tubularSegs;
    curve.getPoint(t, pt);
    curve.getTangent(t, tan).normalize();
    zNorm.crossVectors(xAxis, tan).normalize();
    const r = lerp(rStart, rEnd, t);

    for (let i = 0; i <= radialSegs; i++) {
      const a = (i / radialSegs) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const idx = (j * cols + i) * 3;
      positions[idx] = pt.x + xAxis.x * ca * r + zNorm.x * sa * r;
      positions[idx + 1] = pt.y + xAxis.y * ca * r + zNorm.y * sa * r;
      positions[idx + 2] = pt.z + xAxis.z * ca * r + zNorm.z * sa * r;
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
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Creates a slender, finely serrated elliptic-obovate Rosa multiflora leaflet geometry. */
function createNoibaraLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 18;
  const segsV = 42;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  // Finer, sharper serrations typical of Rosa multiflora (14..16 teeth)
  const teethCount = 14 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.028;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Elliptic-obovate outline: slightly fuller around v = 0.52..0.58 with clean pointed apex
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.86) * Math.PI), 0.72);
    const tipSharp = 1 - Math.pow(smoothstep(0.76, 1.0, v), 1.85) * 0.16;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.9, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const saw = frac < 0.7 ? Math.pow(frac / 0.7, 0.85) : (1 - frac) / 0.3;
    const serration = 1 + (saw - 0.36) * 0.125 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.75) * length * 0.22 + Math.sin(v * Math.PI) * length * 0.036;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.3;
      const smoothV = Math.sqrt(s * s + 0.11) - Math.sqrt(0.11);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.94);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.035 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 5.0 + seed) * width * 0.014 * toothMask;
      const cushion = Math.sin(v * teethCount * Math.PI) * (1 - absS) * absS * width * 0.009;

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

/**
 * Creates Rosa multiflora's unmistakable pectinate / comb-fringed stipule (櫛歯状に深く裂けた托葉)
 * flanking the base of each compound leaf petiole!
 */
function createPectinateStipuleGeometry(
  length: number,
  width: number,
  side: -1 | 1
): THREE.BufferGeometry {
  const segsU = 8;
  const segsV = 28;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  const fringeCount = 7;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const wingEnv = Math.sin(Math.pow(v, 0.65) * Math.PI * 0.94);
    const combWave = Math.pow(Math.max(0, Math.sin(v * fringeCount * Math.PI)), 2.2);
    const combMask = smoothstep(0.08, 0.2, v) * (1 - smoothstep(0.86, 0.99, v));
    // Comb-like slender teeth projecting outward from the wing margin
    const outerReach = width * (0.42 * wingEnv + 0.72 * combWave * combMask);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const px = side * u * outerReach;
      const py = Math.sin(v * Math.PI) * 0.025 * length + u * 0.015 * length;
      const pz = v * length + u * 0.08 * length * combWave * combMask;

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

/**
 * Builds an authentic odd-pinnate Rosa multiflora compound leaf (5 or 7 leaflets!)
 * with comb-fringed pectinate stipules (櫛歯状托葉) and slender arching rachis.
 * Leaflet dimensions are true to Rosa multiflora: each individual leaflet is LARGER
 * than an individual 2 cm flower!
 */
function createNoibaraCompoundLeaf(
  leafletCount: 5 | 7,
  scale: number,
  leafMat: THREE.MeshPhysicalMaterial,
  stemMat: THREE.MeshPhysicalMaterial,
  seed: number,
  disposables: THREE.BufferGeometry[]
): { group: THREE.Group; leaflets: THREE.Mesh[] } {
  const leafGroup = new THREE.Group();
  const leaflets: THREE.Mesh[] = [];
  const rng = mulberry32(seed);

  const rachisLen = (leafletCount === 7 ? 2.48 : 1.72) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.14 * scale, rachisLen * 0.34),
    new THREE.Vector3(0, 0.08 * scale, rachisLen * 0.7),
    new THREE.Vector3(0, -0.14 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 20, 0.022 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  // Signature comb-fringed pectinate stipules at the petiole base!
  for (const side of [-1, 1] as const) {
    const stipGeo = createPectinateStipuleGeometry(0.42 * scale, 0.16 * scale, side);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.015 * scale, 0.012 * scale, 0.04 * scale);
    stip.rotation.set(0.24, side * 0.12, side * -0.1);
    leafGroup.add(stip);
  }

  // Terminal leaflet (clearly larger than a single 1.12-unit cut-flower bloom!)
  const termGeo = createNoibaraLeafletGeometry(1.42 * scale, 0.76 * scale, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.26 + (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.08, 0);
  termLeaflet.castShadow = true;
  termLeaflet.receiveShadow = true;
  leafGroup.add(termLeaflet);
  leaflets.push(termLeaflet);

  const pairSpecs =
    leafletCount === 7
      ? [
          { t: 0.3, scale: 0.72, yaw: 1.26 },
          { t: 0.55, scale: 0.86, yaw: 1.14 },
          { t: 0.79, scale: 0.92, yaw: 1.02 },
        ]
      : [
          { t: 0.42, scale: 0.78, yaw: 1.2 },
          { t: 0.74, scale: 0.9, yaw: 1.05 },
        ];

  pairSpecs.forEach((ps, pairIdx) => {
    const pt = rachisCurve.getPoint(ps.t);
    for (const side of [-1, 1]) {
      const lGeo = createNoibaraLeafletGeometry(
        1.26 * scale * ps.scale,
        0.68 * scale * ps.scale,
        seed + 30 + pairIdx * 11 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.022 * scale, pt.y, pt.z);
      leaflet.rotation.order = 'YXZ';
      leaflet.rotation.y = side * (ps.yaw + (rng() - 0.5) * 0.12);
      leaflet.rotation.x = 0.22 + (rng() - 0.5) * 0.08;
      leaflet.rotation.z = side * -0.14;
      leaflet.castShadow = true;
      leaflet.receiveShadow = true;
      leafGroup.add(leaflet);
      leaflets.push(leaflet);
    }
  });

  return { group: leafGroup, leaflets };
}

function createWildPrickleGeometry(): THREE.BufferGeometry {
  const segsU = 12;
  const segsV = 10;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.38);
    const radY = 0.064 * radiusFactor;
    const radZ = 0.024 * radiusFactor;
    const cx = v * 0.135;
    const cy = -Math.pow(v, 1.95) * 0.095;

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

interface NoibaraMaterials {
  petalMaterial: THREE.MeshPhysicalMaterial;
  leafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  sepalMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  filamentMat: THREE.MeshPhysicalMaterial;
  antherMat: THREE.MeshPhysicalMaterial;
  pistilColumnMat: THREE.MeshPhysicalMaterial;
  pistilStigmaMat: THREE.MeshPhysicalMaterial;
  discMat: THREE.MeshStandardMaterial;
  dispose: () => void;
}

function createNoibaraMaterials(maxAnisotropy: number): NoibaraMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createNoibaraPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createNoibaraLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // Airy papery-silk snow-white wild-rose petal material
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    emissive: new THREE.Color('#f2ece0'),
    emissiveIntensity: 0.028,
    sheen: 0.34,
    sheenColor: new THREE.Color('#fffdf6'),
    sheenRoughness: 0.68,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  materials.push(petalMaterial);

  // Authentic matte, non-glossy fresh meadow-green wild-rose foliage (つやのない薄く柔らかな葉)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eef2dc'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.14,
    specularColor: new THREE.Color('#dce6b4'),
    reflectivity: 0.14,
    sheen: 0.24,
    sheenColor: new THREE.Color('#88a84e'),
    sheenRoughness: 0.84,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ebf4d8'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.009,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.02,
    clearcoatRoughness: 0.72,
    reflectivity: 0.16,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eaf4d6'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.015,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    reflectivity: 0.14,
    sheen: 0.26,
    sheenColor: new THREE.Color('#d2e4bc'),
    sheenRoughness: 0.84,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#7a4834'),
    roughness: 0.54,
    metalness: 0.02,
    clearcoat: 0.08,
    clearcoatRoughness: 0.56,
  });
  materials.push(thornMaterial);

  // Delicate luminous cream-gold filaments radiating around the central pistil
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f7d86e'),
    emissive: new THREE.Color('#8a5808'),
    emissiveIntensity: 0.24,
    roughness: 0.54,
    metalness: 0.0,
  });
  materials.push(filamentMat);

  // Vibrant golden-yellow / saffron pollen anthers (the unmistakable sunny eye of ノイバラ!)
  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#a45a04'),
    emissiveIntensity: 0.42,
    roughness: 0.72,
    metalness: 0.0,
    sheen: 0.58,
    sheenColor: new THREE.Color('#ffd648'),
    sheenRoughness: 0.52,
  });
  materials.push(antherMat);

  // Synstylae united central style column (合着花柱): pale creamy yellow-green
  const pistilColumnMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d8e296'),
    emissive: new THREE.Color('#4a5418'),
    emissiveIntensity: 0.16,
    roughness: 0.62,
    metalness: 0.0,
  });
  materials.push(pistilColumnMat);

  // Velvety creamy-lemon stigma cushion crowning the united style column
  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f2e27e'),
    emissive: new THREE.Color('#745208'),
    emissiveIntensity: 0.26,
    roughness: 0.68,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  // Fresh chartreuse-yellow floral nectar disc ring at center of receptacle
  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#b6cc62'),
    emissive: new THREE.Color('#465214'),
    emissiveIntensity: 0.18,
    roughness: 0.78,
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
    pistilColumnMat,
    pistilStigmaMat,
    discMat,
    dispose: () => {
      materials.forEach((m) => m.dispose());
      textureSets.forEach((t) => t.dispose());
    },
  };
}

interface NoibaraHeadLod {
  segsU: number;
  segsV: number;
  sepalSegsU: number;
  sepalSegsV: number;
  stamenCount: number;
  stigmaCount: number;
  shellCols: number;
  shellRows: number;
  lowPolyStamen: boolean;
  seedOffset?: number;
}

function buildNoibaraFlowerHead(mats: NoibaraMaterials, lod: NoibaraHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'NoibaraFlowerHead';

  const rng = mulberry32(5100 + (lod.seedOffset ?? 0));
  const petals: NoibaraPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  // 5-petal single-flowered pentamerous rosette (72 deg apart + subtle wild-rose organic jitter)
  const basePhase = rng() * Math.PI * 2;
  for (let i = 0; i < PETAL_COUNT; i++) {
    const angle = basePhase + (i / PETAL_COUNT) * Math.PI * 2 + (rng() - 0.5) * 0.075;
    const notchStrength = 0.11 + rng() * 0.035;
    const geo = createNoibaraPetalGeometry(i, notchStrength, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `NoibaraPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      angle,
      widthScale: 0.94 + rng() * 0.12,
      heightScale: 0.94 + rng() * 0.12,
      notchStrength,
      twistSign: 1,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 1.9 + rng() * 1.1,
      ruffleAmp: 0.018 + rng() * 0.012,
      tiltJitter: (rng() - 0.5) * 0.09,
      radialJitter: (rng() - 0.5) * 0.005,
      asymBias: (rng() - 0.5) * 0.5,
      segsU,
      segsV,
    });
  }

  // Slender ovoid-ellipsoid receptacle
  const receptacleProfile = getNoibaraReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 14 : 26);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  // Fresh yellow-green floral disc ring at the throat of the single flower
  const discProfile = [
    new THREE.Vector2(0.0, 0.036),
    new THREE.Vector2(0.06, 0.044),
    new THREE.Vector2(0.145, 0.05),
    new THREE.Vector2(0.185, 0.025),
    new THREE.Vector2(0.17, -0.015),
    new THREE.Vector2(0.0, -0.015),
  ];
  const discGeo = new THREE.LatheGeometry(discProfile, lod.lowPolyStamen ? 14 : 24);
  discGeo.computeVertexNormals();
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  flowerHead.add(discMesh);

  // === Centerpiece of a Single Rose: Radiant Golden Stamen Crown + Synstylae United Pistil ===
  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  // Synstylae united central style column (合着花柱) rising cleanly from the disc center
  const columnGeo = new THREE.CylinderGeometry(
    0.034,
    0.044,
    1.0,
    lod.lowPolyStamen ? 6 : 12
  );
  columnGeo.translate(0, 0.5, 0);
  geometries.push(columnGeo);
  const columnInst = new THREE.InstancedMesh(columnGeo, mats.pistilColumnMat, 1);
  columnInst.name = 'UnitedPistilColumn';
  stamenGroup.add(columnInst);

  // Compact cushion of pale creamy-lemon stigmas crowning the united style column
  const STIGMA_COUNT = lod.stigmaCount;
  const stigmaSpecs: StigmaSpec[] = [];
  for (let i = 0; i < STIGMA_COUNT; i++) {
    const frac = i / Math.max(1, STIGMA_COUNT);
    stigmaSpecs.push({
      angle: i * GOLDEN_ANGLE,
      radius: Math.sqrt(frac) * 0.044,
      heightOffset: (1 - frac) * 0.026 + (rng() - 0.5) * 0.012,
      scale: 0.78 + rng() * 0.36,
    });
  }
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.022, 0)
    : new THREE.SphereGeometry(0.02, 8, 6);
  stigmaGeo.scale(1.12, 0.78, 1.12);
  geometries.push(stigmaGeo);
  const stigmaInst = new THREE.InstancedMesh(stigmaGeo, mats.pistilStigmaMat, STIGMA_COUNT);
  stigmaInst.name = 'PistilStigmas';
  stamenGroup.add(stigmaInst);

  // Abundant radiating golden stamens arranged in concentric rings around the floral disc
  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.16,
      ringFrac: frac,
      height: lerp(0.24, 0.42, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.16,
      swayJitter: (rng() - 0.5) * 0.1,
      antherScale: (lod.lowPolyStamen ? 1.18 : 1.0) * (0.85 + rng() * 0.3),
      colorShade: rng(),
    });
  }

  const filamentGeo = createArchedFilamentGeometry(lod.lowPolyStamen);
  geometries.push(filamentGeo);

  // Plump versatile bilobed golden anther (slightly elongated horizontally like real rose anthers!)
  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.032, 0)
    : new THREE.CapsuleGeometry(0.0185, 0.028, 5, 8);
  antherGeo.rotateZ(Math.PI * 0.5);
  antherGeo.scale(1.08, 0.86, 0.94);
  geometries.push(antherGeo);

  const filamentInst = new THREE.InstancedMesh(filamentGeo, mats.filamentMat, STAMEN_COUNT);
  filamentInst.name = 'StamenFilaments';
  stamenGroup.add(filamentInst);

  const antherInst = new THREE.InstancedMesh(antherGeo, mats.antherMat, STAMEN_COUNT);
  antherInst.name = 'StamenAnthers';
  const tmpColor = new THREE.Color();
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const s = stamenSpecs[i].colorShade;
    const outerWarm = stamenSpecs[i].ringFrac;
    // Bright sunny lemon-gold on inner stamens warming to rich saffron-gold on outer ring!
    tmpColor.setRGB(
      lerp(0.98, 1.0, s),
      lerp(0.76, 0.56, outerWarm * 0.65 + s * 0.35),
      lerp(0.14, 0.04, outerWarm * 0.55 + s * 0.45),
      THREE.SRGBColorSpace
    );
    antherInst.setColorAt(i, tmpColor);
  }
  if (antherInst.instanceColor) antherInst.instanceColor.needsUpdate = true;
  stamenGroup.add(antherInst);

  // 5 alternating lanceolate sepals (positioned neatly between the 5 white petals!)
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
      widthScale: 0.92 + rng() * 0.16,
      curlJitter: (rng() - 0.5) * 0.16,
      hasBarbs: i % 2 === 0 || i === 1,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.14, lod.shellCols, lod.shellRows, -0.45, 1.25);
  const flowerCollisionMeshes: THREE.Mesh[] = [
    receptacleMesh,
    ...petals.map((p) => p.mesh),
    ...sepals.map((s) => s.mesh),
  ];

  const dummyPos = new THREE.Vector3();
  const dummyTip = new THREE.Vector3();
  const dummyQuat = new THREE.Quaternion();
  const dummyScale = new THREE.Vector3();
  const dummyMat = new THREE.Matrix4();
  const yUp = new THREE.Vector3(0, 1, 0);
  const qSpinY = new THREE.Quaternion();
  const qTiltX = new THREE.Quaternion();
  const localTip = new THREE.Vector3();

  function updateStamensAndPistils(bloom: number, buffer: SphericalShellBuffer): number {
    const reveal = smoothstep(0.08, 0.48, bloom);
    const fullSpread = smoothstep(0.24, 1.0, bloom);
    let clampedCount = 0;

    // Visible as soon as the 5 white petals part into a cup!
    stamenGroup.visible = bloom > 0.06;

    // United central style column
    const colHeight = lerp(0.14, 0.25, reveal);
    dummyPos.set(0, 0.038, 0);
    dummyQuat.identity();
    dummyScale.set(1, colHeight, 1);
    dummyMat.compose(dummyPos, dummyQuat, dummyScale);
    columnInst.setMatrixAt(0, dummyMat);
    columnInst.instanceMatrix.needsUpdate = true;

    // Stigma cushion cluster on top of the united column
    const stigmaBaseY = 0.038 + colHeight;
    for (let i = 0; i < STIGMA_COUNT; i++) {
      const sg = stigmaSpecs[i];
      const rad = sg.radius * lerp(0.7, 1.05, reveal);
      dummyPos.set(
        Math.sin(sg.angle) * rad,
        stigmaBaseY + sg.heightOffset * lerp(0.65, 1.0, reveal),
        Math.cos(sg.angle) * rad
      );
      dummyQuat.identity();
      dummyScale.setScalar(sg.scale * lerp(0.65, 1.0, reveal));
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }
    stigmaInst.instanceMatrix.needsUpdate = true;

    // Radiating golden stamen crown
    const heightScale = lerp(0.54, 1.04, smoothstep(0.06, 0.72, bloom));
    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.064, 0.158, sp.ringFrac) * lerp(0.76, 1.0, reveal);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.044;

      // Inner stamens stand softly angled; outer stamens fan into a radiant wide golden halo!
      const targetLean = lerp(0.24, 0.94, Math.pow(sp.ringFrac, 0.85)) + sp.leanJitter;
      const lean = lerp(0.06, targetLean, lerp(reveal * 0.55, 1.0, fullSpread));
      const dirAngle = sp.angle + sp.swayJitter;

      let len = sp.height * heightScale;

      // Orient arched filament so its outward bow (+Z local) points radially outward along dirAngle
      qSpinY.setFromAxisAngle(yUp, dirAngle);
      qTiltX.setFromAxisAngle(new THREE.Vector3(1, 0, 0), lean);
      dummyQuat.copy(qSpinY).multiply(qTiltX);

      // Compute exact arched tip position (local tip of arched filament is (0, 1.0, 0.12) * len)
      localTip.set(0, len, 0.12 * len).applyQuaternion(dummyQuat);
      dummyTip.set(bx + localTip.x, by + localTip.y, bz + localTip.z);

      // Keep anthers cleanly inside the bud shell while petals are still half-closed
      if (bloom < 0.45) {
        const innerBound = buffer.sampleMinRho(dummyTip.x, dummyTip.y, dummyTip.z, 1);
        if (innerBound < 1e5) {
          const tipRad = buffer.getPointRadius(dummyTip.x, dummyTip.y, dummyTip.z);
          const maxAllowed = Math.max(0.03, innerBound - 0.018);
          if (tipRad > maxAllowed) {
            const shrink = Math.max(0.35, maxAllowed / tipRad);
            len *= shrink;
            localTip.set(0, len, 0.12 * len).applyQuaternion(dummyQuat);
            dummyTip.set(bx + localTip.x, by + localTip.y, bz + localTip.z);
            clampedCount++;
          }
        }
      }

      dummyPos.set(bx, by, bz);
      dummyScale.set(1, len, 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      filamentInst.setMatrixAt(i, dummyMat);

      // Versatile bilobed golden anther perched gracefully crosswise on the filament tip
      const aScale = sp.antherScale * lerp(0.55, 1.02, smoothstep(0.08, 0.52, bloom));
      dummyScale.setScalar(aScale);
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    shellBuffer.setMode(b < 0.48 ? 'cylindrical' : 'spherical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateNoibaraPetalGeometry(p, b);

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
          b < 0.48 ? 0.005 : 0.004,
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
          true,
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
        0.42,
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

/** Creates the shared potted-mode flower-head kit for Rosa multiflora (ノイバラ). */
export function createNoibaraPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createNoibaraMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildNoibaraFlowerHead(mats, {
        segsU: 10,
        segsV: 6,
        sepalSegsU: 4,
        sepalSegsV: 7,
        stamenCount: 24,
        stigmaCount: 6,
        shellCols: 72,
        shellRows: 56,
        lowPolyStamen: true,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.55
      );
    },
    dispose: mats.dispose,
  };
}

interface CutPanicleBloom {
  head: ReturnType<typeof buildNoibaraFlowerHead>;
  stageMode: 'hero' | 'open' | 'cup' | 'bud';
}

/** Builds a smoothly tapered cane/stem tube along a CatmullRomCurve3 (zero abrupt step at panicle!). */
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

    // Smoothly taper from slender pedicel top (t=0) down into sturdy cane (t=0.25..1.0)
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
 * Generates the complete procedural Rosa multiflora (ノイバラ / 野茨) cut-branch assembly:
 * - Authentic pyramidal panicle (円錐花序) of 10 dainty 5-petal snow-white single roses & buds:
 *   * 1 high-detail hero single flower poised at (0, 0.78, 0.06) for macro closeup & top views,
 *     showcasing the 5 heart-notched white petals, radiant golden stamen crown, and Synstylae
 *     united central pistil column.
 *   * 9 companion blooms & pointed ovoid buds fanning naturally on slender branching pedicels.
 * - True botanical leaf-to-flower scale: large matte light-green 5- and 7-leaflet compound leaves
 *   with comb-fringed pectinate stipules (櫛歯状托葉), where EACH individual leaflet is larger
 *   than an individual 2 cm flower!
 */
export function buildNoibaraRose(
  maxAnisotropy = 8,
  initialBloom = 0.72
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'NoibaraRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createNoibaraMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const panicleBlooms: CutPanicleBloom[] = [];
  const flowerCollisionMeshes: THREE.Mesh[] = [];
  const panicleGroup = new THREE.Group();
  panicleGroup.name = 'NoibaraPanicleGroup';
  group.add(panicleGroup);

  // === Hero Single Blossom (true botanical 2.2 cm極小輪 scale vs full-size 7-leaflet foliage!) ===
  // Scale = 0.30 -> flower diameter ~0.64 units (~2.2 cm at 1 cm = 0.29 u unified cut scale!)
  const heroHead = buildNoibaraFlowerHead(mats, {
    segsU: 30,
    segsV: 18,
    sepalSegsU: 8,
    sepalSegsV: 14,
    stamenCount: 68,
    stigmaCount: 14,
    shellCols: 144,
    shellRows: 112,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  heroHead.flowerHead.scale.setScalar(0.3);
  heroHead.flowerHead.position.set(0.0, 0.62, 0.05);
  heroHead.flowerHead.rotation.set(0.24, 0.18, -0.05);
  heroHead.flowerHead.updateMatrix();
  panicleGroup.add(heroHead.flowerHead);
  panicleBlooms.push({ head: heroHead, stageMode: 'hero' });
  flowerCollisionMeshes.push(...heroHead.flowerCollisionMeshes);

  const heroJoin = new THREE.Vector3(0, -0.54, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Main Slender Arching Wild-Rose Cane (tapers seamlessly right into the hero receptacle!) ===
  const stemCurve = new THREE.CatmullRomCurve3([
    heroJoin,
    new THREE.Vector3(0.0, 0.18, 0.01),
    new THREE.Vector3(-0.02, -0.45, -0.02),
    new THREE.Vector3(-0.08, -1.52, 0.03),
    new THREE.Vector3(-0.18, -2.75, 0.1),
    new THREE.Vector3(-0.24, -4.15, 0.14),
  ]);
  const stemRadius = 0.052;
  const stemGeo = createTaperedStemGeometry(stemCurve, 0.022, stemRadius, 56, 14);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#a4b882', roughness: 0.86 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Pyramidal Panicle (円錐花序) Companion Blooms & Pointed Ovoid Buds ===
  const companionSpecs: {
    attachT: number;
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    scale: number;
    stageMode: 'open' | 'cup' | 'bud';
    seedOffset: number;
  }[] = [
    // Upper crown companions flanking the hero blossom
    {
      attachT: 0.08,
      pos: new THREE.Vector3(-0.54, 0.72, -0.24),
      dir: new THREE.Vector3(-0.42, 0.86, 0.28).normalize(),
      scale: 0.27,
      stageMode: 'open',
      seedOffset: 11,
    },
    {
      attachT: 0.09,
      pos: new THREE.Vector3(0.52, 0.58, -0.28),
      dir: new THREE.Vector3(0.45, 0.84, 0.3).normalize(),
      scale: 0.27,
      stageMode: 'open',
      seedOffset: 22,
    },
    {
      attachT: 0.07,
      pos: new THREE.Vector3(0.14, 0.86, -0.4),
      dir: new THREE.Vector3(0.16, 0.9, 0.4).normalize(),
      scale: 0.25,
      stageMode: 'cup',
      seedOffset: 33,
    },
    // Mid-panicle radiant white sprays (forking upward gracefully at acute botanical angles!)
    {
      attachT: 0.16,
      pos: new THREE.Vector3(-0.7, 0.3, 0.26),
      dir: new THREE.Vector3(-0.56, 0.72, 0.4).normalize(),
      scale: 0.28,
      stageMode: 'open',
      seedOffset: 44,
    },
    {
      attachT: 0.17,
      pos: new THREE.Vector3(0.66, 0.28, 0.28),
      dir: new THREE.Vector3(0.54, 0.74, 0.4).normalize(),
      scale: 0.28,
      stageMode: 'open',
      seedOffset: 55,
    },
    {
      attachT: 0.14,
      pos: new THREE.Vector3(-0.26, 0.48, -0.64),
      dir: new THREE.Vector3(-0.22, 0.84, -0.5).normalize(),
      scale: 0.26,
      stageMode: 'open',
      seedOffset: 66,
    },
    {
      attachT: 0.19,
      pos: new THREE.Vector3(0.34, 0.12, -0.58),
      dir: new THREE.Vector3(0.36, 0.76, -0.54).normalize(),
      scale: 0.25,
      stageMode: 'cup',
      seedOffset: 77,
    },
    // Lower panicle dainty opening cups & tight pointed ovoid buds (showing botanical progression!)
    {
      attachT: 0.22,
      pos: new THREE.Vector3(-0.44, -0.02, 0.62),
      dir: new THREE.Vector3(-0.42, 0.68, 0.6).normalize(),
      scale: 0.24,
      stageMode: 'bud',
      seedOffset: 88,
    },
    {
      attachT: 0.23,
      pos: new THREE.Vector3(0.48, 0.0, 0.64),
      dir: new THREE.Vector3(0.44, 0.66, 0.6).normalize(),
      scale: 0.25,
      stageMode: 'bud',
      seedOffset: 99,
    },
  ];

  const yUp = new THREE.Vector3(0, 1, 0);
  const qAlign = new THREE.Quaternion();
  const qSpin = new THREE.Quaternion();

  companionSpecs.forEach((cs, idx) => {
    const compHead = buildNoibaraFlowerHead(mats, {
      segsU: 16,
      segsV: 10,
      sepalSegsU: 5,
      sepalSegsV: 10,
      stamenCount: 34,
      stigmaCount: 8,
      shellCols: 88,
      shellRows: 68,
      lowPolyStamen: false,
      seedOffset: cs.seedOffset,
    });

    qAlign.setFromUnitVectors(yUp, cs.dir);
    qSpin.setFromAxisAngle(yUp, idx * 1.37);
    qAlign.multiply(qSpin);

    compHead.flowerHead.scale.setScalar(cs.scale);
    compHead.flowerHead.position.copy(cs.pos);
    compHead.flowerHead.quaternion.copy(qAlign);
    compHead.flowerHead.updateMatrix();
    panicleGroup.add(compHead.flowerHead);

    panicleBlooms.push({ head: compHead, stageMode: cs.stageMode });
    // Only the lowest panicle blooms can ever reach the upper compound leaf;
    // keeping collision meshes minimal makes bloom dragging & leaf resolution 10x faster!
    if (cs.pos.y < 0.35) {
      flowerCollisionMeshes.push(...compHead.flowerCollisionMeshes);
    }

    // Gracefully rising Y-fork panicle pedicel linking cane to companion receptacle
    const startPt = stemCurve.getPoint(cs.attachT);
    const joinPt = new THREE.Vector3(0, -0.54, 0).applyMatrix4(compHead.flowerHead.matrix);
    const midPt = startPt
      .clone()
      .lerp(joinPt, 0.46)
      .add(new THREE.Vector3((joinPt.x - startPt.x) * 0.08, 0.09, (joinPt.z - startPt.z) * 0.08));
    const pedCurve = new THREE.CatmullRomCurve3([startPt, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 12, 0.017, 7, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `PaniclePedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);
  });

  // === Slender Wild-Rose Prickles (including paired sub-stipular prickles!) ===
  const thornGeo = createWildPrickleGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.25, angle: 0.72, scale: 0.78 },
    { t: 0.25, angle: 1.55, scale: 0.76 }, // paired beneath upper leaf node!
    { t: 0.37, angle: -1.15, scale: 0.84 },
    { t: 0.49, angle: 2.55, scale: 0.88 },
    { t: 0.49, angle: 3.35, scale: 0.85 }, // paired beneath mid 7-leaflet node!
    { t: 0.62, angle: 0.35, scale: 0.9 },
    { t: 0.75, angle: -1.55, scale: 0.92 },
    { t: 0.75, angle: -0.78, scale: 0.88 }, // paired beneath lower 7-leaflet node!
    { t: 0.88, angle: 1.9, scale: 0.86 },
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
    thorn.name = `Prickle_${idx}`;
    thorn.position.copy(pt).addScaledVector(radialDir, stemRadius * 0.88);
    const basis = new THREE.Matrix4().makeBasis(radialDir, axis, zAxis);
    thorn.quaternion.setFromRotationMatrix(basis);
    thorn.scale.setScalar(tp.scale);
    thorn.castShadow = true;
    thorn.receiveShadow = true;
    group.add(thorn);
  });

  // === Authentic Large Matte 5- and 7-Leaflet Compound Leaves (Leaf >> Single Flower!) ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 5 | 7;
    seed: number;
  }[] = [
    { t: 0.25, azimuth: 1.12, pitch: -0.24, scale: 0.96, leaflets: 5, seed: 5101 },
    { t: 0.49, azimuth: 2.95, pitch: -0.2, scale: 1.08, leaflets: 7, seed: 5102 },
    { t: 0.74, azimuth: -1.16, pitch: -0.18, scale: 1.02, leaflets: 7, seed: 5103 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createNoibaraCompoundLeaf(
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

  function evalCompanionBloom(globalBloom: number, mode: CutPanicleBloom['stageMode']): number {
    const b = clamp01(globalBloom);
    if (b <= 1e-4) return 0;
    switch (mode) {
      case 'hero':
        return b;
      case 'open':
        return clamp01(Math.pow(b, 0.88) * 1.04);
      case 'cup':
        return clamp01(b * 0.64);
      case 'bud':
        return clamp01(b * 0.22);
    }
  }

  function setBloom(bloom: number): void {
    currentBloom = clamp01(bloom);

    let petalAdjustments = 0;
    let petalMaxPush = 0;
    let sepalAdjustments = 0;
    let sepalMaxPush = 0;
    let stamenClamped = 0;

    for (const pb of panicleBlooms) {
      const localBloom = evalCompanionBloom(currentBloom, pb.stageMode);
      const stats = pb.head.updateHead(localBloom);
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
      panicleGroup,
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
      panicleBlooms.forEach((pb) => pb.head.dispose());
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
