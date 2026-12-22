import * as THREE from 'three';
import {
  createHamanasuLeafTextures,
  createHamanasuPetalTextures,
  createHamanasuSepalTextures,
} from './hamanasuTextures';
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

interface HamanasuPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  angle: number;
  widthScale: number;
  heightScale: number;
  notchStrength: number;
  twistSign: number;
  crepePhase: number;
  crepeFreq: number;
  crepeAmp: number;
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
  tipSplay: number;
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
  domeY: number;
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
 * Broadly obovate to obcordate (広倒卵形〜倒心形) petal silhouette for Rosa rugosa (ハマナス):
 * - Much broader, fuller, rounder cheeks than Rosa multiflora so the 5 large petals
 *   overlap generously into an opulent 7-9 cm single wild-rose saucer!
 * - Soft shallow apical notch (先端の浅い凹み) at s = 0.
 */
function evalHamanasuPetalCoords(
  s: number,
  v: number,
  notchStrength: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  // Smoothly rounded obcordate-obovate arc (no boxy/pentagonal corners!)
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.495));
  const notchDip = Math.exp(-s2 * 14.5) * notchStrength;
  const rimY = Math.max(0.14, 0.14 + 0.86 * Math.pow(cosTerm, 0.58) - notchDip);
  // Broad rounded cheeks swelling cleanly around v = 0.62..0.78 then curving softly inward to the rim
  const lobeProfile = Math.sin(s * Math.PI * 0.62) / Math.sin(Math.PI * 0.62);
  const rimX = lobeProfile * (0.86 + 0.14 * Math.cos(s * Math.PI * 0.5));

  const vEff = v * rimY;
  // Taper softly into a rounded heart-shaped upper margin while keeping generous overlapping cheeks
  const topRound = 1 - Math.pow(smoothstep(0.76, 1.0, v), 1.8) * 0.12 * s2;
  const xNorm = lerp(s * 0.14, rimX * topRound, Math.pow(v, 0.6));
  return { xNorm, vEff };
}

/**
 * Creates a single Rosa rugosa petal BufferGeometry with vertex shading that enhances
 * the vivid crimson-magenta blade, pale blush-ivory basal claw, and luminous crepe rim.
 */
function createHamanasuPetalGeometry(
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

  const toneJitter = (((petalIndex * 37) % 7) / 6 - 0.5) * 0.032;
  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const { xNorm, vEff } = evalHamanasuPetalCoords(s, v, notchStrength);
      const idx = j * cols + i;

      uvs[idx * 2] = 0.5 + xNorm * 0.48;
      uvs[idx * 2 + 1] = clamp01(vEff);

      // Neutral-luminous multiplier preserving the vivid crimson-magenta petal texture
      let r = 0.97;
      let g = 0.94;
      let b = 0.96;

      // Subtle warm creamy-white glow right at the basal claw where petals meet the stamen crown
      const clawGlow = Math.exp(-Math.pow(vEff / 0.18, 1.8));
      r = lerp(r, 1.0, clawGlow * 0.55);
      g = lerp(g, 0.98, clawGlow * 0.65);
      b = lerp(b, 0.95, clawGlow * 0.45);

      // Gentle deeper velvet shading in the lower-central throat cup
      const throatShade = Math.exp(-Math.pow((vEff - 0.28) / 0.24, 2)) * (1 - absS * 0.65);
      r *= 1 - throatShade * 0.08;
      g *= 1 - throatShade * 0.14;
      b *= 1 - throatShade * 0.06;

      // Soft airy translucency along the wavy crepe upper margin
      const rimGlow = smoothstep(0.68, 0.99, v) * (0.76 + 0.24 * (1 - absS * 0.35));
      r = lerp(r, 1.0, rimGlow * 0.35);
      g = lerp(g, 0.99, rimGlow * 0.32);
      b = lerp(b, 1.0, rimGlow * 0.35);

      r += toneJitter * 0.65;
      g += toneJitter * 0.45;
      b += toneJitter * 0.7;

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
 * Updates one of Rosa rugosa's 5 broad crepe-silk crimson-magenta petals across bloom 0 -> 1:
 * - bloom = 0.0: Plump pointed crimson-magenta ovoid bud spirally twisted inside long green sepals.
 * - bloom = 0.38: Deep luminous magenta goblet revealing the dense golden stamen crown.
 * - bloom = 0.68..0.76: Classic large 5-petal wild-rose saucer with gentle silky crepe pleats.
 * - bloom = 1.0: Generously wide-open undulating magenta petals with softly relaxed margins.
 */
function updateHamanasuPetalGeometry(petal: HamanasuPetalData, bloom: number): void {
  const {
    mesh,
    index,
    widthScale,
    heightScale,
    notchStrength,
    twistSign,
    crepePhase,
    crepeFreq,
    crepeAmp,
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

  // Broad, generous 7-9 cm single wild rose (~2.52 units normalized diameter at scale 1.0)
  const height = 1.2 * heightScale * lerp(0.78, 1.03, Math.pow(bloom, 0.65));
  const maxHalfWidth = 0.74 * widthScale * lerp(0.72, 1.02, Math.pow(bloom, 0.6));

  // Imbricate radial & vertical staggering so the 5 generous overlapping petals never Z-fight
  const imbricateLayer = index / (PETAL_COUNT - 1);
  const rBase =
    lerp(0.135, 0.21, openCurve) + imbricateLayer * lerp(0.032, 0.016, openCurve) + radialJitter;
  const yBase = lerp(0.055, 0.034, openCurve) - imbricateLayer * lerp(0.008, 0.014, openCurve);

  // Spine tilt: sleek pointed spiral bud -> deep cupped bowl -> wide radiant saucer -> relaxed flat
  const budTilt = 0.14 + imbricateLayer * 0.042;
  const saucerTilt = 1.22;
  const fullTilt = 1.5;
  const tilt =
    lerp(lerp(budTilt, saucerTilt, openCurve), fullTilt, wideFlare) +
    tiltJitter * (0.25 + 0.75 * bloom);

  // Full-bodied bud belly easing into a graceful bowl base
  const bellyBulgeAngle = lerp(0.32, 0.05, openCurve);

  // Smooth pointed bud hug -> graceful shallow bowl concavity -> softly open margin
  const upperInwardCup = lerp(0.96, 0.28, Math.pow(bloom, 0.64)) * (1 - wideFlare * 0.65);

  // Softly waving, slightly relaxed silk rim when wide open
  const baseLipCurl = lerp(0.0, 0.14, openCurve) + wideFlare * 0.22;

  // Transverse spoon-cup radius: tightly curved around bud -> broad gently dished saucer
  const baseCupRadius = lerp(0.26, 1.48, Math.pow(bloom, 0.74)) + wideFlare * 0.55;

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.1, 0.94, vv), 1.1);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.58, 1.0, vv), 1.45);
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

  const maxWrapAngle = lerp(1.26, 0.56, openCurve);
  const spiralBudTwist = 0.38 * twistSign * (1 - smoothstep(0.0, 0.58, bloom));

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;

      const { xNorm, vEff } = evalHamanasuPetalCoords(s, v, notchStrength);

      const fIdx = clamp01(vEff) * SPINE_SAMPLES;
      const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
      const frac = fIdx - k0;
      const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
      const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
      const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

      const normY = -Math.sin(phi);
      const normZ = Math.cos(phi);

      const cupRadius = baseCupRadius + vEff * lerp(0.06, 0.42, openCurve);
      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.84 + 0.16 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.18, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = lerp(Math.sin(thetaWrap) * cupRadius, arc, openCurve * 0.36);

      const cupVertFade = smoothstep(0.06, 0.38, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.92, 0.44, openCurve) *
        cupVertFade;

      // Tuck upper cheeks cleanly into a sleek pointed ovoid bud cone (no flat truncated top!)
      const budDomeHug = Math.pow(smoothstep(0.28, 1.0, vEff), 1.15) * (1 - openCurve) * 0.74;
      px *= 1 - budDomeHug;

      // Subtle organic asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.065;

      // Signature Rosa rugosa crepe-silk longitudinal pleats + relaxed wavy margin!
      const crepeMask = smoothstep(0.18, 0.85, vEff) * lerp(0.18, 1.0, bloom);
      const crepePleat =
        (Math.sin(s * crepeFreq + crepePhase + vEff * 2.2) * 0.65 +
          Math.sin(s * crepeFreq * 1.9 - crepePhase * 0.7 + vEff * 3.1) * 0.35) *
        crepeAmp *
        crepeMask;

      const crownEdgeMask = Math.pow(v, 1.48) * smoothstep(0.24, 0.86, vEff);
      const ripple =
        (Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.5) +
          Math.sin(s * ruffleFreq * 1.75 - rufflePhase + vEff * 2.2) * 0.36) *
        ruffleAmp *
        lerp(0.24, 1.0, bloom) *
        crownEdgeMask;

      // Soft cupping along the central apical notch
      const lobeLift =
        -Math.exp(-s2 * 9.0) * 0.022 * smoothstep(0.45, 1.0, v) * openCurve;

      const normalDisp = cupDepth + crepePleat + ripple + lobeLift;

      let finalX = px;
      let finalY = spineY + normY * normalDisp;
      let finalZ = spineZ + normZ * normalDisp;

      // Contorted bud spiral twist unwinding smoothly as the 5 broad petals unfold
      const twistAngle = spiralBudTwist * vEff + asymBias * 0.055 * vEff * openCurve;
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

/**
 * Characteristic plump oblate-globose (扁球形 / ミニトマト型の原型) Rosa rugosa hypanthium /
 * receptacle profile — visibly wider and rounder than Rosa multiflora's slender ellipsoid urn!
 */
function getHamanasuReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.58),
    new THREE.Vector2(0.11, -0.49),
    new THREE.Vector2(0.235, -0.4),
    new THREE.Vector2(0.315, -0.28),
    new THREE.Vector2(0.328, -0.17),
    new THREE.Vector2(0.295, -0.075),
    new THREE.Vector2(0.235, -0.015),
    new THREE.Vector2(0.14, 0.01),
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
 * Unmistakable long entire Rosa rugosa sepal (長い全縁の萼片・先端がわずかに葉状に広がる):
 * - Extends noticeably beyond the bud tip like graceful green tails when bloom = 0.
 * - Spreads boldly outward & slightly downward when open (unlike Rosa multiflora's
 *   sharply reflexed sepals), peeking green pointed tips between the 5 magenta petals!
 */
function updateSepalGeometry(sepal: SepalData, bloom: number): void {
  const { mesh, lengthScale, widthScale, curlJitter, tipSplay, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  // Long, prominent wild-rose sepals (~1.42 units, exceeding the bud cone & peeking out between petals!)
  const length = 1.44 * lengthScale;
  const maxHalfW = 0.145 * widthScale;

  // Upright clasping the pointed bud -> spreading cleanly BELOW the open petals (never piercing them!)
  const baseTilt = lerp(0.21, 2.04, Math.pow(bloom, 0.58));
  const extraCurl = lerp(-0.1, 0.38, smoothstep(0.08, 0.96, bloom)) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    // Broad base tapering into a slender waist, then subtly dilating into a leafy foliaceous tip!
    const mainTaper = Math.pow(1 - v, 0.96) * (0.68 + 0.42 * Math.sin(Math.pow(v, 0.6) * Math.PI * 0.85));
    const foliaceousTip =
      Math.exp(-Math.pow((v - 0.82) / 0.11, 2)) * 0.34 * tipSplay;
    const tipPinch = v > 0.94 ? (1 - v) / 0.06 : 1;
    const halfW =
      maxHalfW *
      (lerp(0.62, 1.0, baseBlend) * mainTaper + foliaceousTip) *
      tipPinch;

    // Graceful outward flare right at the protruding tail tip even in bud!
    const budTailFlare =
      smoothstep(0.66, 1.0, v) * (1 - smoothstep(0.0, 0.55, bloom)) * 0.42;
    const segAngle = baseTilt + Math.pow(v, 1.25) * extraCurl + budTailFlare;
    const sCurve = Math.sin(v * Math.PI * 1.15) * 0.036 * lerp(0.2, 1.0, bloom);

    const urnR = lerp(0.295, 0.315, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.92) * (v * length * 0.88) +
      Math.pow(v, 1.9) * lerp(-0.04, 0.1, bloom);
    const spineY =
      lerp(-0.14, -0.1, baseBlend) +
      Math.cos(segAngle * 0.96) * (v * length * 0.88) -
      Math.pow(v, 2.0) * lerp(0.0, 0.22, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.018 * (1 - v * 0.58);
      const cup = -s * s * 0.028 * (1 - v * 0.45);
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

/** Subtly arched slender stamen filament geometry (origin at base, tip at (0, 1, +0.12)). */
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

/**
 * Creates a thick, broad elliptic-rounded Rosa rugosa leaflet geometry with unmistakable
 * 3D quilted rugose relief (深く沈んだ側脈とぷっくり盛り上がったちりめんじわの脈間)
 * and softly rounded crenate-serrate margins!
 */
function createHamanasuLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 22;
  const segsV = 48;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  // Broad rounded crenate-serrate teeth (11..13 pairs matching the deep lateral veins)
  const teethCount = 11 + Math.floor(rng() * 2);
  const asym = (rng() - 0.5) * 0.024;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Fuller, broader oval-elliptic outline with a rounded-obtuse to short-acute apex
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.88) * Math.PI), 0.62);
    const tipRound = 1 - Math.pow(smoothstep(0.84, 1.0, v), 2.2) * 0.1;

    const toothMask = smoothstep(0.08, 0.18, v) * (1 - smoothstep(0.9, 0.99, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    // Softer, rounder crenate-serrate teeth than sharp modern rose teeth
    const crenate = Math.sin(frac * Math.PI);
    const serration = 1 + (crenate - 0.42) * 0.088 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipRound * serration;
    const archY = -Math.pow(v, 1.65) * length * 0.19 + Math.sin(v * Math.PI) * length * 0.042;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.28;

      // Deeply impressed central midrib V-trough
      const smoothV = Math.sqrt(s * s + 0.08) - Math.sqrt(0.08);
      const vFold = smoothV * width * 0.125 * Math.sin(v * Math.PI * 0.95);

      // Thick leathery recurved margin droop
      const marginDroop = -Math.pow(absS, 2.1) * width * 0.068 * Math.sin(v * Math.PI);

      // Authentic 3D rugose / quilted bullate surface relief aligned with lateral veins!
      const curveOffset = Math.pow(absS, 1.24) * 0.25;
      const veinPhase = (v - curveOffset) * 10.6 * Math.PI * 2;
      const latFade = smoothstep(0.04, 0.18, absS) * smoothstep(0.06, 0.18, v) * smoothstep(1.0, 0.86, v);
      const ribGroove = -Math.pow(Math.max(0, Math.cos(veinPhase)), 6) * width * 0.022 * latFade;
      const bullatePillow =
        Math.pow(Math.max(0, -Math.cos(veinPhase) * 0.5 + 0.5), 0.8) *
        (0.65 + 0.35 * Math.sin(absS * Math.PI * 5.0)) *
        width *
        0.024 *
        latFade *
        (1 - Math.pow(absS, 2.4) * 0.55);

      const py = archY + vFold + marginDroop + ribGroove + bullatePillow;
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
 * Creates Rosa rugosa's characteristic broad, leafy, entire-margined adnate stipule
 * (幅広い耳状・翼状の托葉) clasping the base of each petiole — distinct from Rosa multiflora's
 * comb-fringed stipule!
 */
function createBroadWingedStipuleGeometry(
  length: number,
  width: number,
  side: -1 | 1
): THREE.BufferGeometry {
  const segsU = 8;
  const segsV = 20;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Broad auriculate wing flaring cleanly to a pointed free ear tip at v ~ 0.85
    const wingEnv = Math.pow(Math.sin(Math.pow(v, 0.72) * Math.PI * 0.94), 0.72);
    const earFlare = Math.exp(-Math.pow((v - 0.78) / 0.18, 2)) * 0.35;
    const outerReach = width * (0.72 * wingEnv + earFlare) * (v > 0.94 ? (1 - v) / 0.06 : 1);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const px = side * u * outerReach;
      const py = Math.sin(v * Math.PI) * 0.03 * length + Math.pow(u, 1.4) * 0.028 * length;
      const pz = v * length + u * 0.14 * length * smoothstep(0.55, 1.0, v);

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
 * Builds an authentic thick glossy odd-pinnate Rosa rugosa compound leaf (5, 7, or 9 leaflets!)
 * with deeply rugose rounded-elliptic leaflets and broad leafy winged stipules.
 */
function createHamanasuCompoundLeaf(
  leafletCount: 5 | 7 | 9,
  scale: number,
  leafMat: THREE.MeshPhysicalMaterial,
  stemMat: THREE.MeshPhysicalMaterial,
  seed: number,
  disposables: THREE.BufferGeometry[]
): { group: THREE.Group; leaflets: THREE.Mesh[] } {
  const leafGroup = new THREE.Group();
  const leaflets: THREE.Mesh[] = [];
  const rng = mulberry32(seed);

  const rachisLen =
    (leafletCount === 9 ? 2.65 : leafletCount === 7 ? 2.15 : 1.52) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.14 * scale, rachisLen * 0.34),
    new THREE.Vector3(0, 0.08 * scale, rachisLen * 0.7),
    new THREE.Vector3(0, -0.14 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 20, 0.028 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  // Broad leafy adnate stipules flanking the petiole base
  for (const side of [-1, 1] as const) {
    const stipGeo = createBroadWingedStipuleGeometry(0.46 * scale, 0.2 * scale, side);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.018 * scale, 0.014 * scale, 0.04 * scale);
    stip.rotation.set(0.2, side * 0.14, side * -0.12);
    leafGroup.add(stip);
  }

  // Terminal broad-elliptic rugose leaflet
  const termGeo = createHamanasuLeafletGeometry(1.16 * scale, 0.74 * scale, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.24 + (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.07, 0);
  termLeaflet.castShadow = true;
  termLeaflet.receiveShadow = true;
  leafGroup.add(termLeaflet);
  leaflets.push(termLeaflet);

  const pairSpecs =
    leafletCount === 9
      ? [
          { t: 0.24, scale: 0.68, yaw: 1.32 },
          { t: 0.44, scale: 0.82, yaw: 1.22 },
          { t: 0.64, scale: 0.9, yaw: 1.12 },
          { t: 0.83, scale: 0.94, yaw: 1.02 },
        ]
      : leafletCount === 7
        ? [
            { t: 0.3, scale: 0.72, yaw: 1.28 },
            { t: 0.55, scale: 0.86, yaw: 1.16 },
            { t: 0.79, scale: 0.93, yaw: 1.04 },
          ]
        : [
            { t: 0.42, scale: 0.78, yaw: 1.22 },
            { t: 0.74, scale: 0.9, yaw: 1.06 },
          ];

  pairSpecs.forEach((ps, pairIdx) => {
    const pt = rachisCurve.getPoint(ps.t);
    for (const side of [-1, 1]) {
      const lGeo = createHamanasuLeafletGeometry(
        1.04 * scale * ps.scale,
        0.66 * scale * ps.scale,
        seed + 30 + pairIdx * 11 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.026 * scale, pt.y, pt.z);
      leaflet.rotation.order = 'YXZ';
      leaflet.rotation.y = side * (ps.yaw + (rng() - 0.5) * 0.1);
      leaflet.rotation.x = 0.2 + (rng() - 0.5) * 0.07;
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
 * Creates Rosa rugosa's unmistakable straight slender needle-like prickle (針状の真っすぐなトゲ):
 * Unlike hooked modern rose thorns, Hamanasu stems bristle densely with straight,
 * finely tapered needle spines of varying lengths mixed with fine stiff bristles!
 */
export function createHamanasuNeedlePrickleGeometry(): THREE.BufferGeometry {
  const segsU = 7;
  const segsV = 6;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Slight conical base flare tapering smoothly into a razor-fine straight needle
    const baseFlare = Math.exp(-v * 6.5) * 0.45;
    const radiusFactor = Math.pow(1 - v, 1.15) * (1 + baseFlare);
    const radY = 0.017 * radiusFactor;
    const radZ = 0.015 * radiusFactor;
    const cx = v * 0.165;
    // Very slight natural downward inclination (~6 deg), straight rather than hooked!
    const cy = -v * 0.018;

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

interface HamanasuMaterials {
  petalMaterial: THREE.MeshPhysicalMaterial;
  leafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  sepalMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  filamentMat: THREE.MeshPhysicalMaterial;
  antherMat: THREE.MeshPhysicalMaterial;
  stigmaBaseMat: THREE.MeshPhysicalMaterial;
  stigmaMat: THREE.MeshPhysicalMaterial;
  discMat: THREE.MeshStandardMaterial;
  dispose: () => void;
}

function createHamanasuMaterials(maxAnisotropy: number): HamanasuMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createHamanasuPetalTextures(maxAnisotropy);
  const sepalTextures = createHamanasuSepalTextures(maxAnisotropy);
  const leafTextures = createHamanasuLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // Vivid crimson-magenta crepe-silk single wild-rose petal material
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.024,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    emissive: new THREE.Color('#6b0c34'),
    emissiveIntensity: 0.055,
    sheen: 0.44,
    sheenColor: new THREE.Color('#ffa2d0'),
    sheenRoughness: 0.56,
    clearcoat: 0.02,
    clearcoatRoughness: 0.72,
    side: THREE.DoubleSide,
  });
  materials.push(petalMaterial);

  // Authentic thick, intensely glossy deeply-wrinkled (rugose) coastal foliage!
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f4f9ea'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.036,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.44,
    clearcoatRoughness: 0.24,
    specularIntensity: 0.68,
    specularColor: new THREE.Color('#e2f2d2'),
    reflectivity: 0.52,
    sheen: 0.14,
    sheenColor: new THREE.Color('#6aa03e'),
    sheenRoughness: 0.62,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  // Sturdy pubescent pale-olive to brownish-green Hamanasu cane
  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dde8c6'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.014,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    reflectivity: 0.12,
    sheen: 0.24,
    sheenColor: new THREE.Color('#d2ccb8'),
    sheenRoughness: 0.88,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  // Velvety pubescent sage-green elongated calyx sepals
  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eef6dc'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.02,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    reflectivity: 0.14,
    sheen: 0.34,
    sheenColor: new THREE.Color('#dce6cc'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  // Pale tan / straw-brown to warm russet straight needle prickles (characteristic of Rosa rugosa!)
  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#c2a47e'),
    roughness: 0.62,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.66,
  });
  materials.push(thornMaterial);

  // Bright pale-lemon / warm cream-gold filaments radiating abundantly from the center
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#fae27e'),
    emissive: new THREE.Color('#7a5206'),
    emissiveIntensity: 0.22,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(filamentMat);

  // Radiant golden-yellow / buttercup pollen anthers contrasting vividly with crimson-magenta petals!
  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#9c6204'),
    emissiveIntensity: 0.38,
    roughness: 0.72,
    metalness: 0.0,
    sheen: 0.58,
    sheenColor: new THREE.Color('#ffe056'),
    sheenRoughness: 0.5,
  });
  materials.push(antherMat);

  // Velvety creamy-ivory to pale yellow-green central dome of free pubescent styles (離生花柱のドーム状柱頭群)
  const stigmaBaseMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ebe4a8'),
    emissive: new THREE.Color('#5a5018'),
    emissiveIntensity: 0.16,
    roughness: 0.84,
    metalness: 0.0,
    sheen: 0.48,
    sheenColor: new THREE.Color('#fffbe0'),
    sheenRoughness: 0.76,
  });
  materials.push(stigmaBaseMat);

  // Plump velvety pale-cream / butter-ivory clustered stigmas forming the central boss
  const stigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f7ecb0'),
    emissive: new THREE.Color('#6e5814'),
    emissiveIntensity: 0.22,
    roughness: 0.78,
    metalness: 0.0,
    sheen: 0.42,
    sheenColor: new THREE.Color('#fffce6'),
    sheenRoughness: 0.7,
  });
  materials.push(stigmaMat);

  // Broad yellowish-green floral disc surrounding the central stigma cushion
  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#c2d06e'),
    emissive: new THREE.Color('#485214'),
    emissiveIntensity: 0.16,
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
    stigmaBaseMat,
    stigmaMat,
    discMat,
    dispose: () => {
      materials.forEach((m) => m.dispose());
      textureSets.forEach((t) => t.dispose());
    },
  };
}

interface HamanasuHeadLod {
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

function buildHamanasuFlowerHead(mats: HamanasuMaterials, lod: HamanasuHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'HamanasuFlowerHead';

  const rng = mulberry32(6100 + (lod.seedOffset ?? 0));
  const petals: HamanasuPetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  // 5 broad, softly ruffled crimson-magenta petals in a pentamerous rosette
  const basePhase = rng() * Math.PI * 2;
  for (let i = 0; i < PETAL_COUNT; i++) {
    const angle = basePhase + (i / PETAL_COUNT) * Math.PI * 2 + (rng() - 0.5) * 0.07;
    const notchStrength = 0.085 + rng() * 0.032;
    const geo = createHamanasuPetalGeometry(i, notchStrength, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `HamanasuPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      angle,
      widthScale: 0.95 + rng() * 0.1,
      heightScale: 0.95 + rng() * 0.1,
      notchStrength,
      twistSign: 1,
      crepePhase: rng() * Math.PI * 2,
      crepeFreq: 6.2 + rng() * 2.4,
      crepeAmp: 0.015 + rng() * 0.008,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 2.1 + rng() * 1.1,
      ruffleAmp: 0.028 + rng() * 0.016,
      tiltJitter: (rng() - 0.5) * 0.085,
      radialJitter: (rng() - 0.5) * 0.006,
      asymBias: (rng() - 0.5) * 0.45,
      segsU,
      segsV,
    });
  }

  // Plump oblate-globose (扁球形) Hamanasu receptacle — the future mini-tomato rose hip!
  const receptacleProfile = getHamanasuReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 14 : 28);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  // Broad floral nectar disc ring crowning the plump receptacle
  const discProfile = [
    new THREE.Vector2(0.0, 0.042),
    new THREE.Vector2(0.11, 0.052),
    new THREE.Vector2(0.225, 0.055),
    new THREE.Vector2(0.275, 0.024),
    new THREE.Vector2(0.24, -0.015),
    new THREE.Vector2(0.0, -0.015),
  ];
  const discGeo = new THREE.LatheGeometry(discProfile, lod.lowPolyStamen ? 14 : 24);
  discGeo.computeVertexNormals();
  geometries.push(discGeo);
  const discMesh = new THREE.Mesh(discGeo, mats.discMat);
  discMesh.name = 'NectarDisc';
  flowerHead.add(discMesh);

  // === Centerpiece of Rosa rugosa: Abundant Golden Stamen Crown + Broad Creamy Stigma Dome ===
  // Botanically distinct from Rosa multiflora: Rosa rugosa (Sect. Rosa) has FREE styles forming
  // a broad, low, velvety-hairy creamy-ivory dome/boss blocking the hypanthium mouth!
  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  // Low broad velvety dome base of tightly packed free styles
  const domeGeo = new THREE.SphereGeometry(
    0.135,
    lod.lowPolyStamen ? 8 : 16,
    lod.lowPolyStamen ? 6 : 10,
    0,
    Math.PI * 2,
    0,
    Math.PI * 0.56
  );
  domeGeo.scale(1.0, 0.68, 1.0);
  geometries.push(domeGeo);
  const domeInst = new THREE.InstancedMesh(domeGeo, mats.stigmaBaseMat, 1);
  domeInst.name = 'FreePistilDome';
  stamenGroup.add(domeInst);

  // Dense cushion of creamy-ivory stigmas studding the broad dome (離生花柱の柱頭群)
  const STIGMA_COUNT = lod.stigmaCount;
  const stigmaSpecs: StigmaSpec[] = [];
  for (let i = 0; i < STIGMA_COUNT; i++) {
    const frac = (i + 0.35) / Math.max(1, STIGMA_COUNT);
    const r = Math.sqrt(frac) * 0.125;
    const domeY = Math.sqrt(Math.max(0, 1 - (r / 0.145) * (r / 0.145))) * 0.095;
    stigmaSpecs.push({
      angle: i * GOLDEN_ANGLE,
      radius: r,
      domeY: domeY + (rng() - 0.5) * 0.012,
      scale: 0.78 + rng() * 0.4,
    });
  }
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.028, 0)
    : new THREE.SphereGeometry(0.024, 8, 6);
  stigmaGeo.scale(1.12, 0.82, 1.12);
  geometries.push(stigmaGeo);
  const stigmaInst = new THREE.InstancedMesh(stigmaGeo, mats.stigmaMat, STIGMA_COUNT);
  stigmaInst.name = 'PistilStigmas';
  stamenGroup.add(stigmaInst);

  // Abundant radiating golden stamens (100+ in hero!) arranged in dense concentric rings
  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.14,
      ringFrac: frac,
      height: lerp(0.26, 0.48, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.16,
      swayJitter: (rng() - 0.5) * 0.1,
      antherScale: (lod.lowPolyStamen ? 1.2 : 1.04) * (0.85 + rng() * 0.3),
      colorShade: rng(),
    });
  }

  const filamentGeo = createArchedFilamentGeometry(lod.lowPolyStamen);
  geometries.push(filamentGeo);

  // Plump versatile bilobed golden anther
  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.036, 0)
    : new THREE.CapsuleGeometry(0.02, 0.032, 5, 8);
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
    // Luminous buttercup-yellow to rich warm golden pollen contrasting against crimson-magenta!
    tmpColor.setRGB(
      lerp(0.99, 1.0, s),
      lerp(0.84, 0.66, outerWarm * 0.6 + s * 0.4),
      lerp(0.22, 0.06, outerWarm * 0.55 + s * 0.45),
      THREE.SRGBColorSpace
    );
    antherInst.setColorAt(i, tmpColor);
  }
  if (antherInst.instanceColor) antherInst.instanceColor.needsUpdate = true;
  stamenGroup.add(antherInst);

  // 5 long alternating lanceolate-caudate sepals peeking between the 5 magenta petals!
  const sepals: SepalData[] = [];
  for (let i = 0; i < 5; i++) {
    const angle = basePhase + ((i + 0.5) / 5) * Math.PI * 2 + (rng() - 0.5) * 0.045;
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
      tipSplay: 0.78 + rng() * 0.42,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.18, lod.shellCols, lod.shellRows, -0.5, 1.55);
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
  const xAxis = new THREE.Vector3(1, 0, 0);
  const qSpinY = new THREE.Quaternion();
  const qTiltX = new THREE.Quaternion();
  const localTip = new THREE.Vector3();

  function updateStamensAndPistils(bloom: number, buffer: SphericalShellBuffer): number {
    const reveal = smoothstep(0.08, 0.48, bloom);
    const fullSpread = smoothstep(0.24, 1.0, bloom);
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.06;

    // Broad low central dome of free pubescent styles
    const domeScale = lerp(0.76, 1.04, reveal);
    dummyPos.set(0, 0.044, 0);
    dummyQuat.identity();
    dummyScale.set(domeScale, domeScale, domeScale);
    dummyMat.compose(dummyPos, dummyQuat, dummyScale);
    domeInst.setMatrixAt(0, dummyMat);
    domeInst.instanceMatrix.needsUpdate = true;

    // Creamy-ivory stigma boss studding the central dome
    for (let i = 0; i < STIGMA_COUNT; i++) {
      const sg = stigmaSpecs[i];
      const rad = sg.radius * domeScale;
      dummyPos.set(
        Math.sin(sg.angle) * rad,
        0.046 + sg.domeY * domeScale,
        Math.cos(sg.angle) * rad
      );
      dummyQuat.identity();
      dummyScale.setScalar(sg.scale * lerp(0.7, 1.02, reveal));
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }
    stigmaInst.instanceMatrix.needsUpdate = true;

    // Abundant radiating golden stamen halo
    const heightScale = lerp(0.56, 1.04, smoothstep(0.06, 0.72, bloom));
    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.138, 0.245, sp.ringFrac) * lerp(0.8, 1.0, reveal);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.048;

      const targetLean = lerp(0.24, 0.98, Math.pow(sp.ringFrac, 0.84)) + sp.leanJitter;
      const lean = lerp(0.08, targetLean, lerp(reveal * 0.55, 1.0, fullSpread));
      const dirAngle = sp.angle + sp.swayJitter;

      let len = sp.height * heightScale;

      qSpinY.setFromAxisAngle(yUp, dirAngle);
      qTiltX.setFromAxisAngle(xAxis, lean);
      dummyQuat.copy(qSpinY).multiply(qTiltX);

      localTip.set(0, len, 0.12 * len).applyQuaternion(dummyQuat);
      dummyTip.set(bx + localTip.x, by + localTip.y, bz + localTip.z);

      if (bloom < 0.45) {
        const innerBound = buffer.sampleMinRho(dummyTip.x, dummyTip.y, dummyTip.z, 1);
        if (innerBound < 1e5) {
          const tipRad = buffer.getPointRadius(dummyTip.x, dummyTip.y, dummyTip.z);
          const maxAllowed = Math.max(0.04, innerBound - 0.02);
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

      const aScale = sp.antherScale * lerp(0.58, 1.02, smoothstep(0.08, 0.52, bloom));
      dummyScale.setScalar(aScale);
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(xAxis, 0.35));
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
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.01);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateHamanasuPetalGeometry(p, b);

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
          b < 0.48 ? 0.006 : 0.005,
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

/** Creates the shared potted-mode flower-head kit for Rosa rugosa (ハマナス). */
export function createHamanasuPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createHamanasuMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildHamanasuFlowerHead(mats, {
        segsU: 12,
        segsV: 8,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 38,
        stigmaCount: 12,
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
        -0.56
      );
    },
    dispose: mats.dispose,
  };
}

interface CutClusterBloom {
  head: ReturnType<typeof buildHamanasuFlowerHead>;
  stageMode: 'hero' | 'cup' | 'bud';
}

/** Smoothly tapered sturdy cane tube linking the main flower receptacle seamlessly to the cut stem. */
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

    const taperT = smoothstep(0.0, 0.3, t);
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
 * Generates the complete procedural Rosa rugosa (ハマナス / 浜茄子) cut-branch assembly:
 * - Authentic 1-to-3-flowered terminal spray:
 *   * 1 grand high-detail crimson-magenta 5-petal single rose centered at (0, 0.72, 0.05),
 *     highlighting silky crepe-wrinkled broad petals, 104 golden stamens, a broad creamy
 *     free-style stigma dome, oblate-globose receptacle, and 5 long leafy-tipped sepals!
 *   * 2 companion buds (one half-opening magenta goblet + one tight long-sepaled bud) on
 *     short stout lateral pedicels.
 * - Bristling cane densely clothed in ~180 straight needle-like prickles & fine bristles
 *   of mixed sizes (ハマナス特有の密生する針状トゲ!).
 * - Thick, deeply wrinkled (rugose), intensely glossy 5-, 7-, and 9-leaflet compound leaves
 *   with broad leafy winged stipules.
 */
export function buildHamanasuRose(
  maxAnisotropy = 8,
  initialBloom = 0.7
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'HamanasuRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createHamanasuMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const clusterBlooms: CutClusterBloom[] = [];
  const flowerCollisionMeshes: THREE.Mesh[] = [];
  const sprayGroup = new THREE.Group();
  sprayGroup.name = 'HamanasuSprayGroup';
  group.add(sprayGroup);

  // === Hero Grand Single Blossom (centered cleanly below the top cultivar bar!) ===
  const heroHead = buildHamanasuFlowerHead(mats, {
    segsU: 34,
    segsV: 20,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 104,
    stigmaCount: 32,
    shellCols: 144,
    shellRows: 112,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  // Calibrated to 8.0 cm wild large-flowered single rose (~2.32 u at 1 cm = 0.29 u!)
  heroHead.flowerHead.scale.setScalar(0.85);
  heroHead.flowerHead.position.set(0.0, 0.46, 0.05);
  heroHead.flowerHead.rotation.set(0.28, 0.18, -0.04);
  heroHead.flowerHead.updateMatrix();
  sprayGroup.add(heroHead.flowerHead);
  clusterBlooms.push({ head: heroHead, stageMode: 'hero' });
  flowerCollisionMeshes.push(...heroHead.flowerCollisionMeshes);

  const heroJoin = new THREE.Vector3(0, -0.55, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Sturdy Upright Hamanasu Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    heroJoin,
    new THREE.Vector3(0.01, -0.1, 0.01),
    new THREE.Vector3(-0.02, -0.82, -0.01),
    new THREE.Vector3(-0.08, -1.86, 0.04),
    new THREE.Vector3(-0.15, -3.02, 0.08),
    new THREE.Vector3(-0.2, -4.18, 0.12),
  ]);
  const stemRadius = 0.076;
  const stemGeo = createTaperedStemGeometry(stemCurve, 0.056, stemRadius, 56, 16);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#b4c094', roughness: 0.86 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === 2 Companion Buds (1-3 flowered terminal corymb typical of Rosa rugosa!) ===
  const companionSpecs: {
    attachT: number;
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    scale: number;
    stageMode: 'cup' | 'bud';
    seedOffset: number;
  }[] = [
    // Opening crimson-magenta goblet companion perched behind-left
    {
      attachT: 0.14,
      pos: new THREE.Vector3(-1.14, 0.12, -0.62),
      dir: new THREE.Vector3(-0.48, 0.84, -0.24).normalize(),
      scale: 0.68,
      stageMode: 'cup',
      seedOffset: 21,
    },
    // Plump pointed bud with protruding green leafy sepal tips to the right-front
    {
      attachT: 0.2,
      pos: new THREE.Vector3(1.22, -0.22, 0.46),
      dir: new THREE.Vector3(0.56, 0.78, 0.26).normalize(),
      scale: 0.66,
      stageMode: 'bud',
      seedOffset: 42,
    },
  ];

  const yUp = new THREE.Vector3(0, 1, 0);
  const qAlign = new THREE.Quaternion();
  const qSpin = new THREE.Quaternion();

  companionSpecs.forEach((cs, idx) => {
    const compHead = buildHamanasuFlowerHead(mats, {
      segsU: 20,
      segsV: 12,
      sepalSegsU: 6,
      sepalSegsV: 12,
      stamenCount: 48,
      stigmaCount: 16,
      shellCols: 96,
      shellRows: 72,
      lowPolyStamen: false,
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

    clusterBlooms.push({ head: compHead, stageMode: cs.stageMode });
    flowerCollisionMeshes.push(...compHead.flowerCollisionMeshes);

    const startPt = stemCurve.getPoint(cs.attachT);
    const joinPt = new THREE.Vector3(0, -0.55, 0).applyMatrix4(compHead.flowerHead.matrix);
    const midPt = startPt
      .clone()
      .lerp(joinPt, 0.48)
      .add(new THREE.Vector3((joinPt.x - startPt.x) * 0.1, 0.1, (joinPt.z - startPt.z) * 0.1));
    const pedCurve = new THREE.CatmullRomCurve3([startPt, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 14, 0.044, 10, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `CompanionPedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);
  });

  // === Signature Rosa rugosa Dense Straight Needle Prickles & Fine Bristles (~190 spines!) ===
  const needleGeo = createHamanasuNeedlePrickleGeometry();
  geometries.push(needleGeo);

  const rng = mulberry32(6199);
  const needleCount = 192;
  const needleInst = new THREE.InstancedMesh(needleGeo, thornMaterial, needleCount);
  needleInst.name = 'HamanasuNeedlePrickles';
  needleInst.castShadow = false;
  needleInst.receiveShadow = true;

  const upRef = new THREE.Vector3(0, 1, 0);
  const basis = new THREE.Matrix4();
  const mat = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const sVec = new THREE.Vector3();
  const tmpColor = new THREE.Color();

  for (let i = 0; i < needleCount; i++) {
    // Densely packed along the sturdy cane (sparse right beneath the flower receptacle,
    // thickest along the main shoot!)
    const t = lerp(0.14, 0.97, i / (needleCount - 1)) + (rng() - 0.5) * 0.012;
    const clampedT = Math.max(0.12, Math.min(0.98, t));
    const pt = stemCurve.getPoint(clampedT);
    const tangent = stemCurve.getTangent(clampedT).normalize();
    const axis = tangent.clone().negate();

    const ref =
      Math.abs(axis.dot(upRef)) > 0.98 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
    const ortho1 = new THREE.Vector3().crossVectors(axis, ref).normalize();
    const ortho2 = new THREE.Vector3().crossVectors(axis, ortho1).normalize();
    const angle = i * GOLDEN_ANGLE * 1.7 + (rng() - 0.5) * 0.65;
    const radialDir = ortho1
      .clone()
      .multiplyScalar(Math.cos(angle))
      .addScaledVector(ortho2, Math.sin(angle))
      .normalize();

    // Slight natural downward-pointing variety among straight needle spines
    const tiltDown = -0.08 - rng() * 0.24;
    const spineDir = radialDir.clone().addScaledVector(axis, tiltDown).normalize();
    const zAxis = new THREE.Vector3().crossVectors(spineDir, axis).normalize();
    const yOrtho = new THREE.Vector3().crossVectors(zAxis, spineDir).normalize();

    const rHere = lerp(0.056, stemRadius, smoothstep(0.0, 0.3, clampedT));
    const isMajorNeedle = rng() < 0.26;
    const lenScale = isMajorNeedle ? 0.92 + rng() * 0.52 : 0.34 + rng() * 0.44;
    const thickScale = isMajorNeedle ? 0.88 + rng() * 0.42 : 0.48 + rng() * 0.34;

    basis.makeBasis(spineDir, yOrtho, zAxis);
    q.setFromRotationMatrix(basis);
    sVec.set(lenScale, thickScale, thickScale);
    mat.compose(pt.clone().addScaledVector(radialDir, rHere * 0.86), q, sVec);
    needleInst.setMatrixAt(i, mat);

    // Natural mix of straw-tan young bristles and warm russet-brown larger needles
    const shade = rng();
    tmpColor.setRGB(
      lerp(0.74, 0.94, shade),
      lerp(0.6, 0.84, shade),
      lerp(0.46, 0.68, shade),
      THREE.SRGBColorSpace
    );
    needleInst.setColorAt(i, tmpColor);
  }
  needleInst.instanceMatrix.needsUpdate = true;
  if (needleInst.instanceColor) needleInst.instanceColor.needsUpdate = true;
  group.add(needleInst);

  // === Authentic Deeply-Wrinkled Glossy 5-, 7-, and 9-Leaflet Compound Leaves ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 5 | 7 | 9;
    seed: number;
  }[] = [
    { t: 0.26, azimuth: 1.05, pitch: -0.26, scale: 0.88, leaflets: 5, seed: 6101 },
    { t: 0.5, azimuth: 2.98, pitch: -0.22, scale: 0.98, leaflets: 7, seed: 6102 },
    { t: 0.74, azimuth: -1.18, pitch: -0.19, scale: 0.96, leaflets: 9, seed: 6103 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createHamanasuCompoundLeaf(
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

  function evalCompanionBloom(globalBloom: number, mode: CutClusterBloom['stageMode']): number {
    const b = clamp01(globalBloom);
    if (b <= 1e-4) return 0;
    switch (mode) {
      case 'hero':
        return b;
      case 'cup':
        return clamp01(b * 0.52);
      case 'bud':
        return clamp01(b * 0.16);
    }
  }

  function setBloom(bloom: number): void {
    currentBloom = clamp01(bloom);

    let petalAdjustments = 0;
    let petalMaxPush = 0;
    let sepalAdjustments = 0;
    let sepalMaxPush = 0;
    let stamenClamped = 0;

    for (const cb of clusterBlooms) {
      const localBloom = evalCompanionBloom(currentBloom, cb.stageMode);
      const stats = cb.head.updateHead(localBloom);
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
      clusterBlooms.forEach((cb) => cb.head.dispose());
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
