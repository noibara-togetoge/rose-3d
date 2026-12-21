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
  t: number; // 0 (inner wisteria heart) -> 1 (outer pale wisteria guard petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  tipPointiness: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
  cupJitter: number;
  quarterBias: number; // subtle 4-lobed rosette clustering at full bloom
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
const PETAL_COUNT = 50; // Lush double petal count for both structured semi-pointed bloom & full rosette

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
 * Evaluates the dynamic petal width profile of Rosa Orientis Progressio 'Lilienthal':
 * - In the semi-pointed phase (rosettePhase -> 0): crisp, formal triangular 剣弁 shoulders
 *   peaking near v = 0.58 and converging cleanly to a pointed star apex.
 * - As the bloom opens fully (rosettePhase -> 1): shoulders relax & broaden higher up
 *   (v ~ 0.67) and the apex softens into a plush, generous, softly rounded rosette petal!
 */
function lilienthalPetalWidthProfile(v: number, t: number, rosettePhase: number): number {
  const vv = clamp01(v);
  const starFactor = smoothstep(0.24, 0.88, t);

  const pointedPeakV = lerp(0.64, 0.58, starFactor);
  const rosettePeakV = lerp(0.7, 0.66, starFactor);
  const peakV = lerp(pointedPeakV, rosettePeakV, rosettePhase);

  const claw = lerp(0.18, 0.24, starFactor) * Math.pow(1 - vv, 2.3);

  if (vv <= peakV) {
    const f = vv / peakV;
    const risePower = lerp(lerp(0.46, 0.54, starFactor), 0.42, rosettePhase);
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), risePower);
    return Math.max(0, claw + roundedRise * lerp(0.96, 1.06, starFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  // Crisp semi-pointed upper flank (0.52..0.84) -> soft generous rounded rosette crown (0.34..0.44)
  const pointedPower = lerp(0.5, 0.84, starFactor);
  const rosettePower = lerp(0.32, 0.44, starFactor);
  const power = lerp(pointedPower, rosettePower, rosettePhase);

  const flank = Math.pow(1 - f, power);
  const crispTip = 1 - Math.pow(f, 3.0) * lerp(0.06, 0.0, rosettePhase) * starFactor;
  return Math.max(0, flank * crispTip * lerp(0.96, 1.06, starFactor));
}

/**
 * Creates a petal BufferGeometry with UVs and luminous wisteria-lilac vertex colors:
 * - Rich luminous wisteria-violet heart inside the layered center
 * - Smooth gradient outward into airy pastel wisteria margins
 */
function createLilienthalPetalGeometry(t: number, segsU: number, segsV: number): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  const innerZone = 1 - smoothstep(0.08, 0.52, t);
  const outerZone = smoothstep(0.6, 1.0, t);
  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const idx = j * cols + i;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;

      let r = lerp(0.95, 1.0, smoothstep(0.05, 0.62, v));
      let g = lerp(0.9, 0.985, smoothstep(0.05, 0.65, v));
      let b = lerp(0.97, 1.0, smoothstep(0.05, 0.6, v));

      // Deep luminous wisteria-violet heart (stays vibrant even in tight rosette folds)
      const heartDepth = innerZone * (1 - smoothstep(0.56, 0.96, v) * 0.45);
      r = lerp(r, 0.92, heartDepth * 0.66);
      g = lerp(g, 0.77, heartDepth * 0.74);
      b = lerp(b, 0.98, heartDepth * 0.44);

      // Gentle airy pale-lilac lightness along outer guard margins
      const edgeMask = smoothstep(0.54, 0.98, Math.max(v, absS * 0.9));
      const outerHalo = outerZone * edgeMask;
      r = lerp(r, 0.99, outerHalo * 0.34);
      g = lerp(g, 0.97, outerHalo * 0.32);
      b = lerp(b, 1.0, outerHalo * 0.28);

      // Luminous violet-tinted claw AO (prevents muddy gray shadows inside the 50-petal rosette)
      const clawAO = lerp(0.84, 1.0, smoothstep(0.0, 0.32, v));
      r *= lerp(clawAO, 1.0, 0.45);
      g *= lerp(clawAO, 1.0, 0.25);
      b *= lerp(clawAO, 1.0, 0.6);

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

/**
 * Updates a 'Lilienthal' (リリエンタール) petal with its signature 2-act bloom transformation:
 *
 * - bloom = 0.00: Structured, tidy semi-pointed wisteria bud with subtle green outer blush.
 * - bloom = 0.48..0.58: **半剣弁八重咲き (Formal Semi-Pointed Double)** —
 *     * Crisp rolled-back outer shoulders sculpting pointed star corners (`pointedEnvelope` peaks).
 *     * Neatly elevated inner spiral center with classic structured poise.
 * - bloom = 0.65..1.00: **おおらかなロゼット咲き (Generous Flat-Cupped Rosette)** —
 *     * Rolled pointed corners relax and unfurl into soft, rounded generous rosette petals.
 *     * Outer & mid petals open wide into an expansive, saucer-like multi-tiered wisteria rosette.
 *     * Inner ~22 petals settle lower and nest tightly in overlapping concentric & softly
 *       quartered folds over the heart (keeping a lush, dense rosette eye rather than flaring
 *       wide open to expose stamens!).
 */
function updateLilienthalPetalGeometry(petal: LilienthalPetalData, bloom: number): void {
  const {
    mesh,
    t,
    widthScale,
    heightScale,
    tipPointiness,
    twistOffset,
    rufflePhase,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    cupJitter,
    quarterBias,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  // Phase curves:
  // `semiPhase`: rises from bud (0.0) to structured semi-pointed double (0.55)
  // `rosettePhase`: smoothly transitions from semi-pointed (0.60) into full generous rosette (1.0)
  const semiPhase = smoothstep(0.0, 0.58, bloom);
  const rosettePhase = smoothstep(0.58, 0.98, bloom);
  const pointedEnvelope = smoothstep(0.14, 0.5, bloom) * (1 - smoothstep(0.6, 0.95, bloom));

  const heartFactor = 1 - smoothstep(0.18, 0.52, t);
  const outerFactor = Math.pow(t, 1.0);
  const starFactor = smoothstep(0.24, 0.86, t);

  // Dimensions morph cleanly between the two forms:
  // Semi-pointed phase: tall balanced inner petals (0.86..1.06) for a structured double silhouette
  // Full rosette phase: compact folded inner rosette petals (0.58..0.82) framed by wide plush outer tiers (1.14)!
  const semiHeight = lerp(0.86, 1.06, Math.pow(t, 0.85));
  const rosetteHeight = lerp(0.56, 1.15, Math.pow(t, 0.72));
  const height =
    lerp(semiHeight, rosetteHeight, rosettePhase) *
    heightScale *
    lerp(0.9, 1.04, Math.min(1, bloom * 1.15));

  // Petals broaden generously as the semi-pointed shoulders relax into an expansive rosette
  const semiMaxHalfW = lerp(0.32, 0.68, Math.pow(t, 0.68));
  const rosetteMaxHalfW = lerp(0.36, 0.78, Math.pow(t, 0.62));
  const maxHalfWidth = lerp(semiMaxHalfW, rosetteMaxHalfW, rosettePhase) * widthScale;

  // Receptacle attachment ring:
  // In full rosette, inner petals STAY closely nestled near the center (r ~ 0.042..0.16)
  // so the rosette eye stays richly packed & dense with zero hollow hole!
  const budRBase = lerp(0.032, 0.24, Math.pow(t, 1.18));
  const semiRBase = lerp(0.068, 0.275, Math.pow(t, 1.12));
  const rosetteRBase = lerp(0.042, 0.315, Math.pow(t, 1.05));
  const rBase =
    lerp(lerp(budRBase, semiRBase, semiPhase), rosetteRBase, rosettePhase) + radialJitter;

  // Center height settles smoothly downward from structured double -> flat-faced generous rosette!
  const semiYBase = lerp(0.135, -0.032, Math.pow(t, 0.86));
  const rosetteYBase = lerp(0.038, -0.056, Math.pow(t, 0.82));
  const yBase = lerp(semiYBase, rosetteYBase, rosettePhase);

  // Spine tilt:
  // - Bud: upright 0.06..0.34
  // - Semi-pointed double (bloom ~ 0.55): tidy upright inner cone (0.09..0.48) + crisp splayed outer star (0.58..1.16)
  // - Full rosette (bloom = 1.0): inner petals nest gently inward-to-half-open (0.22..0.88)
  //   with subtle quartered rosette tilt modulation, while mid/outer petals spread wide & flat (0.92..1.52)!
  const budTilt = lerp(0.06, 0.34, Math.pow(t, 1.26));
  const semiTilt =
    lerp(0.09, 0.52, smoothstep(0.0, 0.52, t)) +
    smoothstep(0.36, 1.0, t) * lerp(0.22, 0.68, smoothstep(0.36, 1.0, t));
  const rosetteTilt =
    lerp(0.22, 0.88, smoothstep(0.0, 0.5, t)) +
    smoothstep(0.42, 1.0, t) * lerp(0.18, 0.64, smoothstep(0.42, 1.0, t)) +
    quarterBias * rosettePhase * heartFactor * 0.14;

  const tilt =
    lerp(lerp(budTilt, semiTilt, semiPhase), rosetteTilt, rosettePhase) +
    tiltJitter * (0.3 + 0.7 * bloom);

  // Spine curvature:
  // - Semi-pointed: firm lower waist + clean outward lip curl at pointed tips
  // - Full rosette: soft, cradling inward cup on inner & mid petals (包容力のあるロゼット),
  //   with outer petals opening softly flat-to-slightly-cupped (not reflexing sharply downward!)
  const semiBelly = lerp(0.22, 0.14, outerFactor) * lerp(1.0, 0.72, semiPhase);
  const rosetteBelly = lerp(0.3, 0.18, outerFactor);
  const bellyBulgeAngle = lerp(semiBelly, rosetteBelly, rosettePhase);

  const semiUpperCup = lerp(0.46, 0.18, outerFactor) * lerp(1.04, 0.56, semiPhase);
  const rosetteUpperCup = lerp(0.68, 0.24, outerFactor);
  const upperCupAngle = lerp(semiUpperCup, rosetteUpperCup, rosettePhase);

  const semiLipCurl = lerp(0.12, 0.68, Math.pow(t, 1.08)) * lerp(0.14, 0.96, semiPhase);
  const rosetteLipCurl = lerp(0.04, 0.34, Math.pow(t, 1.35));
  const baseLipCurl = lerp(semiLipCurl, rosetteLipCurl, rosettePhase);

  // Cross-sectional cup wrapping radius
  const semiCupRadius = lerp(0.2, 0.84, Math.pow(t, 0.96)) * lerp(0.86, 1.28, semiPhase);
  const rosetteCupRadius = lerp(0.22, 1.18, Math.pow(t, 0.88));
  const baseCupRadius = lerp(semiCupRadius, rosetteCupRadius, rosettePhase);

  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.08, 0.68, vv);
    const lipPhase = Math.pow(smoothstep(0.54, 1.0, vv), 1.56);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.88) +
      baseLipCurl * lipPhase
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

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const widthNorm = lilienthalPetalWidthProfile(v, t, rosettePhase);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    const cupRadius = baseCupRadius + v * lerp(0.08, 0.28, t) * lerp(0.6, 1.24, bloom);
    const maxWrapAngle = lerp(1.52, 0.72, outerFactor) * lerp(1.06, 0.72, bloom);

    // Rolled-back semi-pointed shoulders: STRONG in semi-pointed double phase,
    // then gracefully relax as the petals unfurl into a soft, generous rosette!
    const shoulderCurlV = Math.pow(smoothstep(0.44, 0.98, v), 1.5);
    const shoulderCurlStrength =
      lerp(0.04, 0.22, Math.pow(t, 0.9)) *
      lerp(0.18, 1.0, pointedEnvelope) *
      lerp(1.0, 0.2, rosettePhase) *
      height;

    const apexMask = Math.pow(smoothstep(0.56, 1.0, v), 1.38);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;
      const smoothAbsS = Math.sqrt(s2 + 0.085) - Math.sqrt(0.085);

      // Crisp pointed tip keel during semi-pointed phase -> softens smoothly into rounded rosette edge
      const tipDome = Math.max(0, 1 - smoothAbsS * 1.15);
      const tipLift =
        apexMask *
        tipDome *
        tipPointiness *
        lerp(0.015, 0.038, starFactor) *
        (1 - rosettePhase * 0.72) *
        height;

      const arc = s * halfW;
      const wrapScale = (0.78 + 0.22 * Math.sin(v * Math.PI * 0.9)) * (0.94 + cupJitter * 0.14);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, starFactor * lerp(0.32, 0.46, rosettePhase) * lerp(0.3, 1.0, bloom));

      // Cup depth: cradles softly in rosette phase
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(lerp(0.92, 0.48, outerFactor), lerp(0.98, 0.44, outerFactor), rosettePhase);

      // Tight spiral pinch in semi-pointed bud -> softer rosette fold in full bloom
      const conePinch = smoothstep(0.38, 1.0, v) * heartFactor * lerp(0.24, 0.12, rosettePhase);
      px *= 1 - conePinch;

      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.5), starFactor * 0.56);
      const curlAngle =
        marginRollBlend *
        shoulderCurlV *
        lerp(0.24, 0.9, t) *
        lerp(0.22, 1.0, pointedEnvelope) *
        lerp(1.0, 0.24, rosettePhase);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.62;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.7;

      const tipOutward =
        Math.pow(smoothstep(0.7, 1.0, v), 1.6) *
        tipDome *
        lerp(0.008, 0.026, starFactor) *
        pointedEnvelope *
        height;

      // Soft organic rosette petal wave emerges gently as the bloom opens into a lush rosette!
      const edgeMask = Math.pow(v, 1.5) * (0.24 + 0.76 * s2);
      const waveAmp = ruffleAmp * lerp(0.85, 2.0, rosettePhase);
      const ripple =
        (Math.sin(s * 3.1 + rufflePhase + v * 2.0) * 0.72 +
          Math.cos(s * 5.2 - rufflePhase * 0.8 + v * 1.4) * 0.28 * rosettePhase) *
        waveAmp *
        edgeMask *
        (0.45 + 0.55 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipOutward + ripple;
      const tangentOffset = tipLift - flankBack * 0.34;

      let finalX = px * (1 - curlAngle * 0.065 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Graceful spiral nesting (shifts into soft rosette swirl at full bloom)
      const spiralTwist =
        twistOffset * v * lerp(0.88, 0.56, rosettePhase) * (0.65 + 0.35 * heartFactor);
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

function getLilienthalReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.064, -0.76),
    new THREE.Vector2(0.084, -0.58),
    new THREE.Vector2(0.135, -0.44),
    new THREE.Vector2(0.24, -0.28),
    new THREE.Vector2(0.304, -0.15),
    new THREE.Vector2(0.286, -0.055),
    new THREE.Vector2(0.215, -0.005),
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
  const maxHalfW = 0.135 * widthScale;

  const baseTilt = lerp(0.22, 2.04, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.22, 1.22, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.19;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.044 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.3, 0.31, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.8) * (v * length * 0.78) +
      Math.pow(v, 1.95) * lerp(0.04, 0.21, bloom);
    const spineY =
      lerp(-0.16, -0.135, baseBlend) +
      Math.cos(segAngle * 0.92) * (v * length * 0.84) -
      Math.pow(v, 2.3) * lerp(0.0, 0.28, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.019 * (1 - v * 0.6);
      const cup = -s * s * 0.034 * (1 - v * 0.45);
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
    whorlFactor: 0.08,
    seedOffset: 0,
  });
  const midTex = createLilienthalPetalTextures(maxAnisotropy, {
    whorlFactor: 0.48,
    seedOffset: 31,
  });
  const outerTex = createLilienthalPetalTextures(maxAnisotropy, {
    whorlFactor: 0.94,
    seedOffset: 67,
  });
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createLilienthalLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

  // Substantial, long-lasting wisteria-lavender petals with luminous inner violet glow
  const petalBands: THREE.MeshPhysicalMaterial[] = [
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: innerTex.map,
      bumpMap: innerTex.bumpMap,
      bumpScale: 0.014,
      roughnessMap: innerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#9658b2'),
      emissiveIntensity: 0.22,
      sheen: 0.68,
      sheenColor: new THREE.Color('#efd4ff'),
      sheenRoughness: 0.48,
      clearcoat: 0.09,
      clearcoatRoughness: 0.46,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: midTex.map,
      bumpMap: midTex.bumpMap,
      bumpScale: 0.014,
      roughnessMap: midTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#ac7cc2'),
      emissiveIntensity: 0.14,
      sheen: 0.64,
      sheenColor: new THREE.Color('#f4e2ff'),
      sheenRoughness: 0.5,
      clearcoat: 0.08,
      clearcoatRoughness: 0.48,
      side: THREE.DoubleSide,
    }),
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#ffffff'),
      map: outerTex.map,
      bumpMap: outerTex.bumpMap,
      bumpScale: 0.013,
      roughnessMap: outerTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      vertexColors: true,
      emissive: new THREE.Color('#bea4cc'),
      emissiveIntensity: 0.09,
      sheen: 0.6,
      sheenColor: new THREE.Color('#f8eeff'),
      sheenRoughness: 0.52,
      clearcoat: 0.08,
      clearcoatRoughness: 0.5,
      side: THREE.DoubleSide,
    }),
  ];
  materials.push(...petalBands);

  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e7eee0'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.017,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.24,
    specularColor: new THREE.Color('#d8e3c7'),
    reflectivity: 0.2,
    sheen: 0.18,
    sheenColor: new THREE.Color('#628a4a'),
    sheenRoughness: 0.76,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e2eed8'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.54,
    reflectivity: 0.24,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e0ecd8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.03,
    reflectivity: 0.16,
    sheen: 0.25,
    sheenColor: new THREE.Color('#cedecc'),
    sheenRoughness: 0.82,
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

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ecc668'),
    emissive: new THREE.Color('#42300c'),
    emissiveIntensity: 0.25,
    roughness: 0.52,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#50360c'),
    emissiveIntensity: 0.34,
    roughness: 0.78,
    metalness: 0.0,
    sheen: 0.65,
    sheenColor: new THREE.Color('#fae298'),
    sheenRoughness: 0.52,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e0daa2'),
    emissive: new THREE.Color('#2c260e'),
    emissiveIntensity: 0.18,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eccb72'),
    emissive: new THREE.Color('#42300e'),
    emissiveIntensity: 0.28,
    roughness: 0.44,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#bfa258'),
    emissive: new THREE.Color('#3e3010'),
    emissiveIntensity: 0.26,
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
    const geo = createLilienthalPetalGeometry(t, segsU, segsV);
    geometries.push(geo);

    const bandIdx = t < 0.36 ? 0 : t < 0.72 ? 1 : 2;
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
      widthScale: 0.94 + rng() * 0.12,
      heightScale: 0.95 + rng() * 0.1,
      tipPointiness: 0.88 + t * 0.4 + rng() * 0.14,
      twistOffset: 0.15 * (1 - t) + 0.02 + (rng() - 0.5) * 0.04,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.005 + rng() * 0.007,
      tiltJitter: (rng() - 0.5) * 0.028,
      radialJitter: (rng() - 0.5) * 0.006,
      cupJitter: (rng() - 0.5) * 0.04,
      quarterBias: Math.sin(angle * 4.0 + 0.6),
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

  const discGeo = new THREE.CylinderGeometry(0.24, 0.18, 0.085, lod.lowPolyStamen ? 14 : 26);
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
      height: lerp(0.14, 0.22, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.8 + rng() * 0.28,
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
    ? new THREE.IcosahedronGeometry(0.013, 0)
    : new THREE.CapsuleGeometry(0.012, 0.014, 5, 8);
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
      lerp(0.94, 0.99, s),
      lerp(0.76, 0.88, s),
      lerp(0.32, 0.48, s),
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
    0.004,
    0.0058,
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
    // Rosette full bloom keeps a dense, tucked-in floral heart; stamens stay nestled deep inside
    const stamenSpread = smoothstep(0.84, 1.0, bloom);
    const heightScale = lerp(0.55, 0.85, smoothstep(0.75, 1.0, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.78;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.016, lerp(0.024, 0.048, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.048;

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
        const maxAllowed = Math.max(0.022, innerBound - 0.026);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.45, 0.92, stamenSpread));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.55, 0.88, smoothstep(0.76, 1.0, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.5, 1.0, stamenSpread);
      const by = 0.048;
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
      dummyScale.setScalar(lerp(0.55, 0.95, stamenSpread));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      stigmaInst.setMatrixAt(i, dummyMat);
    }

    styleInst.instanceMatrix.needsUpdate = true;
    stigmaInst.instanceMatrix.needsUpdate = true;

    return clampedCount;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    // Cylindrical shell for upright bud -> semi-pointed double;
    // Spherical shell for wide flat-cupped full rosette (clean concentric tier separation!)
    shellBuffer.setMode(b > 0.72 ? 'spherical' : 'cylindrical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.0075);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateLilienthalPetalGeometry(p, b);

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
          0.008,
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

export function createLilienthalPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createLilienthalMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildLilienthalFlowerHead(mats, {
        segsU: 14,
        segsV: 14,
        sepalSegsU: 5,
        sepalSegsV: 10,
        stamenCount: 24,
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
        -0.7
      );
    },
    dispose: mats.dispose,
  };
}

/**
 * Generates the complete procedural Rosa Orientis Progressio 'Lilienthal'
 * (リリエンタール) cut-flower assembly:
 * - 50 refined wisteria-lilac petals that open as a formal semi-pointed double (半剣弁八重咲き)
 *   and transform seamlessly into a generous flat-cupped rosette (ロゼット咲き) at full bloom!
 * - Vigorous Type-0 deep emerald foliage and sturdy shrub-rose stem
 */
export function buildLilienthalRose(maxAnisotropy = 8, initialBloom = 0.56): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'LilienthalRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createLilienthalMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildLilienthalFlowerHead(mats, {
    segsU: 26,
    segsV: 26,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 54,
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
  const receptacleJoin = new THREE.Vector3(0, -0.7, 0).applyMatrix4(flowerHead.matrix);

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
