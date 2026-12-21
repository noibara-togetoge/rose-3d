import * as THREE from 'three';
import {
  createEnchantedPeaceLeafTextures,
  createEnchantedPeacePetalTextures,
} from './enchantedPeaceTextures';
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

interface PeacePetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (tall golden-apricot high center) -> 1 (outer reflexed pink-edged star petal)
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
const PETAL_COUNT = 34;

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
 * Evaluates the radial half-width profile of a Meilland 'Enchanted Peace' hybrid-tea petal:
 * - Broad, plush rounded shoulders peaking around v = 0.58-0.65 (substantial Peace lineage petals)
 * - Inner cone petals (t -> 0) stay soft and rounded-ovoid to spiral into a sculptural tall high center
 * - Outer petals (t -> 1) converge cleanly into a bold exhibition triangular 剣弁 corner
 *   when their upper margins roll backward into a classic hybrid-tea quill point (Photo 2!).
 */
function peacePetalWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  // Inner cone petals (t < 0.45) are lush, broad, softly rounded ovoid cups (Photo 2 & 3!);
  // Outer star petals (t > 0.55) broaden at the shoulders and roll into crisp triangular 剣弁 points!
  const starFactor = smoothstep(0.36, 0.92, t);
  const peakV = lerp(0.68, 0.6, starFactor);
  const claw = lerp(0.2, 0.25, starFactor) * Math.pow(1 - vv, 2.2);

  if (vv <= peakV) {
    const f = vv / peakV;
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), lerp(0.44, 0.52, starFactor));
    return Math.max(0, claw + roundedRise * lerp(0.98, 1.06, starFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  // Smooth rounded crown on inner high-center cone (0.38..0.52) -> bold triangular 剣弁 on outer skirt (0.76)
  const power = lerp(0.38, 0.76, starFactor);
  const flank = Math.pow(1 - f, power);
  const crispTip = 1 - Math.pow(f, 3.0) * lerp(0.0, 0.05, starFactor);
  return Math.max(0, flank * crispTip * lerp(0.98, 1.06, starFactor));
}

/**
 * Creates a BufferGeometry with vertex UVs and subtle luminous warm vertex color modulation
 * that works harmoniously with the 3-band tri-color picotee petal textures:
 * - Inner throat glows warm golden-apricot (never gray in self-shadow)
 * - Mid exhibition petals hold crisp lemon-cream belly + vivid coral-pink edges
 * - Outer guard petals gain a delicate rose-pink flush near their margins
 */
function createPeacePetalGeometry(t: number, segsU: number, segsV: number): THREE.BufferGeometry {
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  const innerZone = 1 - smoothstep(0.06, 0.45, t);
  const outerZone = smoothstep(0.62, 1.0, t);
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

      // Subtle warm sunlight tinting (texture already holds the primary tri-color picotee map!)
      let r = 1.0;
      let g = lerp(0.97, 0.995, smoothstep(0.05, 0.55, v));
      let b = lerp(0.92, 0.99, smoothstep(0.05, 0.55, v));

      // Warm golden-apricot richness inside the tall inner spiral cone (Photo 1 & 2!)
      const heartGlow = innerZone * (1 - smoothstep(0.55, 0.95, v) * 0.65);
      r = lerp(r, 1.0, heartGlow);
      g = lerp(g, 0.90, heartGlow * 0.65);
      b = lerp(b, 0.74, heartGlow * 0.75);

      // Gentle rosy intensification on outer guard petal margins (Photo 1 & 2!)
      const edgeMask = smoothstep(0.45, 0.95, Math.max(v, absS * 0.92));
      const outerPinkBoost = outerZone * edgeMask;
      r = lerp(r, 1.0, outerPinkBoost * 0.5);
      g = lerp(g, 0.86, outerPinkBoost * 0.55);
      b = lerp(b, 0.92, outerPinkBoost * 0.35);

      // Warm golden-amber AO at the deep claw (prevents dark gray shadows inside cone)
      const clawAO = lerp(0.86, 1.0, smoothstep(0.0, 0.32, v));
      r *= lerp(clawAO, 1.0, 0.55);
      g *= lerp(clawAO, 1.0, 0.25);
      b *= clawAO * 0.92;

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
 * Updates an Enchanted Peace petal's parametric hybrid-tea geometry:
 *
 * Signature two-tier exhibition form matching Photos 1, 2, 3:
 * - bloom = 0.0: Tall, sculpted pointed-ovoid yellow-and-coral bud clasped by sepals.
 * - bloom = 0.56: Classic French hybrid-tea high-center cone (Photo 3 top-right & Photo 2!):
 *     * Inner ~16 petals rise tall & proud into a plump creamy-yellow spire with coral-pink curled rims.
 *     * Outer ~24 petals sweep generously outward in a wide horizontal-to-reflexed star skirt,
 *       with rolled-back pink flanks sculpting crisp triangular exhibition points (剣弁).
 * - bloom = 1.0: High center gracefully unfurls its warm apricot spirals to reveal sunny
 *     golden stamens nestled in a bright buttercup-yellow throat.
 */
function updatePeacePetalGeometry(petal: PeacePetalData, bloom: number): void {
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
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;

  const cols = segsU + 1;
  const rows = segsV + 1;

  // Two-tier exhibition choreography matching Photo 1, 2 & 3 (side profile!):
  // `coneFactor`: inner ~14 petals (t = 0..0.42) form a TALL, SMOOTH, PLUMP creamy-yellow ovoid spire!
  // `skirtFactor`: outer ~20 petals (t = 0.42..1.0) sweep outward and arch gracefully downward at their pink tips!
  const coneFactor = 1 - smoothstep(0.24, 0.56, t);
  const skirtFactor = smoothstep(0.36, 0.78, t);
  const starFactor = smoothstep(0.34, 0.88, t);
  const outerFactor = Math.pow(t, 1.0);

  // Inner spire stays proudly closed & plump until bloom > 0.64, then opens smoothly for full bloom
  const skirtOpen = Math.pow(bloom, 0.84);
  const coneOpen = smoothstep(0.64, 1.0, bloom);
  const openBlend = lerp(coneOpen, skirtOpen, smoothstep(0.2, 0.62, t));

  // Dimensions:
  // Tall proud creamy-yellow central spire (height ~1.02..1.16) surrounded by broad lush outer skirt!
  const height =
    lerp(1.02, 1.18, Math.pow(t, 0.88)) * heightScale * lerp(0.92, 1.05, bloom);
  const maxHalfWidth = lerp(0.38, 0.78, Math.pow(t, 0.64)) * widthScale;

  // Attachment ring on receptacle dome
  const budRBase = lerp(0.036, 0.25, Math.pow(t, 1.18));
  const openRBase = lerp(0.175, 0.315, Math.pow(t, 1.04));
  const rBase =
    lerp(budRBase, openRBase, lerp(coneOpen, bloom, smoothstep(0.0, 0.52, t))) + radialJitter;

  // Keep the inner spire elevated proudly above the sweeping outer skirt (Photo 3 top-right!)
  const yBase =
    lerp(0.16, -0.045, Math.pow(t, 0.85)) -
    coneOpen * coneFactor * 0.085 -
    smoothstep(0.66, 1.0, bloom) * outerFactor * 0.032;

  // === Spine Tilt & Curvature (Sculptural Tall Spire + Reflexed Exhibition Skirt!) ===
  // Notice how clean the transition is in Photo 3 (top right):
  // - Inner spire (t = 0..0.40): upright 0.08..0.38 rad hugging smoothly into a plump ovoid cone
  // - Mid collar (t = 0.40..0.68): opens gracefully 0.52..0.95 rad with thick curled pink lips
  // - Outer skirt (t = 0.68..1.0): sweeps horizontally & arches gently downward 1.15..1.52 rad!
  const budTilt = lerp(0.06, 0.34, Math.pow(t, 1.26));
  const exhibitionTilt =
    lerp(0.08, 0.58, smoothstep(0.0, 0.55, t)) +
    skirtFactor * lerp(0.28, 0.86, smoothstep(0.45, 1.0, t));
  const fullOpenTilt = lerp(0.72, 1.56, Math.pow(t, 0.82));

  const tiltStage1 = lerp(budTilt, exhibitionTilt, smoothstep(0.0, 0.62, bloom));
  const tilt =
    lerp(tiltStage1, fullOpenTilt, smoothstep(0.6, 1.0, bloom)) +
    tiltJitter * (0.3 + 0.7 * bloom);

  // Plump lower belly swell around the creamy-yellow cone waist (Photo 2 & 3!)
  const bellyBulgeAngle = lerp(0.26, 0.14, skirtFactor) * lerp(1.0, 0.68, openBlend);
  // Strong smooth inward hug on the upper spire so the central cone reads plump & ovoid (NOT spiky!)
  const upperCupAngle =
    lerp(0.54, 0.16, skirtFactor) * lerp(1.08, 0.48, openBlend);
  // Outer skirt arches gracefully downward at its pink tips; inner spire has just a subtle kissed lip roll!
  const baseLipCurl =
    lerp(0.12, 0.82, Math.pow(t, 1.15)) * lerp(0.16, 1.02, openBlend) +
    coneFactor * lerp(0.04, 0.16, smoothstep(0.25, 0.75, bloom));

  // Cross-sectional wrapping radius
  const baseCupRadius =
    lerp(0.2, 0.86, Math.pow(t, 0.96)) * lerp(0.86, 1.32, openBlend);

  // Pre-integrate smooth spine arc
  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const cupPhase = smoothstep(0.1, 0.68, vv);
    const lipPhase = Math.pow(smoothstep(0.54, 1.0, vv), 1.58);
    return (
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.86) +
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
    const widthNorm = peacePetalWidthProfile(v, t);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    const cupRadius = baseCupRadius + v * lerp(0.08, 0.32, t) * lerp(0.55, 1.32, openBlend);
    const maxWrapAngle = lerp(1.56, 0.68, outerFactor) * lerp(1.06, 0.68, openBlend);

    // Signature Enchanted Peace rolled-back pink flanks (剣弁の折り返し — Photo 1, 2, 3!)
    const shoulderCurlV = Math.pow(smoothstep(0.44, 0.98, v), 1.52);
    const shoulderCurlStrength =
      lerp(0.045, 0.24, Math.pow(t, 0.9)) * lerp(0.24, 1.02, openBlend) * height;

    const apexMask = Math.pow(smoothstep(0.58, 1.0, v), 1.38);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1; // -1 .. +1
      const s2 = s * s;
      const smoothAbsS = Math.sqrt(s2 + 0.085) - Math.sqrt(0.085);

      // Proud central keel ridge lifting the pointed coral-pink 剣弁 tip cleanly
      const tipDome = Math.max(0, 1 - smoothAbsS * 1.12);
      const tipLift = apexMask * tipDome * tipPointiness * lerp(0.014, 0.036, starFactor) * height;

      const arc = s * halfW;
      const wrapScale = (0.76 + 0.24 * Math.sin(v * Math.PI * 0.9)) * (0.94 + cupJitter * 0.14);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, starFactor * 0.36 * lerp(0.32, 1.0, openBlend));

      const cupDepth = -(1 - Math.cos(thetaWrap)) * cupRadius * lerp(0.92, 0.44, outerFactor);

      // Tight sculptural ovoid cone hug for the tall inner spire
      const conePinch = smoothstep(0.4, 1.0, v) * coneFactor * lerp(0.28, 0.03, coneOpen);
      px *= 1 - conePinch;

      // Substantial rolled-back pink edges pinching the upper corners into classic exhibition points
      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.5), starFactor * 0.58);
      const curlAngle =
        marginRollBlend * shoulderCurlV * lerp(0.26, 0.94, t) * lerp(0.24, 1.0, openBlend);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.64;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.72;

      const tipOutward =
        Math.pow(smoothstep(0.7, 1.0, v), 1.6) *
        tipDome *
        lerp(0.008, 0.028, starFactor) *
        openBlend *
        height;

      // Subtle organic wavy edge undulation along the rolled pink border (Photo 1!)
      const edgeMask = Math.pow(v, 1.55) * (0.22 + 0.78 * s2);
      const ripple =
        Math.sin(s * 3.1 + rufflePhase + v * 2.0) *
        ruffleAmp *
        edgeMask *
        (0.45 + 0.55 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipOutward + ripple;
      const tangentOffset = tipLift - flankBack * 0.36;

      let finalX = px * (1 - curlAngle * 0.07 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Graceful spiral nesting twist in the tall central cone
      const spiralTwist =
        twistOffset * v * lerp(0.92, 0.36, coneOpen) * (0.65 + 0.35 * coneFactor);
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

function getPeaceReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.07, -0.78),
    new THREE.Vector2(0.09, -0.6),
    new THREE.Vector2(0.14, -0.45),
    new THREE.Vector2(0.248, -0.29),
    new THREE.Vector2(0.312, -0.155),
    new THREE.Vector2(0.292, -0.058),
    new THREE.Vector2(0.22, -0.005),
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

  const baseTilt = lerp(0.24, 2.04, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.24, 1.24, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.2;
    const halfW =
      maxHalfW *
      (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.048 * lerp(0.18, 1.0, bloom);

    const urnR = lerp(0.31, 0.318, baseBlend);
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
  const asym = (rng() - 0.5) * 0.032;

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
    const serration = 1 + (saw - 0.35) * 0.115 * toothMask;

    const halfW = width * 0.5 * baseOutline * tipSharp * serration;
    const archY = -Math.pow(v, 1.72) * length * 0.22 + Math.sin(v * Math.PI) * length * 0.04;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.35;
      const smoothV = Math.sqrt(s * s + 0.12) - Math.sqrt(0.12);
      const vFold = smoothV * width * 0.11 * Math.sin(v * Math.PI * 0.95);
      const marginDroop = -Math.pow(absS, 2.2) * width * 0.042 * Math.sin(v * Math.PI);
      const edgeWave =
        Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.6 + seed) * width * 0.014 * toothMask;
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

  const rachisLen = (leafletCount === 5 ? 1.56 : 1.06) * scale;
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

  const termGeo = createSerratedLeafletGeometry(0.98 * scale, 0.62 * scale, seed + 1);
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
    const radY = 0.082 * radiusFactor;
    const radZ = 0.032 * radiusFactor;
    const cx = v * 0.155;
    const cy = -Math.pow(v, 2.05) * 0.105;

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
 * Generates the complete procedural Meilland 'Enchanted Peace' (エンチャンテッド ピース) assembly:
 * - 40 sculptural French hybrid-tea petals (半剣弁高芯咲き)
 * - 3-band tri-color picotee textures: buttercup-yellow throat -> warm apricot/cream belly ->
 *   vivid coral-rose & raspberry-pink veined margin bleeding organically inward
 * - Tall proud high-centered spiral cone framed by wide reflexed star petals with rolled pink lips
 * - Glossy deep emerald-green Meilland foliage with subtle bronze-mahogany margins
 */
interface PeaceMaterials {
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

function createPeaceMaterials(maxAnisotropy: number): PeaceMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const innerTex = createEnchantedPeacePetalTextures(maxAnisotropy, {
    whorlFactor: 0.08,
    seedOffset: 0,
  });
  const midTex = createEnchantedPeacePetalTextures(maxAnisotropy, {
    whorlFactor: 0.48,
    seedOffset: 17,
  });
  const outerTex = createEnchantedPeacePetalTextures(maxAnisotropy, {
    whorlFactor: 0.92,
    seedOffset: 37,
  });
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createEnchantedPeaceLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(innerTex, midTex, outerTex, sepalTextures, leafTextures, stemTextures);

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
      emissive: new THREE.Color('#e08a34'),
      emissiveIntensity: 0.24,
      sheen: 0.65,
      sheenColor: new THREE.Color('#ffd098'),
      sheenRoughness: 0.52,
      clearcoat: 0.08,
      clearcoatRoughness: 0.48,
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
      emissive: new THREE.Color('#dc7f6c'),
      emissiveIntensity: 0.14,
      sheen: 0.6,
      sheenColor: new THREE.Color('#ffb8be'),
      sheenRoughness: 0.54,
      clearcoat: 0.08,
      clearcoatRoughness: 0.48,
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
      emissive: new THREE.Color('#cf5c78'),
      emissiveIntensity: 0.1,
      sheen: 0.58,
      sheenColor: new THREE.Color('#ff9cb8'),
      sheenRoughness: 0.56,
      clearcoat: 0.07,
      clearcoatRoughness: 0.5,
      side: THREE.DoubleSide,
    }),
  ];
  materials.push(...petalBands);

  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8ede0'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.28,
    specularColor: new THREE.Color('#d8e2c4'),
    reflectivity: 0.22,
    sheen: 0.17,
    sheenColor: new THREE.Color('#648840'),
    sheenRoughness: 0.74,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6eedc'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.08,
    clearcoatRoughness: 0.55,
    reflectivity: 0.26,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e4eed8'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.016,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.03,
    reflectivity: 0.16,
    sheen: 0.26,
    sheenColor: new THREE.Color('#d0dec6'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6b2d26'),
    roughness: 0.4,
    metalness: 0.02,
    clearcoat: 0.28,
    clearcoatRoughness: 0.34,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f0ac22'),
    emissive: new THREE.Color('#4a2600'),
    emissiveIntensity: 0.35,
    roughness: 0.52,
    metalness: 0.02,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#603000'),
    emissiveIntensity: 0.5,
    roughness: 0.78,
    metalness: 0.0,
    sheen: 0.72,
    sheenColor: new THREE.Color('#ffd448'),
    sheenRoughness: 0.52,
  });
  materials.push(antherMat);

  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6d884'),
    emissive: new THREE.Color('#302404'),
    emissiveIntensity: 0.22,
    roughness: 0.5,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f5b82e'),
    emissive: new THREE.Color('#4e2800'),
    emissiveIntensity: 0.38,
    roughness: 0.42,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#c88e24'),
    emissive: new THREE.Color('#4d2e04'),
    emissiveIntensity: 0.35,
    roughness: 0.86,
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

interface PeaceHeadLod {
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

function buildPeaceFlowerHead(mats: PeaceMaterials, lod: PeaceHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'EnchantedPeaceFlowerHead';

  const rng = mulberry32(201605);
  const petals: PeacePetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const geo = createPeacePetalGeometry(t, segsU, segsV);
    geometries.push(geo);

    const bandIdx = t < 0.36 ? 0 : t < 0.68 ? 1 : 2;
    const mesh = new THREE.Mesh(geo, mats.petalBands[bandIdx]);
    mesh.name = `PeacePetal_${i}`;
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
      tipPointiness: 0.85 + t * 0.44 + rng() * 0.16,
      twistOffset: 0.17 * (1 - t) + 0.02 + (rng() - 0.5) * 0.04,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.006 + rng() * 0.009,
      tiltJitter: (rng() - 0.5) * 0.032,
      radialJitter: (rng() - 0.5) * 0.007,
      cupJitter: (rng() - 0.5) * 0.045,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getPeaceReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 18 : 32);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.26, 0.195, 0.09, lod.lowPolyStamen ? 16 : 28);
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
      leanJitter: (rng() - 0.5) * 0.15,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.9 + rng() * 0.36,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.004,
    0.0068,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.016, 0)
    : new THREE.CapsuleGeometry(0.0145, 0.017, 5, 8);
  antherGeo.scale(1.16, 0.84, 0.95);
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
      lerp(0.95, 1.0, s),
      lerp(0.64, 0.84, s),
      lerp(0.08, 0.22, s),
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
      radius: Math.sqrt(f) * 0.056,
      height: lerp(0.19, 0.25, rng()),
      lean: Math.sqrt(f) * 0.16 + (rng() - 0.5) * 0.05,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0044,
    0.0064,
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
    const angle = (i / 5) * Math.PI * 2 + 0.25;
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
      curlJitter: (rng() - 0.5) * 0.2,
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
    const stamenSpread = smoothstep(0.56, 1.0, bloom);
    const heightScale = lerp(0.62, 1.05, smoothstep(0.42, 0.95, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.35;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.026, lerp(0.058, 0.132, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

      const lean =
        lerp(0.05, lerp(0.16, 0.48, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.03, innerBound - 0.032);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.5, 1.05, smoothstep(0.5, 0.92, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.58, 0.98, smoothstep(0.45, 0.95, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.55, 1.0, stamenSpread);
      const by = 0.055;
      const lean = ps.lean * lerp(0.32, 1.0, stamenSpread);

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
      dummyScale.setScalar(lerp(0.55, 1.0, stamenSpread));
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
      updatePeacePetalGeometry(p, b);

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
          0.0095,
          b < 0.75 ? 0.28 : 0.18,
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
          i < 12,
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

export function createEnchantedPeacePottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createPeaceMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildPeaceFlowerHead(mats, {
        segsU: 16,
        segsV: 14,
        sepalSegsU: 5,
        sepalSegsV: 10,
        stamenCount: 36,
        pistilCount: 10,
        shellCols: 100,
        shellRows: 80,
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

export function buildEnchantedPeaceRose(maxAnisotropy = 8, initialBloom = 0.56): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'EnchantedPeaceRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createPeaceMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildPeaceFlowerHead(mats, {
    segsU: 26,
    segsV: 26,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 74,
    pistilCount: 20,
    shellCols: 160,
    shellRows: 128,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  // Proud upright hybrid-tea poise (slight graceful tilt)
  flowerHead.rotation.x = 0.07;
  flowerHead.rotation.z = -0.035;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(flowerHead.matrix);

  // === Strong Sturdy Hybrid-Tea Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.03, -1.25, receptacleJoin.z - 0.02),
    new THREE.Vector3(-0.07, -2.35, 0.05),
    new THREE.Vector3(-0.19, -3.55, 0.12),
    new THREE.Vector3(-0.24, -4.45, 0.14),
  ]);
  const stemRadius = 0.074;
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#9aa872', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Thorns ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.17, angle: 0.5, scale: 0.88 },
    { t: 0.27, angle: 2.7, scale: 0.96 },
    { t: 0.38, angle: -1.15, scale: 1.06 },
    { t: 0.49, angle: 1.45, scale: 1.0 },
    { t: 0.61, angle: 3.6, scale: 1.1 },
    { t: 0.72, angle: -0.25, scale: 1.0 },
    { t: 0.84, angle: 2.2, scale: 0.94 },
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

  // === Glossy Compound Serrated Meilland Leaves ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.24, azimuth: 1.05, pitch: -0.22, scale: 0.92, leaflets: 3, seed: 5301 },
    { t: 0.48, azimuth: 2.88, pitch: -0.2, scale: 1.08, leaflets: 5, seed: 5402 },
    { t: 0.72, azimuth: -1.3, pitch: -0.18, scale: 0.98, leaflets: 5, seed: 5503 },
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
