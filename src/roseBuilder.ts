import * as THREE from 'three';
import {
  createLeafTextures,
  createPetalTextures,
  createSepalTextures,
  createStemTextures,
  ProceduralTextureSet,
} from './textures';
import {
  CollisionStats,
  LeafCollisionNode,
  resolveLeafCollisions,
  SphericalShellBuffer,
} from './collision';
import {
  compileFlowerHeadStage,
  CultivarPottedKit,
  FlowerHeadStage,
} from './flowerPrototype';

export interface RoseAssembly {
  group: THREE.Group;
  setBloom: (bloom: number) => void;
  getBloom: () => number;
  getCollisionStats: () => CollisionStats;
  dispose: () => void;
}

interface PetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (inner core) -> 1 (outer guard petal)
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
  ringFrac: number; // 0 (inner) .. 1 (outer)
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
 * Evaluates the radial half-width profile of a Rosa Orientis 'Krabat' (クラバート) petal.
 *
 * Signature silhouette from the reference photos:
 * - Narrow claw at v = 0
 * - Broad angular/pentagonal shoulders peaking around v = 0.50–0.56
 * - Straight-to-slightly-concave upper flanks converging into a sharp triangular 剣弁 tip at v = 1.0
 * Inner petals (t -> 0) stay slightly softer/fuller so they spiral tightly into a high center cone;
 * outer petals (t -> 1) accentuate the dramatic star-pointed diamond silhouette.
 */
function petalWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  const starFactor = smoothstep(0.18, 0.82, t);

  // Full plush Krabat shoulders peaking fairly high (~0.59–0.66) so the pointed corner
  // reads like a bold folded velvet handkerchief (~75°–95° apex), never a skinny needle spike!
  const peakV = lerp(0.66, 0.58, starFactor);

  // Base claw width
  const claw = lerp(0.16, 0.22, starFactor) * Math.pow(1 - vv, 2.5);

  if (vv <= peakV) {
    // Broad lush rising flank from claw to wide shoulder
    const f = vv / peakV;
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), lerp(0.46, 0.54, starFactor));
    return Math.max(0, claw + roundedRise * lerp(0.96, 1.04, starFactor));
  }

  // Broad upper flank converging cleanly into a crisp velvety triangular corner at v = 1.0
  const f = (vv - peakV) / (1 - peakV); // 0 at shoulder -> 1 at tip
  // Inner petals: soft lush rounded-pointed spiral; outer petals: crisp broad velvet 剣弁
  const power = lerp(0.56, 0.86, starFactor);
  const flank = Math.pow(1 - f, power);
  // Subtle tip crispness only at the outermost whorl
  const crispTip = 1 - Math.pow(f, 3.0) * lerp(0.0, 0.08, starFactor);
  return Math.max(0, flank * crispTip * lerp(0.96, 1.04, starFactor));
}

/**
 * Creates a BufferGeometry with vertex positions, UVs, and blackened-velvet vertex colors.
 * Positions are updated dynamically by `updatePetalGeometry()`.
 */
function createPetalGeometry(t: number, segsU: number, segsV: number): THREE.BufferGeometry {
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
      const absS = Math.abs(s);
      const idx = j * cols + i;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;

      // Krabat blackened-crimson velvet shading:
      // Deep wine-black claw & inner core -> readable dark crimson mid -> velvety ruby edge
      const baseAO = lerp(0.28, 0.58, t);
      const vGrad = smoothstep(0.05, 0.66, v);
      const edgeCatch = Math.pow(Math.max(v * 0.92, absS * 0.9), 2.8) * 0.18;
      const innerHeartShade = lerp(0.78, 1.0, smoothstep(0.0, 0.36, t));
      const tipRuby = Math.pow(smoothstep(0.72, 1.0, v), 1.8) * 0.09;

      const cr = Math.min(1.0, (lerp(baseAO, 0.86, vGrad) + edgeCatch + tipRuby) * innerHeartShade);
      const cg = Math.min(1.0, (lerp(baseAO * 0.32, 0.64, vGrad) + edgeCatch * 0.36) * innerHeartShade);
      const cb = Math.min(1.0, (lerp(baseAO * 0.44, 0.72, vGrad) + edgeCatch * 0.48) * innerHeartShade);

      colors[idx * 3] = cr;
      colors[idx * 3 + 1] = cg;
      colors[idx * 3 + 2] = cb;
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
 * Updates a Krabat petal's parametric geometry in local petal space:
 * - Origin is near the receptacle center
 * - +Y is upward along the flower axis
 * - +Z points radially outward
 * - X is across the petal width
 *
 * Key bloom behavior matching all 3 Krabat reference photos:
 * - bloom = 0.0: Tight pointed dark-plum bud enclosed by fuzzy-edged green sepals.
 * - bloom = 0.5: Iconic high-centered spiral heart surrounded by crisp star-pointed 剣弁 corners.
 * - bloom = 1.0: Innermost whorls unfurl & step radially outward so the vivid golden stamen
 *   & pistil cluster shines openly from the center of a layered dark-crimson velvet star!
 */
function updatePetalGeometry(petal: PetalData, bloom: number): void {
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

  const coreFactor = Math.pow(1 - t, 1.35);
  const outerFactor = Math.pow(t, 1.0);
  const starFactor = smoothstep(0.14, 0.8, t);

  // Smooth stage curves:
  // `outerOpen`: begins opening early so half-open displays bold pointed star corners
  // `coreOpen`: stays tightly spiraled until bloom > 0.54, then unfurls to reveal golden stamens!
  const outerOpen = Math.pow(bloom, 0.86);
  const coreOpen = smoothstep(0.54, 1.0, bloom);
  const openBlend = lerp(coreOpen, outerOpen, smoothstep(0.0, 0.55, t));

  // Dimensions: broad generous petals with crisp outer star points
  const height = lerp(0.84, 1.16, Math.pow(t, 0.9)) * heightScale * lerp(0.92, 1.06, bloom);
  const maxHalfWidth = lerp(0.32, 0.74, Math.pow(t, 0.7)) * widthScale;

  // Attachment ring on the receptacle dome:
  // Keeps inner heart lush and closed over the dark floor through half-open,
  // then opens radially to r=0.205 at bloom=1.0 so the vivid golden stamens shine clearly,
  // while keeping outer claws seated solidly on the receptacle rim (<= 0.315)!
  const budRBase = lerp(0.036, 0.248, Math.pow(t, 1.2));
  const openRBase = lerp(0.205, 0.315, Math.pow(t, 1.05));
  const rBase = lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.48, t))) + radialJitter;
  const openOuterDrop = smoothstep(0.72, 1.0, bloom) * Math.pow(t, 1.1) * 0.035;
  const yBase = lerp(0.125, -0.026, Math.pow(t, 0.85)) - coreOpen * coreFactor * 0.075 - openOuterDrop;

  // Tilt angle from vertical (+Y):
  // Innermost whorls stay tightly upright through half-open (~0.06..0.30 rad),
  // then open generously at full bloom (~0.84..1.38 rad) so the golden stamens & pistils
  // shine unmistakably from both top and 3/4 angles!
  const budTilt = lerp(0.06, 0.32, Math.pow(t, 1.32));
  const openTilt = lerp(0.84, 1.44, Math.pow(t, 0.86));
  const tilt = lerp(budTilt, openTilt, openBlend) + tiltJitter * (0.3 + 0.7 * bloom);

  // Spine curvature angles integrated smoothly along v in [0, 1]
  // Krabat petals hold a proud firm mid-spine and curl cleanly outward along the sharp 剣弁 tip
  const bellyBulgeAngle = lerp(0.14, 0.1, t) * lerp(1.0, 0.55, openBlend);
  const upperCupAngle = lerp(0.26, 0.14, t) * lerp(1.05, 0.42, openBlend);
  const baseLipCurl =
    lerp(0.12, 0.62, Math.pow(t, 0.95)) * lerp(0.14, 0.96, openBlend);

  // Cross-sectional wrapping radius (tight bud cone -> wide open star saucer)
  const baseCupRadius = lerp(0.18, 0.88, Math.pow(t, 1.0)) * lerp(0.86, 1.36, openBlend);

  // Pre-integrate the central spine arc (sy[j], sz[j]) and local tangent angle phi[j]
  const sy: number[] = new Array(rows);
  const sz: number[] = new Array(rows);
  const phiArr: number[] = new Array(rows);

  const dv = 1 / segsV;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const cupPhase = smoothstep(0.1, 0.68, v);
    const lipPhase = Math.pow(smoothstep(0.58, 1.0, v), 1.65);
    const phi =
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, v)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.84) +
      baseLipCurl * lipPhase;

    phiArr[j] = phi;
    sy[j] = curY;
    sz[j] = curZ;

    if (j < segsV) {
      const vMid = v + dv * 0.5;
      const cupMid = smoothstep(0.1, 0.68, vMid);
      const lipMid = Math.pow(smoothstep(0.58, 1.0, vMid), 1.65);
      const phiMid =
        tilt +
        bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vMid)) -
        upperCupAngle * Math.sin(cupMid * Math.PI * 0.84) +
        baseLipCurl * lipMid;
      curY += Math.cos(phiMid) * segLen;
      curZ += Math.sin(phiMid) * segLen;
    }
  }

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const widthNorm = petalWidthProfile(v, t);
    const halfW = maxHalfWidth * widthNorm;

    const spineY = sy[j];
    const spineZ = sz[j];
    const phi = phiArr[j];

    // Outward normal to spine in local (Y, Z) plane (+Z outward when phi=0)
    const normY = -Math.sin(phi);
    const normZ = Math.cos(phi);

    // Local tangent along spine
    const tanY = Math.cos(phi);
    const tanZ = Math.sin(phi);

    // Cup radius relaxes outward toward the tip so the sharp corners open crisply
    const cupRadius = baseCupRadius + v * lerp(0.08, 0.32, t) * lerp(0.55, 1.35, openBlend);
    const maxWrapAngle = lerp(1.62, 0.7, outerFactor) * lerp(1.06, 0.68, openBlend);

    // Signature Krabat velvet flank reflex (softer, fuller rolled edges than sharp origami):
    const shoulderCurlV = Math.pow(smoothstep(0.46, 0.98, v), 1.55);
    const shoulderCurlStrength =
      lerp(0.03, 0.2, Math.pow(t, 0.95)) * lerp(0.22, 0.98, openBlend) * height;

    // Gentle velvet lip lift along the upper center tip
    const apexMask = Math.pow(smoothstep(0.58, 1.0, v), 1.4);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1; // -1 .. +1
      const s2 = s * s;
      // Smoothly rounded absolute value so the 剣弁 fold reads like thick velvet ribbon
      const smoothAbsS = Math.sqrt(s2 + 0.09) - 0.3;

      // Subtle firm center ridge lifting the velvety triangular point gracefully
      const tipDome = Math.max(0, 1 - smoothAbsS * 1.15);
      const tipLift = apexMask * tipDome * tipPointiness * lerp(0.01, 0.03, starFactor) * height;

      // Cylindrical cup wrapping (tightly cupped at base/bud -> broadly flat-cupped at open star)
      const arc = s * halfW;
      const wrapScale = (0.74 + 0.26 * Math.sin(v * Math.PI * 0.9)) * (0.94 + cupJitter * 0.14);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arc, starFactor * 0.4 * lerp(0.35, 1.0, openBlend));

      const cupDepth = -(1 - Math.cos(thetaWrap)) * cupRadius * lerp(0.92, 0.46, outerFactor);

      // Tight inner-bud hug when closed (releases cleanly as `coreOpen` opens!)
      const conePinch = smoothstep(0.42, 1.0, v) * coreFactor * lerp(0.26, 0.03, coreOpen);
      px *= 1 - conePinch;

      // Plush rolled-back flanks creating Krabat's bold velvety star corners:
      const marginRollBlend = lerp(s2, Math.pow(Math.max(0, smoothAbsS), 1.55), starFactor * 0.56);
      const curlAngle =
        marginRollBlend * shoulderCurlV * lerp(0.22, 0.86, t) * lerp(0.24, 0.98, openBlend);
      const flankBack = Math.sin(curlAngle) * shoulderCurlStrength * 0.62;
      const flankOut = (1 - Math.cos(curlAngle)) * shoulderCurlStrength * 0.68;

      // Slight velvety center point projection outward right near v=1
      const tipOutward =
        Math.pow(smoothstep(0.72, 1.0, v), 1.65) *
        tipDome *
        lerp(0.006, 0.022, starFactor) *
        openBlend *
        height;

      // Subtle low-frequency edge undulation so petals feel alive without losing crisp star form
      const edgeMask = Math.pow(v, 1.55) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 2.8 + rufflePhase + v * 1.8) * ruffleAmp * edgeMask * (0.4 + 0.6 * outerFactor);

      const normalOffset = cupDepth + flankOut + tipOutward + ripple;
      const tangentOffset = tipLift - flankBack * 0.34;

      let finalX = px * (1 - curlAngle * 0.06 * outerFactor);
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Gentle spiral twist so golden-angle petals nest gracefully like the reference photos
      const spiralTwist = twistOffset * v * lerp(0.9, 0.35, coreOpen) * (0.65 + 0.35 * coreFactor);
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

/**
 * Builds the urn-shaped receptacle / rose hip profile shared with the collision buffer.
 */
function getReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.068, -0.78),
    new THREE.Vector2(0.088, -0.60),
    new THREE.Vector2(0.135, -0.46),
    new THREE.Vector2(0.24, -0.30),
    new THREE.Vector2(0.305, -0.16),
    new THREE.Vector2(0.285, -0.06),
    new THREE.Vector2(0.215, -0.005),
    new THREE.Vector2(0.08, 0.005),
    new THREE.Vector2(0.0, 0.0),
  ];
}

function createReceptacleGeometry(segments = 32): THREE.LatheGeometry {
  const geo = new THREE.LatheGeometry(getReceptacleProfile(), segments);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Creates a sepal geometry updated dynamically with the bloom slider.
 */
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
  const maxHalfW = 0.14 * widthScale;

  // At bloom=0 sepals clasp tightly up around the dark pointed bud;
  // as petals spread open, sepals sweep gracefully outward and downward beneath them.
  const baseTilt = lerp(0.22, 2.02, Math.pow(bloom, 0.72));
  const extraCurl = lerp(0.26, 1.25, bloom) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Gently tapered rounded attachment base (no abrupt square tape tab!) -> slender acuminate tip
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth = Math.pow(1 - v, 0.96) * (0.58 + 0.54 * Math.sin(Math.pow(v, 0.72) * Math.PI * 0.88));
    const barb = Math.exp(-Math.pow((v - 0.5) / 0.07, 2)) * 0.2;
    const halfW = maxHalfW * (lerp(0.46, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.5)) * (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.4) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.1) * 0.048 * lerp(0.18, 1.0, bloom);

    // Hug the curved receptacle urn smoothly right on its outer surface (no internal clipping)
    const urnR = lerp(0.304, 0.312, baseBlend);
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

/**
 * Builds a single rose leaflet with geometric serrations (鋸歯) and soft midrib contour.
 */
function createSerratedLeafletGeometry(length: number, width: number, seed: number): THREE.BufferGeometry {
  const segsU = 20;
  const segsV = 44;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  const teethCount = 10 + Math.floor(rng() * 3);
  const asym = (rng() - 0.5) * 0.035;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseOutline = Math.pow(Math.sin(Math.pow(v, 0.84) * Math.PI), 0.78);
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
      const edgeWave = Math.pow(absS, 1.8) * Math.sin(v * Math.PI * 4.6 + seed) * width * 0.014 * toothMask;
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

/**
 * Builds a compound pinnate rose leaf and returns both its group and individual leaflet meshes
 * so the collision solver can test them against the flower head, stem, and other leaves.
 */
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

  const termGeo = createSerratedLeafletGeometry(0.98 * scale, 0.58 * scale, seed + 1);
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
    const latScale = pairIdx === 0 && leafletCount === 5 ? 0.78 : 0.9;
    for (const side of [-1, 1]) {
      const lGeo = createSerratedLeafletGeometry(
        0.74 * scale * latScale,
        0.46 * scale * latScale,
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
 * Builds a recurved shark-fin rose thorn (トゲ) with elongated base along the stem.
 */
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
 * Generates the complete procedural Rosa Orientis 'Krabat' (クラバート) rose assembly:
 * - Blackened crimson velvet pointed-star (剣弁) petals
 * - Golden stamens (雄しべ) & central pistils (雌しべ) unveiled when fully open
 * - Fresh-green sepals with silvery-white fuzzy margins (毛縁)
 * - Real-time spherical-shell & leaf collision solver preventing inter-organ penetration
 */
interface KrabatMaterials {
  petalMaterialBase: THREE.MeshPhysicalMaterial;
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

function createKrabatMaterials(maxAnisotropy: number): KrabatMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // === Materials ===
  // Deep blackened-crimson velvet MeshPhysicalMaterial:
  // roughnessMap carries 0.87..0.98 matte pile so direct reflections vanish like cut velvet,
  // while sheen=1.0 illuminates grazing angles and curled folds with rich ruby-crimson fire!
  const petalMaterialBase = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.021,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    sheen: 1.0,
    sheenColor: new THREE.Color('#900d20'),
    sheenRoughness: 0.58,
    clearcoat: 0.0,
    side: THREE.DoubleSide,
  });
  materials.push(petalMaterialBase);

  // Natural matte-satin deep olive-forest green serrated foliage matching dark-crimson Krabat
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dfe8d4'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    specularIntensity: 0.18,
    specularColor: new THREE.Color('#cdd8bc'),
    reflectivity: 0.16,
    sheen: 0.18,
    sheenColor: new THREE.Color('#4f7438'),
    sheenRoughness: 0.8,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  // Stem & receptacle (fresh olive-green matching Krabat buds)
  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#edf1e2'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.04,
    clearcoatRoughness: 0.65,
    reflectivity: 0.22,
    side: THREE.FrontSide,
  });
  materials.push(stemMaterial);

  // Sepals with distinctive silvery-white fuzzy margins (毛縁)
  const sepalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8efe0'),
    map: sepalTextures.map,
    bumpMap: sepalTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: sepalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.0,
    reflectivity: 0.14,
    sheen: 0.32,
    sheenColor: new THREE.Color('#d8e2ce'),
    sheenRoughness: 0.85,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  // Thorns (reddish-mahogany woody prickles)
  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#5a2626'),
    roughness: 0.42,
    metalness: 0.02,
    clearcoat: 0.25,
    clearcoatRoughness: 0.35,
  });
  materials.push(thornMaterial);

  // Golden stamen filament material (warm amber-gold)
  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e49b1a'),
    emissive: new THREE.Color('#3b1c00'),
    emissiveIntensity: 0.35,
    roughness: 0.56,
    metalness: 0.04,
    sheen: 0.4,
    sheenColor: new THREE.Color('#ffd05c'),
    sheenRoughness: 0.55,
  });
  materials.push(filamentMat);

  // Golden-saffron anther pollen capsule material
  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#542900'),
    emissiveIntensity: 0.52,
    roughness: 0.82,
    metalness: 0.0,
    sheen: 0.8,
    sheenColor: new THREE.Color('#ffd858'),
    sheenRoughness: 0.56,
  });
  materials.push(antherMat);

  // Central pistil style & stigma materials (warm cream-gold heart)
  const pistilStyleMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#d8d68a'),
    emissive: new THREE.Color('#282004'),
    emissiveIntensity: 0.2,
    roughness: 0.52,
    metalness: 0.0,
  });
  materials.push(pistilStyleMat);

  const pistilStigmaMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f5c036'),
    emissive: new THREE.Color('#442600'),
    emissiveIntensity: 0.38,
    roughness: 0.42,
    metalness: 0.0,
  });
  materials.push(pistilStigmaMat);

  const discMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#1d0407'),
    roughness: 0.96,
    metalness: 0.0,
  });
  materials.push(discMat);

  return {
    petalMaterialBase,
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

interface KrabatHeadLod {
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

function buildKrabatFlowerHead(mats: KrabatMaterials, lod: KrabatHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'FlowerHead';

  const rng = mulberry32(2016); // Rosa Orientis 'Krabat'
  const petals: PetalData[] = [];
  const { segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  for (let i = 0; i < PETAL_COUNT; i++) {
    const t = i / (PETAL_COUNT - 1);
    const angle = i * GOLDEN_ANGLE;
    const geo = createPetalGeometry(t, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterialBase);
    mesh.name = `Petal_${i}`;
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
      tipPointiness: 0.88 + t * 0.42 + rng() * 0.16,
      twistOffset: 0.16 * (1 - t) + 0.025 + (rng() - 0.5) * 0.045,
      rufflePhase: rng() * Math.PI * 2,
      ruffleAmp: 0.005 + rng() * 0.008,
      tiltJitter: (rng() - 0.5) * 0.032,
      radialJitter: (rng() - 0.5) * 0.008,
      cupJitter: (rng() - 0.5) * 0.05,
      segsU,
      segsV,
    });
  }

  const receptacleProfile = getReceptacleProfile();
  const receptacleGeo = createReceptacleGeometry(lod.lowPolyStamen ? 18 : 32);
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  const discGeo = new THREE.CylinderGeometry(0.255, 0.19, 0.09, lod.lowPolyStamen ? 16 : 28);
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
      height: lerp(0.23, 0.39, frac) * (0.9 + rng() * 0.2),
      leanJitter: (rng() - 0.5) * 0.16,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.92 + rng() * 0.38,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0042,
    0.0072,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.018, 0)
    : new THREE.CapsuleGeometry(0.0155, 0.018, 5, 8);
  antherGeo.scale(1.18, 0.82, 0.95);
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
      lerp(0.94, 1.0, s),
      lerp(0.64, 0.82, s),
      lerp(0.06, 0.22, s),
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
      radius: Math.sqrt(f) * 0.062,
      height: lerp(0.2, 0.26, rng()),
      lean: Math.sqrt(f) * 0.18 + (rng() - 0.5) * 0.05,
    });
  }
  const styleGeo = new THREE.CylinderGeometry(
    0.0046,
    0.0068,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  styleGeo.translate(0, 0.5, 0);
  geometries.push(styleGeo);
  const stigmaGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.0115, 0)
    : new THREE.SphereGeometry(0.0115, 8, 6);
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
      curlJitter: (rng() - 0.5) * 0.2,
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
    const stamenSpread = smoothstep(0.42, 1.0, bloom);
    const heightScale = lerp(0.68, 1.08, smoothstep(0.25, 0.92, bloom));
    let clampedCount = 0;

    stamenGroup.visible = bloom > 0.08;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const baseR = lerp(0.032, lerp(0.068, 0.148, sp.ringFrac), stamenSpread);
      const bx = Math.sin(sp.angle) * baseR;
      const bz = Math.cos(sp.angle) * baseR;
      const by = 0.055;

      const lean =
        lerp(0.06, lerp(0.18, 0.56, sp.ringFrac), stamenSpread) + sp.leanJitter * stamenSpread;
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
        const maxAllowed = Math.max(0.035, innerBound - 0.034);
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

      dummyScale.setScalar(sp.antherScale * lerp(0.55, 1.08, smoothstep(0.35, 0.85, bloom)));
      dummyQuat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 0.35));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }

    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;

    const pistilScale = lerp(0.62, 1.0, smoothstep(0.3, 0.9, bloom));
    for (let i = 0; i < PISTIL_COUNT; i++) {
      const ps = pistilSpecs[i];
      const bx = Math.sin(ps.angle) * ps.radius * lerp(0.6, 1.0, stamenSpread);
      const bz = Math.cos(ps.angle) * ps.radius * lerp(0.6, 1.0, stamenSpread);
      const by = 0.055;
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
      updatePetalGeometry(p, b);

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
          b < 0.75 ? 0.32 : 0.18,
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

export function createKrabatPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createKrabatMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildKrabatFlowerHead(mats, {
        segsU: 12,
        segsV: 10,
        sepalSegsU: 4,
        sepalSegsV: 8,
        stamenCount: 32,
        pistilCount: 8,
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

export function buildCrimsonRose(maxAnisotropy = 8, initialBloom = 0.56): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'KrabatRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createKrabatMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const head = buildKrabatFlowerHead(mats, {
    segsU: 22,
    segsV: 24,
    sepalSegsU: 8,
    sepalSegsV: 16,
    stamenCount: 84,
    pistilCount: 24,
    shellCols: 160,
    shellRows: 128,
    lowPolyStamen: false,
  });
  const { flowerHead, flowerCollisionMeshes } = head;
  flowerHead.position.set(0, 0.42, 0);
  group.add(flowerHead);

  // Slight poised botanical tilt
  flowerHead.rotation.x = 0.08;
  flowerHead.rotation.z = -0.04;
  flowerHead.updateMatrix();
  const receptacleJoin = new THREE.Vector3(0, -0.72, 0).applyMatrix4(flowerHead.matrix);

  // === Slightly Curved Stem ===
  const stemCurve = new THREE.CatmullRomCurve3([
    receptacleJoin,
    new THREE.Vector3(receptacleJoin.x + 0.04, -1.25, receptacleJoin.z - 0.03),
    new THREE.Vector3(-0.08, -2.35, 0.06),
    new THREE.Vector3(-0.22, -3.55, 0.14),
    new THREE.Vector3(-0.28, -4.45, 0.16),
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#9aa872', roughness: 0.85 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === Thorns along the stem ===
  const thornGeo = createThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.16, angle: 0.55, scale: 0.85 },
    { t: 0.25, angle: 2.75, scale: 0.95 },
    { t: 0.36, angle: -1.1, scale: 1.05 },
    { t: 0.45, angle: 1.4, scale: 1.0 },
    { t: 0.58, angle: 3.65, scale: 1.12 },
    { t: 0.67, angle: -0.25, scale: 1.02 },
    { t: 0.78, angle: 2.15, scale: 0.95 },
    { t: 0.87, angle: -1.75, scale: 0.9 },
  ];

  const upRef = new THREE.Vector3(0, 1, 0);
  thornPlacements.forEach((tp, idx) => {
    const pt = stemCurve.getPoint(tp.t);
    const tangent = stemCurve.getTangent(tp.t).normalize();
    const axis = tangent.clone().negate();
    const ref = Math.abs(axis.dot(upRef)) > 0.98 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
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

  // === Compound Serrated Leaves (3 nodes along the stem) ===
  const leafNodeSpecs: { t: number; azimuth: number; pitch: number; scale: number; leaflets: 3 | 5; seed: number }[] = [
    { t: 0.24, azimuth: 1.08, pitch: -0.22, scale: 0.9, leaflets: 3, seed: 301 },
    { t: 0.48, azimuth: 2.86, pitch: -0.2, scale: 1.06, leaflets: 5, seed: 402 },
    { t: 0.72, azimuth: -1.32, pitch: -0.18, scale: 0.96, leaflets: 5, seed: 503 },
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

    // Resolve compound leaf collisions against flower head (petals + sepals), stem & other leaves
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

  // Build initial state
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
