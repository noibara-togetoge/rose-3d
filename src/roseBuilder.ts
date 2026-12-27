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
const PETAL_COUNT = 32;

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
 * Evaluates the FLAT (unfolded) botanical half-width profile of a Rosa Orientis 'Krabat' petal.
 * Real Krabat 剣弁 petals are broad, lush velvet obovate petals whose upper-left and upper-right
 * rounded corners fold/roll tightly backward behind two straight diagonal crease lines meeting
 * at v = 1.0. Keeping the flat profile broad provides substantial velvet ear area to form the
 * thick rolled-under scrolls and crisp straight-edged 5-pointed star corners in the Oct photos.
 */
function petalWidthProfile(v: number, t: number): number {
  const vv = clamp01(v);
  const starFactor = smoothstep(0.16, 0.82, t);
  const peakV = lerp(0.64, 0.55, starFactor);
  const claw = lerp(0.24, 0.3, starFactor) * Math.pow(1 - vv, 2.0);

  if (vv <= peakV) {
    const f = vv / peakV;
    const roundedRise = Math.pow(Math.sin(f * Math.PI * 0.5), lerp(0.46, 0.54, starFactor));
    return Math.max(0, claw + roundedRise * lerp(0.98, 1.06, starFactor));
  }

  const f = (vv - peakV) / (1 - peakV);
  // Broad lush shoulders (power 0.54..0.76) provide genuine velvet material for the backward roll!
  const power = lerp(0.54, 0.76, starFactor);
  const flank = Math.pow(Math.max(0, 1 - f), power);
  return Math.max(0, flank * lerp(0.98, 1.06, starFactor));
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
  const outerStarGuard = smoothstep(0.76, 0.98, t);

  // Smooth stage curves:
  // `outerOpen`: opens into bold 5-pointed origami velvet stars by exhibition bloom (0.56)
  // `coreOpen`: stays tightly coiled with ZERO stamens showing at 0.56 (Photos 1 & 3), then reveals golden stamens!
  const outerOpen = Math.pow(bloom, 0.84);
  const coreOpen = smoothstep(0.64, 1.0, bloom);
  const openBlend = lerp(coreOpen, outerOpen, smoothstep(0.0, 0.52, t));
  const openFold = smoothstep(0.12, 0.52, bloom);

  // Dimensions: tight architectural high center + dramatic long outer 5-pointed velvet star rays
  const height =
    (lerp(0.84, 1.18, Math.pow(t, 0.9)) + outerStarGuard * 0.18 * smoothstep(0.22, 0.6, bloom)) *
    heightScale *
    lerp(0.92, 1.06, bloom);
  const maxHalfWidth = lerp(0.36, 0.84, Math.pow(t, 0.64)) * widthScale;

  // Attachment ring on the receptacle dome (snug overlapping claws prevent any green gap at closeup!)
  const budRBase = lerp(0.022, 0.205, Math.pow(t, 1.2));
  const openRBase = lerp(0.185, 0.272, Math.pow(t, 1.05));
  const rBase = lerp(budRBase, openRBase, lerp(coreOpen, bloom, smoothstep(0.0, 0.48, t))) + radialJitter;
  const openOuterDrop = smoothstep(0.68, 1.0, bloom) * Math.pow(t, 1.1) * 0.032;
  const yBase = lerp(0.145, -0.016, Math.pow(t, 0.85)) - coreOpen * coreFactor * 0.08 - openOuterDrop;

  // Architectural 3-tier Krabat tilt matching Photos 1, 2, 3:
  // Tight dense upright spiral heart -> bold angled mid pentagon/star walls -> wide outer 5-star rays!
  const budTilt = lerp(0.04, 0.26, Math.pow(t, 1.32));
  const exhibitionTilt =
    lerp(0.05, 0.48, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.26, 0.84, t) * lerp(0.34, 0.86, smoothstep(0.3, 0.96, t)) +
    outerStarGuard * 0.26;
  const fullOpenTilt = lerp(0.84, 1.72, Math.pow(t, 0.82));
  const tiltStage1 = lerp(budTilt, exhibitionTilt, smoothstep(0.06, 0.56, bloom));
  const tilt = lerp(tiltStage1, fullOpenTilt, smoothstep(0.56, 1.0, bloom)) + tiltJitter * (0.26 + 0.74 * bloom);

  // Firm straight-prow mid-spine with subtle cupped base and crisp outer star spread (Photo 2!)
  const bellyBulgeAngle = lerp(0.16, 0.12, t) * lerp(1.0, 0.5, openBlend);
  const upperCupAngle = lerp(0.28, 0.14, t) * lerp(1.05, 0.34, openBlend);
  const baseLipCurl =
    lerp(0.08, 0.36, Math.pow(t, 1.0)) * lerp(0.14, 0.88, openBlend) +
    outerStarGuard * smoothstep(0.2, 0.62, bloom) * 0.16;

  // Cross-sectional wrapping radius (tight bud cone -> crisp architectural origami plane)
  const baseCupRadius = lerp(0.17, 0.96, Math.pow(t, 0.96)) * lerp(0.82, 1.48, openBlend);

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
    const cupPhase = smoothstep(0.08, 0.62, v);
    const lipPhase = Math.pow(smoothstep(0.5, 0.98, v), 1.45);
    const phi =
      tilt +
      bellyBulgeAngle * (1 - smoothstep(0.0, 0.4, v)) -
      upperCupAngle * Math.sin(cupPhase * Math.PI * 0.86) +
      baseLipCurl * lipPhase;

    phiArr[j] = phi;
    sy[j] = curY;
    sz[j] = curZ;

    if (j < segsV) {
      const vMid = v + dv * 0.5;
      const cupMid = smoothstep(0.08, 0.62, vMid);
      const lipMid = Math.pow(smoothstep(0.5, 0.98, vMid), 1.45);
      const phiMid =
        tilt +
        bellyBulgeAngle * (1 - smoothstep(0.0, 0.4, vMid)) -
        upperCupAngle * Math.sin(cupMid * Math.PI * 0.86) +
        baseLipCurl * lipMid;
      curY += Math.cos(phiMid) * segLen;
      curZ += Math.sin(phiMid) * segLen;
    }
  }

  // Origami 剣弁 straight-edge triangle reference (engages early across mid-rings for nested velvet stars!)
  const vFoldStart = lerp(0.46, 0.32, starFactor);
  const foldStartHalfW = maxHalfWidth * petalWidthProfile(vFoldStart, t);
  const foldStrength = lerp(0.34, 1.0, smoothstep(0.08, 0.48, t)) * openFold;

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

    // Flatten the upper blade cleanly across mid & outer rings so nested geometric velvet stars pop!
    const upperFlatten = smoothstep(0.32, 0.84, v) * lerp(0.34, 1.0, starFactor) * openFold;
    const cupRadius = baseCupRadius + v * lerp(0.1, 0.54, t) * lerp(0.55, 1.54, openBlend);
    const maxWrapAngle = lerp(1.56, 0.54, outerFactor) * lerp(1.06, 0.52, openBlend);

    // === True Botanical Origami 剣弁 Velvet Scroll ===
    // Straight diagonal fold lines from (foldStartHalfW, vFoldStart) to (0, 1.0) give Krabat's
    // unmistakable crisp 5-pointed dark-velvet star + nested pentagon mid-rings (Photos 1 & 3),
    // while generous rounded upper ears roll tightly backward into thick velvet cuffs (Photo 2)!
    let rollHingeS = 1.0;
    let rollTotal = 0.0;
    if (v > vFoldStart && halfW > 1e-5 && foldStrength > 0.02) {
      const fTri = (v - vFoldStart) / (1 - vFoldStart);
      // Straight-edged origami triangle (~56..66 deg bold velvet star apex!)
      const triWidth = foldStartHalfW * Math.pow(Math.max(0, 1 - fTri), 0.96);
      const targetS = clamp01(triWidth / halfW);
      const creaseRamp = smoothstep(0.0, 0.18, fTri) * foldStrength;
      rollHingeS = lerp(1.0, Math.max(0.12, targetS * 0.92), creaseRamp);
      const tipCleanTaper = 1 - smoothstep(0.92, 1.0, v) * 0.65;
      rollTotal =
        smoothstep(0.0, 0.26, fTri) *
        tipCleanTaper *
        foldStrength *
        lerp(1.85, 2.64, smoothstep(0.14, 0.78, t)) *
        (0.92 + tipPointiness * 0.08);
    }

    const apexMask = Math.pow(smoothstep(0.62, 1.0, v), 1.45);

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1; // -1 .. +1
      const absS = Math.abs(s);
      const signS = s < 0 ? -1 : 1;
      const s2 = s * s;

      // Subtle firm central keel & apex poise (never pulls into a skinny spike)
      const tipDome = Math.max(0, 1 - absS * 1.15);
      const tipLift = apexMask * tipDome * tipPointiness * lerp(0.008, 0.026, starFactor * openFold) * height;
      const keelCrease =
        -Math.exp(-s2 / 0.075) * smoothstep(0.42, 0.96, v) * starFactor * openFold * 0.02 * height;

      // 1) Base concave cup across the flat front velvet triangle (up to rollHingeS)
      const innerAbsS = Math.min(absS, rollHingeS);
      const arcInner = signS * innerAbsS * halfW;
      const wrapScale =
        (0.76 + 0.24 * Math.sin(v * Math.PI * 0.9)) *
        (0.94 + cupJitter * 0.12) *
        (1 - upperFlatten * 0.64);
      const rawTheta = (arcInner / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = Math.sin(thetaWrap) * cupRadius;
      px = lerp(px, arcInner, starFactor * 0.58 * openFold);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.9, 0.34, outerFactor) *
        (1 - upperFlatten * 0.58);

      // 2) C1 Cylindrical Backward Velvet Scroll for the folded upper ears (absS > rollHingeS)
      let scrollOut = 0;
      let scrollBackTan = 0;
      if (absS > rollHingeS && halfW > 1e-5) {
        const wRoll = (absS - rollHingeS) / Math.max(1e-5, 1 - rollHingeS);
        const stripLen = (1 - rollHingeS) * halfW;
        if (rollTotal < 1e-4) {
          px += signS * wRoll * stripLen;
        } else {
          const alpha = wRoll * rollTotal;
          const rRoll = (stripLen / rollTotal) * 0.86;
          const dx = rRoll * Math.sin(alpha);
          const dn = rRoll * (1 - Math.cos(alpha));
          px += signS * dx;
          scrollOut = dn * 1.08;
          scrollBackTan = -dn * 0.4;
        }
      }

      // Tight inner-bud hug when closed (releases cleanly as `coreOpen` opens!)
      const conePinch = smoothstep(0.38, 1.0, v) * coreFactor * lerp(0.28, 0.03, coreOpen);
      px *= 1 - conePinch;

      // Subtle low-frequency edge undulation so petals feel organic while keeping razor origami lines
      const edgeMask = Math.pow(v, 1.65) * (0.2 + 0.8 * s2);
      const ripple =
        Math.sin(s * 2.6 + rufflePhase + v * 1.7) * ruffleAmp * 0.4 * edgeMask * (0.4 + 0.6 * outerFactor);

      const normalOffset = cupDepth + scrollOut + keelCrease + ripple;
      const tangentOffset = tipLift + scrollBackTan;

      let finalX = px;
      let finalY = spineY + normY * normalOffset + tanY * tangentOffset;
      let finalZ = spineZ + normZ * normalOffset + tanZ * tangentOffset;

      // Graceful spiral twist so golden-angle petals nest crisply in the high-centered heart
      const spiralTwist = twistOffset * v * lerp(0.92, 0.32, coreOpen) * (0.68 + 0.32 * coreFactor);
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
    sheenColor: new THREE.Color('#a41228'),
    sheenRoughness: 0.56,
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

    stamenGroup.visible = bloom > 0.62;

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
        segsU: 20,
        segsV: 16,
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
    segsU: 34,
    segsV: 28,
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
