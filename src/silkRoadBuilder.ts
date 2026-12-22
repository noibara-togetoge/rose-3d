import * as THREE from 'three';
import {
  createSilkRoadLeafTextures,
  createSilkRoadPetalTextures,
} from './silkRoadTextures';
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

interface SilkRoadPetalData {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  index: number;
  t: number; // 0 (vibrant tangerine-orange inner rosette heart) -> 1 (calm coral-pink outer petal)
  angle: number; // golden angle azimuth
  widthScale: number;
  heightScale: number;
  cupDepthScale: number;
  tipNotch: number;
  tipPoint: number;
  twistOffset: number;
  rufflePhase: number;
  ruffleFreq: number;
  ruffleAmp: number;
  tiltJitter: number;
  radialJitter: number;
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
const PETAL_COUNT = 80; // Intricate multi-petaled delicate rosette (繊細な多弁ロゼット咲き!)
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

/**
 * Delicate rim-aligned petal silhouette for Rosa Orientis Progressio 'Silk Road' (シルクロード):
 * - Slender, refined, finely-waved petals — narrower and more intricate than antique cabbage roses,
 *   giving the 80-petal rosette its unmistakable exotic, finely-layered lotus/dahlia-like texture!
 * - Subtle alternation between gently notched obcordate rims and softly pointed delicate tips
 *   on mid/outer tiers for organic botanical complexity.
 */
function evalSilkRoadPetalCoords(
  s: number,
  v: number,
  t: number,
  tipNotch: number,
  tipPoint: number
): { xNorm: number; vEff: number } {
  const s2 = s * s;
  const cosTerm = Math.max(0, Math.cos(s * Math.PI * 0.495));
  const notchDip = Math.exp(-s2 * 18.0) * tipNotch;
  // Delicate subtle central cusp on selected mid/outer petals (exotic Silk Road petal rhythm!)
  const fineCusp = Math.exp(-s2 * 24.0) * tipPoint * smoothstep(0.28, 0.9, t);
  const rimY = Math.max(
    0.16,
    0.16 + 0.84 * Math.pow(cosTerm, lerp(0.56, 0.72, t)) - notchDip + fineCusp
  );

  // Slender refined silhouette in inner rosette expanding to graceful obovate outer petals
  const rimX = Math.sin(s * Math.PI * lerp(0.68, 0.74, t)) / Math.sin(Math.PI * 0.72);
  const vEff = v * rimY;
  const xNorm = lerp(s * 0.16, rimX, Math.pow(v, lerp(0.62, 0.68, t)));
  return { xNorm, vEff };
}

/**
 * Creates a Silk Road petal BufferGeometry with UVs and its signature radiant color transition:
 * - Inner delicate rosette heart (t = 0.00..0.44): glowing vibrant tangerine / apricot-orange
 * - Mid overlapping tiers (t = 0.36..0.78): warm luminous coral-orange melting to coral-pink
 * - Outer spreading tiers (t = 0.72..1.00): calm, exotic muted coral-pink / dusty salmon-rose
 *   with warm orange-coral warmth along the claw & subtle luminous silk-pink petal lips!
 */
function createSilkRoadPetalGeometry(
  t: number,
  petalIndex: number,
  tipNotch: number,
  tipPoint: number,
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

  // Radial color transition: vibrant orange heart -> coral-orange mid -> calm coral-pink outer!
  const heartOrange = 1 - smoothstep(0.06, 0.56, t);
  const midCoralOrange = 1 - smoothstep(0.28, 0.82, t);
  const outerCoralPink = smoothstep(0.52, 1.0, t);

  // Subtle organic per-petal hue & value rhythm so all 80 delicate petals read distinctly!
  const toneJitter = (((petalIndex * 41) % 11) / 10 - 0.5) * 0.075;
  const warmShift = (((petalIndex * 19) % 7) / 6 - 0.5) * 0.045;

  const tmpColor = new THREE.Color();

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);
      const { xNorm, vEff } = evalSilkRoadPetalCoords(s, v, t, tipNotch, tipPoint);
      const idx = j * cols + i;

      uvs[idx * 2] = clamp01(0.5 + xNorm * 0.46);
      uvs[idx * 2 + 1] = clamp01(vEff);

      const rimRibbon = smoothstep(0.7, 0.99, v) * (0.74 + 0.26 * (1 - absS * 0.35));

      // Base: richer exotic coral-pink / warm rose-coral on outer spreading petals
      let r = 0.96;
      let g = 0.445;
      let b = 0.465;

      // Mid-tiers: vivid glowing tangerine-coral transition (orange melting into coral-pink!)
      const localMid = clamp01(midCoralOrange * (1 - rimRibbon * 0.2));
      r = lerp(r, 0.995, localMid * 0.86);
      g = lerp(g, 0.415, localMid * 0.84);
      b = lerp(b, 0.255, localMid * 0.88);

      // Inner delicate rosette heart: vibrant luminous mandarin / tangerine orange core!
      const localHeart = clamp01(heartOrange * (1 - rimRibbon * 0.14));
      r = lerp(r, 1.0, localHeart * 0.94);
      g = lerp(g, 0.395, localHeart * 0.92);
      b = lerp(b, 0.115, localHeart * 0.94);

      // Deep warm burnt-tangerine inter-bounce glow down in the petal claws
      const clawDepth = Math.exp(-Math.pow(vEff / 0.42, 1.5));
      const clawStrength = clawDepth * lerp(0.82, 0.44, outerCoralPink);
      r = lerp(r, 0.93, clawStrength);
      g = lerp(g, 0.27, clawStrength);
      b = lerp(b, 0.11, clawStrength);

      // Calm exotic coral-rose cooling along outermost mature margins (vibrant, not washed out)
      const outerFade = outerCoralPink * smoothstep(0.45, 0.98, v);
      r = lerp(r, 0.935, outerFade * 0.34);
      g = lerp(g, 0.505, outerFade * 0.36);
      b = lerp(b, 0.535, outerFade * 0.44);

      // Sculptural crevice occlusion between the 80 tightly nested rosette petals
      const creviceOcclusion = lerp(0.58, 1.0, smoothstep(0.05, 0.78, vEff));
      const innerCrevice = lerp(0.84, 0.95, t);
      const shadeMul = lerp(creviceOcclusion * innerCrevice, 1.0, rimRibbon * 0.88);
      r *= lerp(shadeMul, 1.0, 0.38);
      g *= lerp(shadeMul, 1.0, 0.06);
      b *= lerp(shadeMul, 1.0, 0.04);

      // Delicate luminous silk-petal lip highlight (warm apricot inside -> luminous coral outside)
      const rimTargetR = lerp(1.0, 0.98, outerCoralPink);
      const rimTargetG = lerp(0.64, 0.65, outerCoralPink);
      const rimTargetB = lerp(0.36, 0.66, outerCoralPink);
      const rimStrength = rimRibbon * lerp(0.28, 0.34, t);
      r = lerp(r, rimTargetR, rimStrength);
      g = lerp(g, rimTargetG, rimStrength);
      b = lerp(b, rimTargetB, rimStrength);

      r += toneJitter * 0.55 + warmShift * 0.3;
      g += toneJitter * 0.78 + warmShift * 0.45;
      b += toneJitter * 0.72 - warmShift * 0.65;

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
 * Updates one of Silk Road's 80 delicate rosette petals across bloom 0 -> 1:
 *
 * - bloom = 0.00: Charming plump orange-coral ovoid bud cradled by crisp sepals.
 * - bloom = 0.35: Radiant orange cupped rosette opening its outer coral-pink skirt.
 * - bloom = 0.68..0.75: Signature Rosa Orientis Progressio 'Silk Road' intricate flat-cupped
 *   rosette —
 *     * Outer ~26 petals unfurl gracefully into a broad, flat-to-gently-reflexed coral-pink skirt
 *       with delicate finely-ruffled rims.
 *     * Middle ~28 petals form shimmering concentric overlapping tiers transitioning from
 *       coral-pink to warm orange-coral.
 *     * Inner ~26 slender delicate orange petals nest compactly & flatly over the heart in
 *       4-lobed quartered swirls (クォーターロゼット風の繊細な中心渦!), forming a dense,
 *       exotic flat rosette face rather than a tall HT cone or hollow teacup!
 * - bloom = 1.00: Lush fully expanded exotic flat rosette with softly reflexed outer coral tiers
 *   and densely pleated apricot-orange central button cushion.
 */
function updateSilkRoadPetalGeometry(petal: SilkRoadPetalData, bloom: number): void {
  const {
    mesh,
    t,
    angle,
    widthScale,
    heightScale,
    cupDepthScale,
    tipNotch,
    tipPoint,
    twistOffset,
    rufflePhase,
    ruffleFreq,
    ruffleAmp,
    tiltJitter,
    radialJitter,
    asymBias,
    quarterPhase,
    segsU,
    segsV,
  } = petal;

  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const innerCore = 1 - smoothstep(0.0, 0.44, t);
  const midZone = smoothstep(0.18, 0.52, t) * (1 - smoothstep(0.72, 0.92, t));
  const outerSkirt = smoothstep(0.68, 0.96, t);
  const outerFactor = Math.pow(t, 0.96);

  // Exotic 4-lobe quartered rosette modulation inside the dense inner heart!
  const quarterSwirl =
    Math.sin(angle * 4.0 + quarterPhase + t * 2.2) * innerCore * smoothstep(0.28, 1.0, bloom);
  const outerWave = Math.sin(angle * 5.0 + 0.5) * outerSkirt * smoothstep(0.22, 1.0, bloom);

  const outerOpen = Math.pow(bloom, 0.78);
  const midOpen = Math.pow(bloom, 0.88);
  const coreOpen = smoothstep(0.24, 1.0, bloom);
  const openBlend = lerp(
    coreOpen,
    lerp(midOpen, outerOpen, smoothstep(0.45, 0.88, t)),
    smoothstep(0.08, 0.52, t)
  );

  // Delicate small-to-medium (小中輪) flat rosette proportions:
  // Compact, short inner petals (0.48..0.72) nested inside graceful spreading outer tiers (1.06)
  // so the bloom forms a lush flat-faced rosette cushion instead of a tall cup!
  const height =
    lerp(0.48, 1.06, Math.pow(t, 0.68)) * heightScale * lerp(0.86, 1.04, bloom);
  // Refined slender-to-medium delicate petals (distinctly finer than chunky round cups!)
  const maxHalfWidth =
    lerp(0.22, 0.56, Math.pow(t, 0.74)) * widthScale * lerp(0.88, 1.04, bloom);

  // Tightly packed central attachment ring so the rosette eye stays brimming with petals!
  const budRBase = lerp(0.028, 0.23, Math.pow(t, 1.15));
  const openRBase = lerp(0.036, 0.295, Math.pow(t, 1.06));
  const rBase = lerp(budRBase, openRBase, openBlend) + radialJitter;

  // Flat-cushion rosette height profile (inner heart stays low and flush with the saucer plane!)
  const budYBase = lerp(0.095, -0.025, Math.pow(t, 0.88));
  const openYBase = lerp(0.055, -0.068, Math.pow(t, 0.84));
  const yBase = lerp(budYBase, openYBase, openBlend);

  // Spine tilt:
  // - Bud: neat upright rounded ovoid (0.05..0.34)
  // - Mid-rosette (bloom ~ 0.68): compact quartered orange center (0.18..0.82) framed by
  //   gracefully spreading flat coral-pink mid/outer tiers (0.94..1.52)!
  // - Full bloom (bloom = 1.0): expansive flat-to-gently-reflexed exotic rosette (0.34..1.72)!
  const budTilt = lerp(0.05, 0.34, Math.pow(t, 1.2));
  const midRosetteTilt =
    lerp(0.18, 0.78, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.32, 1.0, t) * lerp(0.26, 0.76, smoothstep(0.32, 1.0, t));
  const fullRosetteTilt =
    lerp(0.34, 1.02, smoothstep(0.0, 0.44, t)) +
    smoothstep(0.3, 1.0, t) * lerp(0.28, 0.74, smoothstep(0.3, 1.0, t));

  const tiltStage1 = lerp(budTilt, midRosetteTilt, smoothstep(0.0, 0.68, bloom));
  const tilt =
    lerp(tiltStage1, fullRosetteTilt, smoothstep(0.64, 1.0, bloom)) +
    quarterSwirl * 0.18 +
    outerWave * 0.08 +
    tiltJitter * (0.24 + 0.76 * bloom);

  // Lower belly fullness + crisp rosette cupping inside -> flat/reflexed delicate lip outside!
  const bellyBulgeAngle = lerp(0.26, 0.1, outerFactor) * lerp(1.06, 0.56, openBlend);
  const upperInwardCup =
    (lerp(0.95, 0.24, outerFactor) * (1 - smoothstep(0.3, 1.0, bloom) * outerSkirt * 0.78) +
      midZone * 0.14 * (1 - smoothstep(0.75, 1.0, bloom))) *
    lerp(1.06, 0.58, openBlend);

  // Graceful outward silk lip curl on middle & outer petals
  const baseLipCurl =
    lerp(0.04, 0.44, Math.pow(t, 1.1)) *
    lerp(0.08, 1.0, smoothstep(0.22, 0.96, bloom)) *
    (1 + outerSkirt * 0.28);

  const baseCupRadius =
    lerp(0.14, 0.88, Math.pow(t, 0.88)) *
    lerp(0.76, 1.24, openBlend) *
    cupDepthScale;

  const dv = 1 / SPINE_SAMPLES;
  const segLen = height * dv;
  let curY = 0;
  let curZ = 0;

  const evalPhi = (vv: number): number => {
    const belly = bellyBulgeAngle * (1 - smoothstep(0.0, 0.42, vv));
    const cupIn = upperInwardCup * Math.pow(smoothstep(0.08, 0.92, vv), 1.08);
    const lipOut = baseLipCurl * Math.pow(smoothstep(0.56, 1.0, vv), 1.42);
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

  const maxWrapAngle = lerp(1.18, 0.58, openBlend * outerFactor);
  // Subtle quarter-rosette folding twist on inner delicate petals
  const spiralTwist =
    twistOffset * lerp(0.95, 0.45, outerFactor) * lerp(0.55, 1.0, bloom) +
    quarterSwirl * 0.34;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const s2 = s * s;

      const { xNorm, vEff } = evalSilkRoadPetalCoords(s, v, t, tipNotch, tipPoint);

      const fIdx = clamp01(vEff) * SPINE_SAMPLES;
      const k0 = Math.min(SPINE_SAMPLES - 1, Math.floor(fIdx));
      const frac = fIdx - k0;
      const spineY = spineYBuf[k0] + (spineYBuf[k0 + 1] - spineYBuf[k0]) * frac;
      const spineZ = spineZBuf[k0] + (spineZBuf[k0 + 1] - spineZBuf[k0]) * frac;
      const phi = spinePhiBuf[k0] + (spinePhiBuf[k0 + 1] - spinePhiBuf[k0]) * frac;

      const normY = -Math.sin(phi);
      const normZ = Math.cos(phi);

      const cupRadius = baseCupRadius + vEff * lerp(0.05, 0.32, openBlend);
      const arc = xNorm * maxHalfWidth;
      const wrapScale = 0.85 + 0.15 * Math.sin(vEff * Math.PI * 0.9);
      const rawTheta = (arc / Math.max(0.11, cupRadius)) * wrapScale;
      const thetaWrap = Math.max(-maxWrapAngle, Math.min(maxWrapAngle, rawTheta));

      let px = lerp(Math.sin(thetaWrap) * cupRadius, arc, openBlend * outerFactor * 0.28);

      const cupVertFade = smoothstep(0.05, 0.36, vEff);
      const cupDepth =
        -(1 - Math.cos(thetaWrap)) *
        cupRadius *
        lerp(0.92, 0.44, openBlend * outerFactor) *
        cupVertFade;

      // Tuck tightly in bud so bloom=0 is a neat plump egg-shaped bud
      const budDomeHug = Math.pow(smoothstep(0.32, 1.0, vEff), 1.1) * (1 - openBlend) * 0.62;
      px *= 1 - budDomeHug;

      // Organic asymmetry
      px += asymBias * vEff * maxHalfWidth * 0.06;

      // Delicate fine rim wave / subtle exotic frill along the petal margins
      const edgeMask = Math.pow(v, 1.55) * smoothstep(0.24, 0.86, vEff);
      const ripple =
        (Math.sin(s * ruffleFreq + rufflePhase + vEff * 1.8) +
          Math.sin(s * ruffleFreq * 1.9 - rufflePhase + vEff * 2.4) * 0.34) *
        ruffleAmp *
        lerp(0.22, 1.0, bloom) *
        edgeMask;

      // Delicate reverse roll on outer guard corners accentuating the pointed/waved silhouette
      const cornerRoll =
        s2 *
        smoothstep(0.55, 1.0, v) *
        lerp(0.02, 0.095, outerSkirt) *
        smoothstep(0.25, 0.95, bloom);

      const normalDisp = cupDepth + ripple + cornerRoll;

      let finalX = px;
      let finalY = spineY + normY * normalDisp;
      let finalZ = spineZ + normZ * normalDisp;

      const twistAngle = spiralTwist * vEff;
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

/** Trim, neat rounded-ovoid receptacle for Silk Road's small-to-medium rosette blooms. */
function getSilkRoadReceptacleProfile(): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.056, -0.68),
    new THREE.Vector2(0.078, -0.54),
    new THREE.Vector2(0.165, -0.4),
    new THREE.Vector2(0.265, -0.25),
    new THREE.Vector2(0.292, -0.13),
    new THREE.Vector2(0.275, -0.04),
    new THREE.Vector2(0.215, 0.0),
    new THREE.Vector2(0.08, 0.01),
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

function updateSepalGeometry(sepal: SepalData, bloom: number): void {
  const { mesh, lengthScale, widthScale, curlJitter, segsU, segsV } = sepal;
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const cols = segsU + 1;
  const rows = segsV + 1;

  const length = 1.08 * lengthScale;
  const maxHalfW = 0.145 * widthScale;

  const baseTilt = lerp(0.18, 2.24, Math.pow(bloom, 0.65));
  const extraCurl = lerp(-0.18, 0.56, smoothstep(0.08, 0.95, bloom)) + curlJitter;

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseBlend = smoothstep(0.0, 0.14, v);
    const bodyWidth =
      Math.pow(1 - v, 1.02) * (0.64 + 0.44 * Math.sin(Math.pow(v, 0.62) * Math.PI * 0.86));
    const barb =
      Math.exp(-Math.pow((v - 0.48) / 0.06, 2)) * 0.22 +
      Math.exp(-Math.pow((v - 0.68) / 0.05, 2)) * 0.14;
    const halfW =
      maxHalfW *
      (lerp(0.58, 1.0, baseBlend) * bodyWidth + barb * (1 - v * 0.45)) *
      (v > 0.96 ? (1 - v) / 0.04 : 1);

    const segAngle = baseTilt + Math.pow(v, 1.3) * extraCurl;
    const sCurve = Math.sin(v * Math.PI * 1.15) * 0.032 * lerp(0.15, 1.0, bloom);

    const urnR = lerp(0.265, 0.285, baseBlend);
    const spineR =
      urnR +
      Math.sin(segAngle * 0.88) * (v * length * 0.84) +
      Math.pow(v, 1.8) * lerp(-0.08, 0.1, bloom);
    const spineY =
      lerp(-0.12, -0.075, baseBlend) +
      Math.cos(segAngle * 0.94) * (v * length * 0.84) -
      Math.pow(v, 2.1) * lerp(0.0, 0.18, bloom) +
      sCurve;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const px = s * halfW;
      const keel = (1 - Math.abs(s)) * 0.016 * (1 - v * 0.6);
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
 * Creates Rosa Orientis Progressio 'Silk Road's unmistakable CHARMINGLY ROUNDED LEAFLET
 * (丸っこい葉っぱ — broad orbicular-ovate / sub-rotund silhouette with a soft rounded apex!):
 * - Width-to-length ratio ~0.84 (compared to ~0.55 on standard pointed rose leaflets!)
 * - Plump rounded base and full circular-oval cheeks swelling cleanly through the middle.
 * - Soft rounded-obtuse apex with only the tiniest charming mucronate tip (no sharp spear point!).
 * - Fine, gentle rounded marginal teeth that preserve the adorable rounded contour.
 */
function createSilkRoadRoundLeafletGeometry(
  length: number,
  width: number,
  seed: number
): THREE.BufferGeometry {
  const segsU = 20;
  const segsV = 42;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const rng = mulberry32(seed);
  // Gentle, fine rounded serrations that never break the cute round silhouette
  const teethCount = 11 + Math.floor(rng() * 2);
  const asym = (rng() - 0.5) * 0.022;

  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // True rounded-orbicular outline:
    // Full rounded base, broad circular-oval middle, and a soft rounded-obtuse apex!
    const circleArc = Math.pow(Math.sin(Math.pow(v, 0.92) * Math.PI), 0.52);
    // Very tiny soft tip taper only at the final 8% so the apex stays delightfully round
    const softApex = 1 - Math.pow(smoothstep(0.88, 1.0, v), 2.0) * 0.08;

    const toothMask = smoothstep(0.1, 0.22, v) * (1 - smoothstep(0.86, 0.97, v));
    const phase = v * teethCount;
    const frac = phase - Math.floor(phase);
    const gentleCrenate = Math.sin(frac * Math.PI);
    const serration = 1 + (gentleCrenate - 0.45) * 0.055 * toothMask;

    const halfW = width * 0.5 * circleArc * softApex * serration;
    // Compact plump gentle arch (less long droop than elongated modern HT leaves)
    const archY = -Math.pow(v, 1.72) * length * 0.15 + Math.sin(v * Math.PI) * length * 0.048;
    const zCoord = v * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const px = s * halfW + asym * v * width * 0.22;
      // Soft glossy spoon-cup contour with a gentle central midrib crease
      const smoothV = Math.sqrt(s * s + 0.14) - Math.sqrt(0.14);
      const vFold = smoothV * width * 0.095 * Math.sin(v * Math.PI * 0.94);
      const marginRoll = -Math.pow(absS, 2.2) * width * 0.052 * Math.sin(v * Math.PI);
      const pillow = Math.sin(v * Math.PI) * (1 - absS * absS) * width * 0.022;

      const py = archY + vFold + marginRoll + pillow;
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
 * Builds Silk Road's signature exotic compact 3- or 5-leaflet compound leaf composed of
 * plump, charmingly rounded glossy leaflets nestled snugly along a compact slender rachis!
 */
function createSilkRoadCompoundLeaf(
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

  // Compact neat rachis so the rounded leaflets cluster together in an exotic tidy silhouette
  const rachisLen = (leafletCount === 5 ? 1.38 : 0.92) * scale;
  const rachisCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0.1 * scale, rachisLen * 0.36),
    new THREE.Vector3(0, 0.06 * scale, rachisLen * 0.72),
    new THREE.Vector3(0, -0.09 * scale, rachisLen),
  ]);
  const rachisGeo = new THREE.TubeGeometry(rachisCurve, 16, 0.022 * scale, 8, false);
  disposables.push(rachisGeo);
  const rachisMesh = new THREE.Mesh(rachisGeo, stemMat);
  rachisMesh.castShadow = true;
  rachisMesh.receiveShadow = true;
  leafGroup.add(rachisMesh);

  // Small tidy stipules at the petiole base
  for (const side of [-1, 1] as const) {
    const stipGeo = new THREE.PlaneGeometry(0.11 * scale, 0.32 * scale, 2, 4);
    stipGeo.rotateX(Math.PI * 0.5);
    disposables.push(stipGeo);
    const stip = new THREE.Mesh(stipGeo, leafMat);
    stip.position.set(side * 0.045 * scale, 0.01 * scale, 0.16 * scale);
    stip.rotation.set(0.16, side * 0.18, side * -0.14);
    leafGroup.add(stip);
  }

  // Plump rounded terminal leaflet (width / length = 0.85 -> unmistakably round!)
  const termLen = 0.94 * scale;
  const termWidth = 0.8 * scale;
  const termGeo = createSilkRoadRoundLeafletGeometry(termLen, termWidth, seed + 1);
  disposables.push(termGeo);
  const termLeaflet = new THREE.Mesh(termGeo, leafMat);
  termLeaflet.position.copy(rachisCurve.getPoint(1));
  termLeaflet.rotation.set(0.22 + (rng() - 0.5) * 0.06, (rng() - 0.5) * 0.08, 0);
  termLeaflet.castShadow = true;
  termLeaflet.receiveShadow = true;
  leafGroup.add(termLeaflet);
  leaflets.push(termLeaflet);

  const pairSpecs =
    leafletCount === 5
      ? [
          { t: 0.4, scale: 0.76, yaw: 1.24 },
          { t: 0.74, scale: 0.88, yaw: 1.06 },
        ]
      : [{ t: 0.54, scale: 0.82, yaw: 1.16 }];

  pairSpecs.forEach((ps, pairIdx) => {
    const pt = rachisCurve.getPoint(ps.t);
    for (const side of [-1, 1]) {
      const lLen = 0.84 * scale * ps.scale;
      const lWidth = 0.72 * scale * ps.scale; // width / length = 0.86!
      const lGeo = createSilkRoadRoundLeafletGeometry(
        lLen,
        lWidth,
        seed + 30 + pairIdx * 11 + (side > 0 ? 1 : 2)
      );
      disposables.push(lGeo);
      const leaflet = new THREE.Mesh(lGeo, leafMat);
      leaflet.position.set(pt.x + side * 0.02 * scale, pt.y, pt.z);
      leaflet.rotation.order = 'YXZ';
      leaflet.rotation.y = side * (ps.yaw + (rng() - 0.5) * 0.1);
      leaflet.rotation.x = 0.18 + (rng() - 0.5) * 0.07;
      leaflet.rotation.z = side * -0.14;
      leaflet.castShadow = true;
      leaflet.receiveShadow = true;
      leafGroup.add(leaflet);
      leaflets.push(leaflet);
    }
  });

  return { group: leafGroup, leaflets };
}

function createSlenderThornGeometry(): THREE.BufferGeometry {
  const segsU = 10;
  const segsV = 10;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const positions = new Float32Array(cols * rows * 3);
  const uvs = new Float32Array(cols * rows * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.38);
    const radY = 0.056 * radiusFactor;
    const radZ = 0.022 * radiusFactor;
    const cx = v * 0.12;
    const cy = -Math.pow(v, 1.95) * 0.082;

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

interface SilkRoadMaterials {
  petalMaterial: THREE.MeshPhysicalMaterial;
  leafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  sepalMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  filamentMat: THREE.MeshPhysicalMaterial;
  antherMat: THREE.MeshPhysicalMaterial;
  pistilMat: THREE.MeshPhysicalMaterial;
  dispose: () => void;
}

function createSilkRoadMaterials(maxAnisotropy: number): SilkRoadMaterials {
  const materials: THREE.Material[] = [];
  const textureSets: ProceduralTextureSet[] = [];

  const petalTextures = createSilkRoadPetalTextures(maxAnisotropy);
  const sepalTextures = createSepalTextures(maxAnisotropy);
  const leafTextures = createSilkRoadLeafTextures(maxAnisotropy);
  const stemTextures = createStemTextures(maxAnisotropy);
  textureSets.push(petalTextures, sepalTextures, leafTextures, stemTextures);

  // Delicate luminous silk-satin orange -> coral-pink petal material
  const petalMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: petalTextures.map,
    bumpMap: petalTextures.bumpMap,
    bumpScale: 0.014,
    roughnessMap: petalTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    vertexColors: true,
    emissive: new THREE.Color('#7a2210'),
    emissiveIntensity: 0.055,
    sheen: 0.42,
    sheenColor: new THREE.Color('#ffd0b8'),
    sheenRoughness: 0.58,
    clearcoat: 0.02,
    clearcoatRoughness: 0.72,
    side: THREE.DoubleSide,
  });
  materials.push(petalMaterial);

  // Healthy spotless Type-0 glossy rounded foliage (艶のある丸っこい照り葉!)
  const leafMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eef5e4'),
    map: leafTextures.map,
    bumpMap: leafTextures.bumpMap,
    bumpScale: 0.018,
    roughnessMap: leafTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.36,
    clearcoatRoughness: 0.28,
    specularIntensity: 0.58,
    specularColor: new THREE.Color('#dcecd0'),
    reflectivity: 0.44,
    sheen: 0.16,
    sheenColor: new THREE.Color('#6a9850'),
    sheenRoughness: 0.68,
    side: THREE.DoubleSide,
  });
  materials.push(leafMaterial);

  const stemMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e6f0d6'),
    map: stemTextures.map,
    bumpMap: stemTextures.bumpMap,
    bumpScale: 0.01,
    roughnessMap: stemTextures.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
    clearcoat: 0.06,
    clearcoatRoughness: 0.6,
    reflectivity: 0.2,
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
    clearcoat: 0.04,
    clearcoatRoughness: 0.68,
    reflectivity: 0.18,
    sheen: 0.24,
    sheenColor: new THREE.Color('#d2e2bc'),
    sheenRoughness: 0.82,
    side: THREE.DoubleSide,
  });
  materials.push(sepalMaterial);

  const thornMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#864838'),
    roughness: 0.52,
    metalness: 0.02,
    clearcoat: 0.08,
    clearcoatRoughness: 0.54,
  });
  materials.push(thornMaterial);

  const filamentMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#f7d074'),
    emissive: new THREE.Color('#7a480a'),
    emissiveIntensity: 0.2,
    roughness: 0.56,
    metalness: 0.0,
  });
  materials.push(filamentMat);

  const antherMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    emissive: new THREE.Color('#9a5408'),
    emissiveIntensity: 0.34,
    roughness: 0.72,
    metalness: 0.0,
  });
  materials.push(antherMat);

  const pistilMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8c474'),
    emissive: new THREE.Color('#6a4412'),
    emissiveIntensity: 0.16,
    roughness: 0.68,
    metalness: 0.0,
  });
  materials.push(pistilMat);

  return {
    petalMaterial,
    leafMaterial,
    stemMaterial,
    sepalMaterial,
    thornMaterial,
    filamentMat,
    antherMat,
    pistilMat,
    dispose: () => {
      materials.forEach((m) => m.dispose());
      textureSets.forEach((t) => t.dispose());
    },
  };
}

interface SilkRoadHeadLod {
  petalCount: number;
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

function buildSilkRoadFlowerHead(mats: SilkRoadMaterials, lod: SilkRoadHeadLod) {
  const geometries: THREE.BufferGeometry[] = [];
  const flowerHead = new THREE.Group();
  flowerHead.name = 'SilkRoadFlowerHead';

  const rng = mulberry32(7200 + (lod.seedOffset ?? 0));
  const petals: SilkRoadPetalData[] = [];
  const { petalCount, segsU, segsV, sepalSegsU, sepalSegsV } = lod;

  const basePhase = rng() * Math.PI * 2;
  for (let i = 0; i < petalCount; i++) {
    const t = i / Math.max(1, petalCount - 1);
    const angle = basePhase + i * GOLDEN_ANGLE + (rng() - 0.5) * 0.045;
    const tipNotch = rng() < 0.58 ? 0.03 + rng() * 0.045 : 0.0;
    const tipPoint = tipNotch === 0 ? 0.04 + rng() * 0.045 : 0.0;

    const geo = createSilkRoadPetalGeometry(t, i, tipNotch, tipPoint, segsU, segsV);
    geometries.push(geo);

    const mesh = new THREE.Mesh(geo, mats.petalMaterial);
    mesh.name = `SilkRoadPetal_${i}`;
    mesh.rotation.y = angle;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    flowerHead.add(mesh);

    petals.push({
      mesh,
      index: i,
      t,
      angle,
      widthScale: 0.92 + rng() * 0.16,
      heightScale: 0.94 + rng() * 0.12,
      cupDepthScale: 0.9 + rng() * 0.22,
      tipNotch,
      tipPoint,
      twistOffset: (rng() - 0.5) * 0.24,
      rufflePhase: rng() * Math.PI * 2,
      ruffleFreq: 2.8 + rng() * 2.0,
      ruffleAmp: lerp(0.016, 0.032, t) * (0.8 + rng() * 0.4),
      tiltJitter: (rng() - 0.5) * 0.09,
      radialJitter: (rng() - 0.5) * 0.008,
      asymBias: (rng() - 0.5) * 0.5,
      quarterPhase: (i % 4) * 0.32 + 0.4,
      segsU,
      segsV,
    });
  }

  // Receptacle
  const receptacleProfile = getSilkRoadReceptacleProfile();
  const receptacleGeo = new THREE.LatheGeometry(receptacleProfile, lod.lowPolyStamen ? 14 : 26);
  receptacleGeo.computeVertexNormals();
  geometries.push(receptacleGeo);
  const receptacleMesh = new THREE.Mesh(receptacleGeo, mats.stemMaterial);
  receptacleMesh.name = 'Receptacle';
  receptacleMesh.castShadow = true;
  receptacleMesh.receiveShadow = true;
  flowerHead.add(receptacleMesh);

  // Subtle hidden-to-peeking warm golden stamens deep inside the dense rosette heart
  const stamenGroup = new THREE.Group();
  stamenGroup.name = 'StamenAndPistilCluster';
  flowerHead.add(stamenGroup);

  const STAMEN_COUNT = lod.stamenCount;
  const stamenSpecs: StamenSpec[] = [];
  for (let i = 0; i < STAMEN_COUNT; i++) {
    const frac = i / Math.max(1, STAMEN_COUNT - 1);
    stamenSpecs.push({
      angle: i * GOLDEN_ANGLE + (rng() - 0.5) * 0.15,
      ringFrac: frac,
      height: lerp(0.18, 0.28, frac) * (0.9 + rng() * 0.18),
      leanJitter: (rng() - 0.5) * 0.12,
      swayJitter: (rng() - 0.5) * 0.08,
      antherScale: 0.82 + rng() * 0.3,
      colorShade: rng(),
    });
  }

  const filamentGeo = new THREE.CylinderGeometry(
    0.0048,
    0.0068,
    1.0,
    lod.lowPolyStamen ? 4 : 6
  );
  filamentGeo.translate(0, 0.5, 0);
  geometries.push(filamentGeo);

  const antherGeo = lod.lowPolyStamen
    ? new THREE.IcosahedronGeometry(0.022, 0)
    : new THREE.SphereGeometry(0.02, 7, 5);
  antherGeo.scale(1.18, 0.78, 0.92);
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
      lerp(0.98, 1.0, s),
      lerp(0.72, 0.54, s),
      lerp(0.18, 0.06, s),
      THREE.SRGBColorSpace
    );
    antherInst.setColorAt(i, tmpColor);
  }
  if (antherInst.instanceColor) antherInst.instanceColor.needsUpdate = true;
  stamenGroup.add(antherInst);

  const PISTIL_COUNT = lod.pistilCount;
  const pistilSpecs: PistilSpec[] = [];
  for (let i = 0; i < PISTIL_COUNT; i++) {
    const frac = i / Math.max(1, PISTIL_COUNT);
    pistilSpecs.push({
      angle: i * GOLDEN_ANGLE,
      radius: Math.sqrt(frac) * 0.04,
      height: 0.14 + (1 - frac) * 0.04 + (rng() - 0.5) * 0.015,
      lean: frac * 0.16,
    });
  }
  const pistilGeo = new THREE.CylinderGeometry(0.007, 0.009, 1.0, 5);
  pistilGeo.translate(0, 0.5, 0);
  geometries.push(pistilGeo);
  const pistilInst = new THREE.InstancedMesh(pistilGeo, mats.pistilMat, PISTIL_COUNT);
  pistilInst.name = 'Pistils';
  stamenGroup.add(pistilInst);

  // 5 sepals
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
      widthScale: 0.94 + rng() * 0.14,
      curlJitter: (rng() - 0.5) * 0.14,
      segsU: sepalSegsU,
      segsV: sepalSegsV,
    });
  }

  const shellBuffer = new SphericalShellBuffer(-0.16, lod.shellCols, lod.shellRows, -0.48, 1.35);
  const flowerCollisionMeshes: THREE.Mesh[] = [
    receptacleMesh,
    ...petals.slice(Math.floor(petals.length * 0.55)).map((p) => p.mesh),
    ...sepals.map((s) => s.mesh),
  ];

  const dummyPos = new THREE.Vector3();
  const dummyTip = new THREE.Vector3();
  const dummyQuat = new THREE.Quaternion();
  const dummyScale = new THREE.Vector3();
  const dummyMat = new THREE.Matrix4();
  const yUp = new THREE.Vector3(0, 1, 0);
  const dirVec = new THREE.Vector3();

  function updateStamensAndPistils(bloom: number): number {
    // Silk Road stays a dense rosette even at full bloom; stamens only peek softly at bloom > 0.86
    const reveal = smoothstep(0.84, 1.0, bloom);
    stamenGroup.visible = bloom > 0.84;
    if (!stamenGroup.visible) return 0;

    for (let i = 0; i < PISTIL_COUNT; i++) {
      const pi = pistilSpecs[i];
      const bx = Math.sin(pi.angle) * pi.radius;
      const bz = Math.cos(pi.angle) * pi.radius;
      dirVec.set(Math.sin(pi.angle) * Math.sin(pi.lean), Math.cos(pi.lean), Math.cos(pi.angle) * Math.sin(pi.lean)).normalize();
      dummyQuat.setFromUnitVectors(yUp, dirVec);
      dummyPos.set(bx, 0.03, bz);
      dummyScale.set(1, pi.height * lerp(0.7, 1.0, reveal), 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      pistilInst.setMatrixAt(i, dummyMat);
    }
    pistilInst.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < STAMEN_COUNT; i++) {
      const sp = stamenSpecs[i];
      const r = lerp(0.038, 0.082, sp.ringFrac);
      const bx = Math.sin(sp.angle) * r;
      const bz = Math.cos(sp.angle) * r;
      const lean = lerp(0.14, 0.42, sp.ringFrac) * reveal + sp.leanJitter;
      const dirAng = sp.angle + sp.swayJitter;
      dirVec.set(Math.sin(dirAng) * Math.sin(lean), Math.cos(lean), Math.cos(dirAng) * Math.sin(lean)).normalize();
      dummyQuat.setFromUnitVectors(yUp, dirVec);
      const len = sp.height * lerp(0.65, 1.0, reveal);
      dummyPos.set(bx, 0.035, bz);
      dummyScale.set(1, len, 1);
      dummyMat.compose(dummyPos, dummyQuat, dummyScale);
      filamentInst.setMatrixAt(i, dummyMat);

      dummyTip.copy(dummyPos).addScaledVector(dirVec, len);
      dummyScale.setScalar(sp.antherScale * lerp(0.6, 1.0, reveal));
      dummyMat.compose(dummyTip, dummyQuat, dummyScale);
      antherInst.setMatrixAt(i, dummyMat);
    }
    filamentInst.instanceMatrix.needsUpdate = true;
    antherInst.instanceMatrix.needsUpdate = true;
    return 0;
  }

  function updateHead(bloom: number) {
    const b = clamp01(bloom);
    shellBuffer.setMode(b < 0.4 ? 'cylindrical' : 'spherical');
    shellBuffer.clear();
    shellBuffer.addLatheReceptacle(receptacleProfile, 0.008);

    let petalAdjustments = 0;
    let petalMaxPush = 0;

    for (let i = 0; i < petals.length; i++) {
      const p = petals[i];
      updateSilkRoadPetalGeometry(p, b);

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
          b < 0.45 ? 0.005 : 0.004,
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

    const stamenClamped = updateStamensAndPistils(b);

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
        0.44,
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

/** Creates the shared potted-mode flower-head kit for Rosa Orientis Progressio 'Silk Road'. */
export function createSilkRoadPottedKit(maxAnisotropy = 8): CultivarPottedKit {
  const mats = createSilkRoadMaterials(maxAnisotropy);
  return {
    leafMaterial: mats.leafMaterial,
    stemMaterial: mats.stemMaterial,
    thornMaterial: mats.thornMaterial,
    createStage: (initialBloom: number): FlowerHeadStage => {
      const built = buildSilkRoadFlowerHead(mats, {
        petalCount: 46,
        segsU: 9,
        segsV: 6,
        sepalSegsU: 4,
        sepalSegsV: 6,
        stamenCount: 14,
        pistilCount: 6,
        shellCols: 64,
        shellRows: 48,
        lowPolyStamen: true,
      });
      built.updateHead(initialBloom);
      return compileFlowerHeadStage(
        built.flowerHead,
        (b) => {
          built.updateHead(b);
        },
        built.dispose,
        -0.66
      );
    },
    dispose: mats.dispose,
  };
}

interface CutSprayBloom {
  head: ReturnType<typeof buildSilkRoadFlowerHead>;
  stageMode: 'hero' | 'cup' | 'bud';
}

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
 * Generates the complete procedural Rosa Orientis Progressio 'Silk Road' (シルクロード)
 * cut-spray assembly:
 * - Authentic small-to-medium cluster spray (3-bloom corymb):
 *   * 1 high-detail 80-petal intricate rosette hero bloom at (0, 0.56, 0.06) displaying the
 *     glowing tangerine-orange quartered heart melting into calm coral-pink outer petals.
 *   * 2 companion blooms (one vibrant orange opening cup + one plump coral-orange bud) on
 *     short, upright firm pedicels.
 * - Slender graceful cane clothed in Silk Road's signature charmingly ROUNDED glossy
 *   3- and 5-leaflet compound leaves (丸っこい照り葉!).
 */
export function buildSilkRoadRose(
  maxAnisotropy = 8,
  initialBloom = 0.72
): RoseAssembly {
  const group = new THREE.Group();
  group.name = 'SilkRoadRoseRoot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const mats = createSilkRoadMaterials(maxAnisotropy);
  const { leafMaterial, stemMaterial, thornMaterial } = mats;

  const sprayBlooms: CutSprayBloom[] = [];
  const flowerCollisionMeshes: THREE.Mesh[] = [];
  const sprayGroup = new THREE.Group();
  sprayGroup.name = 'SilkRoadSprayGroup';
  group.add(sprayGroup);

  // === Hero Intricate 80-Petal Rosette Blossom ===
  const heroHead = buildSilkRoadFlowerHead(mats, {
    petalCount: PETAL_COUNT,
    segsU: 22,
    segsV: 14,
    sepalSegsU: 6,
    sepalSegsV: 12,
    stamenCount: 28,
    pistilCount: 10,
    shellCols: 128,
    shellRows: 96,
    lowPolyStamen: false,
    seedOffset: 0,
  });
  // Calibrated to 6.0 cm small-to-medium (小中輪) rosette (~1.74 u at 1 cm = 0.29 u!)
  // while keeping Silk Road's charmingly rounded glossy foliage clearly visible!
  heroHead.flowerHead.scale.setScalar(0.58);
  heroHead.flowerHead.position.set(0.0, 0.56, 0.05);
  heroHead.flowerHead.rotation.set(0.28, 0.22, -0.04);
  heroHead.flowerHead.updateMatrix();
  sprayGroup.add(heroHead.flowerHead);
  sprayBlooms.push({ head: heroHead, stageMode: 'hero' });
  flowerCollisionMeshes.push(...heroHead.flowerCollisionMeshes);

  const heroJoin = new THREE.Vector3(0, -0.65, 0).applyMatrix4(heroHead.flowerHead.matrix);

  // === Slender, Supple Shrub Cane ===
  const stemCurve = new THREE.CatmullRomCurve3([
    heroJoin,
    new THREE.Vector3(0.0, -0.1, 0.01),
    new THREE.Vector3(-0.02, -0.78, -0.01),
    new THREE.Vector3(-0.07, -1.84, 0.03),
    new THREE.Vector3(-0.14, -2.98, 0.07),
    new THREE.Vector3(-0.18, -4.15, 0.11),
  ]);
  const stemRadius = 0.058;
  const stemGeo = createTaperedStemGeometry(stemCurve, 0.04, stemRadius, 56, 14);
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
  const capMat = new THREE.MeshStandardMaterial({ color: '#a8b88a', roughness: 0.86 });
  materials.push(capMat);
  const capMesh = new THREE.Mesh(capGeo, capMat);
  capMesh.position.copy(bottomPt);
  capMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), bottomTan);
  group.add(capMesh);

  // === 2 Companion Blooms showcasing the Orange -> Coral-Pink Progression! ===
  const companionSpecs: {
    attachT: number;
    pos: THREE.Vector3;
    dir: THREE.Vector3;
    scale: number;
    stageMode: 'cup' | 'bud';
    seedOffset: number;
  }[] = [
    // Vibrant tangerine-orange opening rosette cup behind-left
    {
      attachT: 0.13,
      pos: new THREE.Vector3(-0.76, 0.34, -0.38),
      dir: new THREE.Vector3(-0.46, 0.85, -0.24).normalize(),
      scale: 0.48,
      stageMode: 'cup',
      seedOffset: 17,
    },
    // Plump rounded apricot-orange bud poised upright to the right-front
    {
      attachT: 0.18,
      pos: new THREE.Vector3(0.74, 0.06, 0.3),
      dir: new THREE.Vector3(0.5, 0.82, 0.26).normalize(),
      scale: 0.42,
      stageMode: 'bud',
      seedOffset: 34,
    },
  ];

  const yUp = new THREE.Vector3(0, 1, 0);
  const qAlign = new THREE.Quaternion();
  const qSpin = new THREE.Quaternion();

  companionSpecs.forEach((cs, idx) => {
    const compHead = buildSilkRoadFlowerHead(mats, {
      petalCount: 48,
      segsU: 10,
      segsV: 8,
      sepalSegsU: 5,
      sepalSegsV: 10,
      stamenCount: 16,
      pistilCount: 6,
      shellCols: 80,
      shellRows: 64,
      lowPolyStamen: true,
      seedOffset: cs.seedOffset,
    });

    qAlign.setFromUnitVectors(yUp, cs.dir);
    qSpin.setFromAxisAngle(yUp, idx * 1.7 + 0.5);
    qAlign.multiply(qSpin);

    compHead.flowerHead.scale.setScalar(cs.scale);
    compHead.flowerHead.position.copy(cs.pos);
    compHead.flowerHead.quaternion.copy(qAlign);
    compHead.flowerHead.updateMatrix();
    sprayGroup.add(compHead.flowerHead);

    sprayBlooms.push({ head: compHead, stageMode: cs.stageMode });
    flowerCollisionMeshes.push(...compHead.flowerCollisionMeshes);

    const startPt = stemCurve.getPoint(cs.attachT);
    const joinPt = new THREE.Vector3(0, -0.64, 0).applyMatrix4(compHead.flowerHead.matrix);
    const midPt = startPt
      .clone()
      .lerp(joinPt, 0.48)
      .add(new THREE.Vector3((joinPt.x - startPt.x) * 0.1, 0.1, (joinPt.z - startPt.z) * 0.1));
    const pedCurve = new THREE.CatmullRomCurve3([startPt, midPt, joinPt]);
    const pedGeo = new THREE.TubeGeometry(pedCurve, 12, 0.032, 9, false);
    geometries.push(pedGeo);
    const pedMesh = new THREE.Mesh(pedGeo, stemMaterial);
    pedMesh.name = `CompanionPedicel_${idx}`;
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;
    group.add(pedMesh);
  });

  // === Refined Small Shrub Thorns ===
  const thornGeo = createSlenderThornGeometry();
  geometries.push(thornGeo);
  const thornPlacements = [
    { t: 0.3, angle: 0.65, scale: 0.72 },
    { t: 0.44, angle: -1.4, scale: 0.78 },
    { t: 0.58, angle: 2.35, scale: 0.82 },
    { t: 0.72, angle: -0.45, scale: 0.84 },
    { t: 0.86, angle: 1.75, scale: 0.8 },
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

  // === Signature Charming ROUNDED Glossy Compound Leaves (丸っこい葉っぱ!) ===
  const leafNodeSpecs: {
    t: number;
    azimuth: number;
    pitch: number;
    scale: number;
    leaflets: 3 | 5;
    seed: number;
  }[] = [
    { t: 0.27, azimuth: 1.02, pitch: -0.22, scale: 0.94, leaflets: 3, seed: 7201 },
    { t: 0.48, azimuth: 3.02, pitch: -0.19, scale: 1.06, leaflets: 5, seed: 7202 },
    { t: 0.72, azimuth: -1.14, pitch: -0.18, scale: 1.02, leaflets: 5, seed: 7203 },
  ];

  const leafCollisionNodes: LeafCollisionNode[] = [];
  leafNodeSpecs.forEach((node, idx) => {
    const pt = stemCurve.getPoint(node.t);
    const built = createSilkRoadCompoundLeaf(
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

  function evalCompanionBloom(globalBloom: number, mode: CutSprayBloom['stageMode']): number {
    const b = clamp01(globalBloom);
    if (b <= 1e-4) return 0;
    switch (mode) {
      case 'hero':
        return b;
      case 'cup':
        return clamp01(b * 0.48);
      case 'bud':
        return clamp01(b * 0.14);
    }
  }

  function setBloom(bloom: number): void {
    currentBloom = clamp01(bloom);

    let petalAdjustments = 0;
    let petalMaxPush = 0;
    let sepalAdjustments = 0;
    let sepalMaxPush = 0;
    let stamenClamped = 0;

    for (const sb of sprayBlooms) {
      const localBloom = evalCompanionBloom(currentBloom, sb.stageMode);
      const stats = sb.head.updateHead(localBloom);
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
      sprayBlooms.forEach((sb) => sb.head.dispose());
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      mats.dispose();
    },
  };
}
