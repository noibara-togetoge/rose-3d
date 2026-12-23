import * as THREE from 'three';
import { ProceduralTextureSet } from './textures';

/** Deterministic PRNG (Mulberry32) so textures look consistent every load. */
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

/** Simple 2D smooth value noise for organic micro-variation. */
function createValueNoise(gridSize: number, seed: number) {
  const rng = mulberry32(seed);
  const grid = new Float32Array(gridSize * gridSize);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = rng();
  }
  const sampleGrid = (gx: number, gy: number) => {
    const x = ((gx % gridSize) + gridSize) % gridSize;
    const y = ((gy % gridSize) + gridSize) % gridSize;
    return grid[y * gridSize + x];
  };
  return (x: number, y: number) => {
    const fx = Math.floor(x);
    const fy = Math.floor(y);
    const tx = x - fx;
    const ty = y - fy;
    const sx = tx * tx * (3 - 2 * tx);
    const sy = ty * ty * (3 - 2 * ty);
    const n00 = sampleGrid(fx, fy);
    const n10 = sampleGrid(fx + 1, fy);
    const n01 = sampleGrid(fx, fy + 1);
    const n11 = sampleGrid(fx + 1, fy + 1);
    const nx0 = n00 + (n10 - n00) * sx;
    const nx1 = n01 + (n11 - n01) * sx;
    return nx0 + (nx1 - nx0) * sy;
  };
}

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

function configureTexture(
  canvas: HTMLCanvasElement,
  isSRGB: boolean,
  anisotropy: number,
  wrapS: THREE.Wrapping = THREE.ClampToEdgeWrapping,
  wrapT: THREE.Wrapping = THREE.ClampToEdgeWrapping
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = wrapS;
  tex.wrapT = wrapT;
  tex.anisotropy = anisotropy;
  tex.needsUpdate = true;
  return tex;
}

export interface SimsalabimPetalOptions {
  /**
   * 4 distinct natural chimerical stripe variants (every petal on Simsalabim! is unique!):
   * - 0: Bold half-crimson block + crisp white/pink brushstrokes & crimson splashes
   * - 1: Crisp white-blush ground streaked with fine radiating crimson ribbons & rosy stipple
   * - 2: Deep velvety crimson-dominant petal split by sharp white lightning rays
   * - 3: Airy rosy-pink sprinkled/mist petal accented with vivid crimson corner streaks
   */
  variant: 0 | 1 | 2 | 3;
  seedOffset?: number;
}

interface StripeSector {
  center: number; // angle in radians (-0.85..0.85)
  halfWidth: number;
  strength: number; // 0..1 solid crimson intensity
  startV: number; // how close to the white eye the stripe starts
  edgeSharp: number;
}

/**
 * Generates Kordes 'Simsalabim!' (シムサラビン！) signature irregular red-and-white striped
 * & splashed petal textures:
 * - Pure snowy-white basal eye (v < 0.24..0.32) contrasting dramatically against golden stamens
 * - Organic radial crimson-red streaks, bold solid red sectors, and delicate pink-crimson
 *   speckled mist (刷毛目絞り＋飛沫模様) faithfully matching Kordes reference photos!
 */
export function createSimsalabimPetalTextures(
  anisotropy = 8,
  opts: SimsalabimPetalOptions = { variant: 0 }
): ProceduralTextureSet {
  const size = 512;
  const variant = opts.variant;
  const seedOff = (opts.seedOffset ?? 0) + variant * 197;

  const colorCanvas = document.createElement('canvas');
  const bumpCanvas = document.createElement('canvas');
  const roughCanvas = document.createElement('canvas');
  colorCanvas.width = bumpCanvas.width = roughCanvas.width = size;
  colorCanvas.height = bumpCanvas.height = roughCanvas.height = size;

  const cCtx = colorCanvas.getContext('2d')!;
  const bCtx = bumpCanvas.getContext('2d')!;
  const rCtx = roughCanvas.getContext('2d')!;

  const cImg = cCtx.createImageData(size, size);
  const bImg = bCtx.createImageData(size, size);
  const rImg = rCtx.createImageData(size, size);

  const noiseLo = createValueNoise(12, 13101 + seedOff);
  const noiseMid = createValueNoise(36, 13202 + seedOff);
  const noiseHi = createValueNoise(112, 13303 + seedOff);
  const noiseSpeckle = createValueNoise(180, 13404 + seedOff);
  const noiseFine = createValueNoise(240, 13505 + seedOff);
  const rng = mulberry32(13606 + seedOff);

  // Build radial crimson stripe & block sectors tailored to each chimera variant
  const sectors: StripeSector[] = [];
  if (variant === 0) {
    // Bold solid crimson sector on one side + scattered sharp crimson streaks across the rest
    const sideSign = rng() < 0.5 ? -1 : 1;
    sectors.push({
      center: sideSign * (0.42 + rng() * 0.16),
      halfWidth: 0.28 + rng() * 0.1,
      strength: 1.0,
      startV: 0.2,
      edgeSharp: 0.032,
    });
    for (let k = 0; k < 14; k++) {
      sectors.push({
        center: (rng() - 0.5) * 1.48,
        halfWidth: 0.012 + rng() * 0.048,
        strength: 0.72 + rng() * 0.28,
        startV: 0.18 + rng() * 0.22,
        edgeSharp: 0.012 + rng() * 0.018,
      });
    }
  } else if (variant === 1) {
    // Classic white-and-crimson brushwork: many crisp radiating crimson ribbons of varied widths
    for (let k = 0; k < 20; k++) {
      const frac = k / 19 - 0.5;
      sectors.push({
        center: frac * 1.45 + (rng() - 0.5) * 0.09,
        halfWidth: 0.008 + Math.pow(rng(), 1.8) * 0.068,
        strength: 0.65 + rng() * 0.35,
        startV: 0.17 + rng() * 0.26,
        edgeSharp: 0.01 + rng() * 0.016,
      });
    }
  } else if (variant === 2) {
    // Deep crimson-dominant petal with a few crisp white lightning gaps
    sectors.push({
      center: -0.44,
      halfWidth: 0.38,
      strength: 1.0,
      startV: 0.19,
      edgeSharp: 0.025,
    });
    sectors.push({
      center: 0.42,
      halfWidth: 0.36,
      strength: 1.0,
      startV: 0.21,
      edgeSharp: 0.025,
    });
    for (let k = 0; k < 10; k++) {
      sectors.push({
        center: (rng() - 0.5) * 1.2,
        halfWidth: 0.018 + rng() * 0.055,
        strength: 0.85 + rng() * 0.15,
        startV: 0.22 + rng() * 0.16,
        edgeSharp: 0.014,
      });
    }
  } else {
    // Variant 3: Soft rosy-pink sprinkled mist + 1 bold red accent wedge + crisp fine red flares
    const accentSide = rng() < 0.5 ? -1 : 1;
    sectors.push({
      center: accentSide * (0.34 + rng() * 0.24),
      halfWidth: 0.12 + rng() * 0.09,
      strength: 0.98,
      startV: 0.22,
      edgeSharp: 0.022,
    });
    for (let k = 0; k < 11; k++) {
      sectors.push({
        center: (rng() - 0.5) * 1.45,
        halfWidth: 0.007 + Math.pow(rng(), 2.0) * 0.036,
        strength: 0.6 + rng() * 0.4,
        startV: 0.24 + rng() * 0.28,
        edgeSharp: 0.012,
      });
    }
  }

  // Fine organic petal veins
  const veinCount = 44;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.44 + (rng() - 0.5) * 0.022,
      width: 0.005 + rng() * 0.0055,
      strength: 0.24 + (1 - Math.abs(frac) * 1.1) * 0.44 + rng() * 0.14,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.15;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 4.5, v * 4.5);
      const nMid = noiseMid(u * 14, v * 14);
      const nHi = noiseHi(u * 56, v * 56);

      // Anisotropic radial streak noise (elongated along petal rays like natural anthocyanin variegation!)
      const radialCoordU = (angle + 1.0) * 18.0;
      const radialCoordV = dist * 4.2;
      const streakNoise1 = noiseMid(radialCoordU * 0.9, radialCoordV * 0.8);
      const streakNoise2 = noiseHi(radialCoordU * 2.6, radialCoordV * 1.9);
      const fineSpeck = noiseSpeckle((angle + 1.0) * 68.0, dist * 34.0);
      const microDot = noiseFine(u * 135.0, v * 135.0);

      // Gentle warp so stripes curve organically along natural petal venation
      const warp = (nLo - 0.5) * 0.055 + (nMid - 0.5) * 0.022;
      const aWarped = angle + warp * smoothstep(0.08, 0.9, v);

      // Evaluate veins for bump & subtle translucency
      let veinSignal = 0;
      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 13 + vein.wavePhase) * 0.003;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.7));
          veinSignal += g * vein.strength;
        }
      }
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.35 * Math.pow(clamp01((v - 0.85) / 0.15), 1.4));
      const combinedVein = clamp01(veinSignal * 0.36 * veinMask);

      // === Evaluate Solid Crimson Streaks & Blocks ===
      let crimsonCover = 0;
      for (let k = 0; k < sectors.length; k++) {
        const sec = sectors[k];
        // Slight feathered radial jitter on stripe edges
        const edgeJitter = (streakNoise2 - 0.5) * 0.024 + (fineSpeck - 0.5) * 0.012;
        const d = Math.abs(aWarped - sec.center);
        const inside = 1 - smoothstep(sec.halfWidth - sec.edgeSharp, sec.halfWidth + sec.edgeSharp, d + edgeJitter);
        if (inside > 0.001) {
          // Stripes taper smoothly down into the pure white basal eye!
          const vMask = smoothstep(sec.startV - 0.07, sec.startV + 0.14, v + (streakNoise1 - 0.5) * 0.1);
          const cov = inside * vMask * sec.strength;
          if (cov > crimsonCover) crimsonCover = cov;
        }
      }

      // Fine radiating splinter threads (delicate red brush hairs)
      const fineThread =
        smoothstep(0.66, 0.84, streakNoise2 * 0.65 + streakNoise1 * 0.35) *
        smoothstep(0.24, 0.48, v) *
        (variant === 3 ? 0.55 : 0.78);
      crimsonCover = clamp01(Math.max(crimsonCover, fineThread * 0.85));

      // === Evaluate Sprinkled Pink-Red Mist / Stipple (写真1・3の細かな点描スプラッシュ!) ===
      const eyeClearance = smoothstep(0.2, 0.42, v + (nLo - 0.5) * 0.08);
      const rawSpeckle = fineSpeck * 0.58 + microDot * 0.42;
      const speckThreshold = variant === 3 ? 0.38 : variant === 1 ? 0.44 : 0.48;
      const stippleMask =
        smoothstep(speckThreshold, speckThreshold + 0.24, rawSpeckle) *
        eyeClearance *
        (variant === 3 ? 0.82 : variant === 1 ? 0.72 : 0.58);

      // Soft pink blush wash on the non-red zones (stronger on variant 3 & outer upper edges)
      const blushWash =
        smoothstep(0.32, 0.94, v) *
        (variant === 3 ? 0.58 : variant === 1 ? 0.26 : 0.18) *
        (0.65 + 0.35 * nLo);

      // Pure white basal eye mask (unmistakable crisp snow-white heart around golden stamens!)
      const whiteEyeRadius = lerp(0.24, 0.3, nLo);
      const whiteEyeMask = 1 - smoothstep(whiteEyeRadius - 0.07, whiteEyeRadius + 0.09, dist - 0.14);
      const finalCrimson = clamp01(crimsonCover * (1 - whiteEyeMask * 0.92));
      const finalStipple = clamp01(stippleMask * (1 - whiteEyeMask * 0.96) * (1 - finalCrimson));

      // === Color Synthesis ===
      // 1. Crisp snowy-ivory ground (calibrated below 246 so studio lighting doesn't blow out detail)
      let r = 240;
      let g = 236;
      let b = 235;

      // 2. Soft candy-blush pink tint across speckled upper zones (photos 1 & 3)
      r = lerp(r, 240, blushWash);
      g = lerp(g, 186, blushWash);
      b = lerp(b, 200, blushWash);

      // 3. Rosy-crimson fine splash dots / mist
      const dotDeep = 0.55 + 0.45 * streakNoise2;
      r = lerp(r, lerp(206, 168, dotDeep), finalStipple * 0.86);
      g = lerp(g, lerp(44, 14, dotDeep), finalStipple * 0.9);
      b = lerp(b, lerp(78, 38, dotDeep), finalStipple * 0.86);

      // 4. Deep velvety Kordes ruby-crimson stripes & blocks (calibrated so studio light keeps rich true crimson!)
      const redVelvet = clamp01(0.42 + 0.36 * (1 - v) + 0.22 * (nLo - 0.5) + combinedVein * 0.28);
      const redR = lerp(186, 128, redVelvet);
      const redG = lerp(11, 2, redVelvet);
      const redB = lerp(34, 18, redVelvet);

      r = lerp(r, redR, finalCrimson);
      g = lerp(g, redG, finalCrimson);
      b = lerp(b, redB, finalCrimson);

      // 5. Delicate creamy-lemon kiss right at the innermost claw (next to golden filaments)
      const clawWarm = Math.exp(-Math.pow(v / 0.11, 2.0));
      r = lerp(r, 244, clawWarm * 0.48);
      g = lerp(g, 240, clawWarm * 0.48);
      b = lerp(b, 214, clawWarm * 0.52);

      // Subtle translucent vein relief
      r -= combinedVein * 6.5;
      g -= combinedVein * 7.5;
      b -= combinedVein * 6.0;

      const microMottle = (nMid - 0.5) * 4.5 + (nHi - 0.5) * 2.8;
      r = Math.max(10, Math.min(246, r + microMottle));
      g = Math.max(8, Math.min(244, g + microMottle * 0.85));
      b = Math.max(14, Math.min(244, b + microMottle * 0.85));

      // Silky-velvety bump (subtle radial veins + organic gentle crepe)
      const bump = clamp01(
        0.5 +
          Math.sin(clamp01(v) * Math.PI) * 0.06 +
          (combinedVein - 0.22) * 0.28 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.11
      );

      // Velvety crimson stripes are slightly more matte/plush than the silky white areas!
      const rough = clamp01(
        lerp(0.56, 0.72, finalCrimson) -
          Math.pow(clamp01(Math.max(v, absDu * 1.6)), 2.5) * 0.04 +
          combinedVein * 0.04 +
          (nMid - 0.5) * 0.04
      );

      const idx = (py * size + px) * 4;
      cImg.data[idx] = r;
      cImg.data[idx + 1] = g;
      cImg.data[idx + 2] = b;
      cImg.data[idx + 3] = 255;

      const bv = Math.round(bump * 255);
      bImg.data[idx] = bv;
      bImg.data[idx + 1] = bv;
      bImg.data[idx + 2] = bv;
      bImg.data[idx + 3] = 255;

      const rv = Math.round(rough * 255);
      rImg.data[idx] = rv;
      rImg.data[idx + 1] = rv;
      rImg.data[idx + 2] = rv;
      rImg.data[idx + 3] = 255;
    }
  }

  cCtx.putImageData(cImg, 0, 0);
  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const map = configureTexture(colorCanvas, true, anisotropy);
  const bumpMap = configureTexture(bumpCanvas, false, anisotropy);
  const roughnessMap = configureTexture(roughCanvas, false, anisotropy);

  return {
    map,
    bumpMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      bumpMap.dispose();
      roughnessMap.dispose();
    },
  };
}

/**
 * Generates Kordes ADR 'Simsalabim!' ultra-healthy deep emerald high-gloss foliage textures
 * (深緑のツヤツヤ照り葉 — matches all 3 reference photos!).
 */
export function createSimsalabimLeafTextures(anisotropy = 8): ProceduralTextureSet {
  const size = 512;
  const colorCanvas = document.createElement('canvas');
  const bumpCanvas = document.createElement('canvas');
  const roughCanvas = document.createElement('canvas');
  colorCanvas.width = bumpCanvas.width = roughCanvas.width = size;
  colorCanvas.height = bumpCanvas.height = roughCanvas.height = size;

  const cCtx = colorCanvas.getContext('2d')!;
  const bCtx = bumpCanvas.getContext('2d')!;
  const rCtx = roughCanvas.getContext('2d')!;

  const cImg = cCtx.createImageData(size, size);
  const bImg = bCtx.createImageData(size, size);
  const rImg = rCtx.createImageData(size, size);

  const noiseLo = createValueNoise(14, 13707);
  const noiseMid = createValueNoise(40, 13808);
  const noiseHi = createValueNoise(100, 13909);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 40, v * 40);

      const midribWidth = lerp(0.021, 0.005, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      const veinFreq = 11.5;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.4) * Math.PI)), 10) * 0.13 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 28 + nMid * 1.2) * Math.PI)), 10) * 0.11;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.68);

      // Rich, dark, lustrous Kordes ADR emerald-forest green (dramatic backdrop for red/white blooms!)
      const baseGrad = lerp(0.84, 1.08, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.62 + v * 0.32 - 0.18);
      let r = (22 + nLo * 9 + nMid * 4 + sunMottle * 5) * baseGrad;
      let g = (52 + nLo * 15 + nMid * 6 + sunMottle * 7) * baseGrad;
      let b = (19 + nLo * 6 + nMid * 2 + sunMottle * 2) * baseGrad;

      r = lerp(r, 64, totalVein * 0.44);
      g = lerp(g, 96, totalVein * 0.42);
      b = lerp(b, 38, totalVein * 0.36);

      // Subtle glossy dark-crimson margin hint on serrated teeth
      const marginProximity = clamp01((absDu - 0.36) / 0.14);
      const crimsonEdge = Math.pow(marginProximity, 2.0) * (0.4 + 0.6 * nMid);
      r = lerp(r, 82, crimsonEdge * 0.2);
      g = lerp(g, 42, crimsonEdge * 0.18);
      b = lerp(b, 38, crimsonEdge * 0.16);

      r = Math.max(8, Math.min(168, r - net * 4));
      g = Math.max(18, Math.min(192, g - net * 5));
      b = Math.max(10, Math.min(134, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.18;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.22 +
          (nHi - 0.5) * 0.06
      );

      // Crisp glossy照り葉 cuticle (0.24..0.52) matching photos 1, 2 & 3!
      const rough = clamp01(
        0.28 +
          totalVein * 0.2 +
          net * 0.08 +
          (nMid - 0.5) * 0.07 +
          (nHi - 0.5) * 0.05
      );

      const idx = (py * size + px) * 4;
      cImg.data[idx] = r;
      cImg.data[idx + 1] = g;
      cImg.data[idx + 2] = b;
      cImg.data[idx + 3] = 255;

      const bv = Math.round(bump * 255);
      bImg.data[idx] = bv;
      bImg.data[idx + 1] = bv;
      bImg.data[idx + 2] = bv;
      bImg.data[idx + 3] = 255;

      const rv = Math.round(rough * 255);
      rImg.data[idx] = rv;
      rImg.data[idx + 1] = rv;
      rImg.data[idx + 2] = rv;
      rImg.data[idx + 3] = 255;
    }
  }

  cCtx.putImageData(cImg, 0, 0);
  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const map = configureTexture(colorCanvas, true, anisotropy);
  const bumpMap = configureTexture(bumpCanvas, false, anisotropy);
  const roughnessMap = configureTexture(roughCanvas, false, anisotropy);

  return {
    map,
    bumpMap,
    roughnessMap,
    dispose: () => {
      map.dispose();
      bumpMap.dispose();
      roughnessMap.dispose();
    },
  };
}
