import * as THREE from 'three';
import type { ProceduralTextureSet } from './textures';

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

/**
 * Generates Meilland 'Christian Dior' (クリスチャン・ディオール / MEIlie, 1958) petal textures:
 * - Radiant, luminous bright crimson to rich scarlet-velvet (classic haute-couture red,
 *   dramatically brighter and purer than blackened-crimson Krabat or smoky-edged Barbara!)
 * - Subtle warm amber-gold whisper deep at the hidden claw base
 * - Silky velvet-satin epidermis with crisp fine radiating veins for sculptural 剣弁高芯 folds
 */
export function createChristianDiorPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 195801);
  const noiseMid = createValueNoise(48, 195802);
  const noiseHi = createValueNoise(144, 195803);
  const rng = mulberry32(195804);

  const veinCount = 44;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.28 + (rng() - 0.5) * 0.02,
      width: 0.0062 + rng() * 0.0085,
      strength: 0.28 + (1 - Math.abs(frac) * 1.15) * 0.45 + rng() * 0.16,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.16;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 22, v * 22);
      const nHi = noiseHi(u * 80, v * 80);
      const finePile = (rng() - 0.5) * 0.1;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.022 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0034;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.62));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 168 + nMid * 2.6) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 320 + nHi * 3.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.4 * Math.pow(clamp01((v - 0.78) / 0.22), 1.35));
      const combinedVein = clamp01((veinSignal * 0.3 + striae * 0.11 + fineStriae * 0.06) * veinMask);

      // Deep Haute-Couture Royal Crimson Velvet (deep rich crimson, never washed bright scarlet):
      // Deep wine-crimson throat -> rich saturated velvet crimson blade -> refined ruby-crimson margin
      const tLowToMid = smoothstep(0.05, 0.46, v);
      const tMidToTip = smoothstep(0.42, 0.94, v);

      let r = lerp(80, 150, tLowToMid);
      let g = lerp(4.0, 8.2, tLowToMid);
      let b = lerp(10.5, 16.5, tLowToMid);

      // Rich deep velvety crimson upper blade & curled exhibition lip
      r = lerp(r, 174, tMidToTip * 0.68);
      g = lerp(g, 11.0, tMidToTip * 0.58);
      b = lerp(b, 22.0, tMidToTip * 0.62);

      // Subtle ruby-velvet sheen along the outermost exhibition rim
      const rimEdge = clamp01(Math.max(smoothstep(0.82, 1.0, v), smoothstep(0.36, 0.5, absDu) * v));
      r = lerp(r, 186, rimEdge * 0.22);
      g = lerp(g, 15.5, rimEdge * 0.2);
      b = lerp(b, 27.5, rimEdge * 0.22);

      // Subtle warm amber-gold whisper buried at the extreme basal claw (Peace lineage hint)
      const clawMask = Math.exp(-(du * du) / 0.018 - (v * v) / 0.0065);
      r = lerp(r, 214, clawMask * 0.36);
      g = lerp(g, 164, clawMask * 0.34);
      b = lerp(b, 78, clawMask * 0.28);

      // Delicate crimson vein nuance
      const veinShade = combinedVein * 0.15;
      r *= 1 - veinShade * 0.88;
      g *= 1 - veinShade * 1.15;
      b *= 1 - veinShade * 0.92;

      // Refined velvet micro-mottling
      const mottle = (nLo - 0.5) * 14 + (nMid - 0.5) * 8 + (nHi - 0.5) * 6;
      r = Math.max(32, Math.min(220, r + mottle));
      g = Math.max(2, Math.min(180, g + mottle * 0.08));
      b = Math.max(5, Math.min(120, b + mottle * 0.12));

      // Bump: refined silky-velvet epidermis with delicate radiating veins
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.085;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.28) * 0.28 +
          (nMid - 0.5) * 0.12 +
          (nHi - 0.5) * 0.28 +
          finePile
      );

      // Roughness: lush rich velvet pile (0.85..0.95) for deep saturated crimson without glare washout
      const velvetZone = Math.sin(clamp01(v * 0.92) * Math.PI);
      const rough = clamp01(
        0.85 +
          velvetZone * 0.08 +
          combinedVein * 0.025 -
          rimEdge * 0.03 +
          (nHi - 0.5) * 0.04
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
 * Generates thick, leathery, glossy dark-green Meilland HT foliage textures for 'Christian Dior',
 * with optional coppery-reddish-purple new-growth flush (characteristic of Christian Dior young leaves!).
 */
export function createChristianDiorLeafTextures(
  anisotropy = 8,
  youngRedFlush = 0.0
): ProceduralTextureSet {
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

  const seedOff = youngRedFlush > 0.1 ? 77 : 0;
  const noiseLo = createValueNoise(14, 195811 + seedOff);
  const noiseMid = createValueNoise(40, 195812 + seedOff);
  const noiseHi = createValueNoise(100, 195813 + seedOff);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 42, v * 42);

      const midribWidth = lerp(0.022, 0.005, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      const veinFreq = 11.5;
      const curveOffset = Math.pow(absDu * 2.0, 1.3) * 0.23;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.014) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 16);
      const latFade = clamp01(absDu * 9.5) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.3) * Math.PI)), 10) * 0.15 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 26 + nMid * 1.2) * Math.PI)), 10) * 0.13;

      const totalVein = clamp01(midrib * 0.95 + lateralVein * 0.72);

      // Rich glossy Meilland dark-emerald green
      const marginProximity = clamp01((absDu - 0.32) / 0.18);
      const baseGrad = lerp(0.84, 1.06, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.6 + v * 0.3 - 0.15);

      let r = (24 + nLo * 9 + nMid * 4.5 + sunMottle * 5) * baseGrad;
      let g = (58 + nLo * 16 + nMid * 7 + sunMottle * 6) * baseGrad;
      let b = (25 + nLo * 6 + nMid * 3 + sunMottle * 2) * baseGrad;

      // Crisp emerald-olive veins
      r = lerp(r, 66, totalVein * 0.5);
      g = lerp(g, 104, totalVein * 0.48);
      b = lerp(b, 44, totalVein * 0.38);

      // Coppery-burgundy anthocyanin margin (stronger on young Christian Dior new-growth foliage!)
      const edgeTint = Math.pow(marginProximity, 1.75) * (0.58 + 0.42 * nMid);
      const redFlushAmount = clamp01(edgeTint * 0.48 + youngRedFlush * (0.34 + 0.46 * edgeTint + 0.2 * v));
      r = lerp(r, 114, redFlushAmount * 0.72);
      g = lerp(g, 38, redFlushAmount * 0.56);
      b = lerp(b, 42, redFlushAmount * 0.44);

      r = Math.max(8, Math.min(172, r - net * 5));
      g = Math.max(14, Math.min(186, g - net * 7));
      b = Math.max(8, Math.min(138, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.34 -
          midrib * 0.38 -
          net * 0.24 +
          (nHi - 0.5) * 0.07
      );

      // Glossy leathery Meilland HT foliage (smooth glossy blade 0.34..0.58, slightly rougher in veins)
      const rough = clamp01(
        0.36 +
          totalVein * 0.18 +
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
