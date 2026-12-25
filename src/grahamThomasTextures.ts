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
 * Generates luminous, silky-satin buttercup petal textures for David Austin 'Graham Thomas' (AUSmas, 1983):
 * - Warm sunlit ivory-gold neutral base (226..248) so dynamic vertex colors render Graham Thomas's
 *   iconic pure deep rich yellow (山吹色) glowing from its deep golden heart to creamy outer lips.
 * - Soft fanning translucent veins & delicate velvety-silk sheen characteristic of English Roses.
 */
export function createGrahamThomasPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 19831);
  const noiseMid = createValueNoise(48, 19832);
  const noiseHi = createValueNoise(144, 19833);
  const rng = mulberry32(19834);

  const veinCount = 44;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.4 + (rng() - 0.5) * 0.02,
      width: 0.006 + rng() * 0.0078,
      strength: 0.25 + (1 - Math.abs(frac) * 1.12) * 0.45 + rng() * 0.15,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.18;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 72, v * 72);
      const fineGrain = (rng() - 0.5) * 0.045;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.022 * clamp01(v * 1.35);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0032;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.25) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.66));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 160 + nMid * 2.4) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 315 + nHi * 2.9) * 0.5 + 0.5;

      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.52 * Math.pow(clamp01((v - 0.78) / 0.22), 1.4));
      const combinedVein = clamp01(
        (veinSignal * 0.32 + striae * 0.095 + fineStriae * 0.045) * veinMask
      );

      // Rich golden-warm base (restrained luminance so ACES Filmic keeps deep yamabuki yellow saturated!)
      const clawWarm = Math.exp(-Math.pow(v / 0.28, 1.65));
      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.72)), 2.6);

      let r = lerp(224, 238, clamp01(v * 1.15));
      let g = lerp(206, 224, clamp01(v * 1.15));
      let b = lerp(146, 178, clamp01(v * 1.15));

      // Deep honey-amber richness near the claw
      r = lerp(r, 234, clawWarm * 0.55);
      g = lerp(g, 194, clawWarm * 0.55);
      b = lerp(b, 108, clawWarm * 0.58);

      // Soft warm golden translucency at the thin outer margin (no washed-out white!)
      r = lerp(r, 246, rimBright * 0.34);
      g = lerp(g, 234, rimBright * 0.32);
      b = lerp(b, 198, rimBright * 0.28);

      // Subtle translucent vein lines
      r -= combinedVein * 4.5;
      g -= combinedVein * 9.0;
      b -= combinedVein * 14.0;

      const mottle = (nLo - 0.5) * 5.2 + (nMid - 0.5) * 3.5 + (nHi - 0.5) * 2.2;
      r = Math.max(198, Math.min(250, r + mottle));
      g = Math.max(172, Math.min(244, g + mottle * 0.94));
      b = Math.max(96, Math.min(220, b + mottle * 0.86));

      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.06;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.25) * 0.23 +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.14 +
          fineGrain
      );

      // Soft satin-velvet roughness (0.54..0.72) giving rich buttercup warmth
      const rough = clamp01(
        0.6 +
          (1 - rimBright) * 0.06 +
          combinedVein * 0.05 +
          (nMid - 0.5) * 0.05 +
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
 * Generates David Austin 'Graham Thomas' signature fresh bright mid-green smooth foliage textures
 * (明るい浅緑・ライムグリーンの滑らかな葉 — contrasting cleanly with Queen of Sweden's matte blue-green!).
 */
export function createGrahamThomasLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 19835);
  const noiseMid = createValueNoise(40, 19836);
  const noiseHi = createValueNoise(100, 19837);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 40, v * 40);

      const midribWidth = lerp(0.022, 0.005, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      const veinFreq = 11.8;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 9.8) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 25 + v * 18 + nMid * 1.3) * Math.PI)), 10) * 0.12 +
        Math.pow(Math.abs(Math.sin((u * 21 - v * 27 + nMid * 1.1) * Math.PI)), 10) * 0.1;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.7);

      // Fresh, luminous bright spring-green / shallow green foliage (グラハム・トーマス特有の明るい浅緑!)
      const baseGrad = lerp(0.86, 1.1, clamp01(v * 0.78 + 0.16));
      const sunGlow = clamp01(nLo * 0.65 + v * 0.35 - 0.14);
      let r = (66 + nLo * 16 + nMid * 7 + sunGlow * 12) * baseGrad;
      let g = (104 + nLo * 20 + nMid * 8 + sunGlow * 14) * baseGrad;
      let b = (26 + nLo * 6 + nMid * 3) * baseGrad;

      // Crisp pale yellow-green veins
      r = lerp(r, 134, totalVein * 0.52);
      g = lerp(g, 162, totalVein * 0.5);
      b = lerp(b, 56, totalVein * 0.42);

      r = Math.max(24, Math.min(212, r - net * 4.5));
      g = Math.max(42, Math.min(230, g - net * 6.5));
      b = Math.max(14, Math.min(148, b - net * 3.5));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.13;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.34 -
          midrib * 0.38 -
          net * 0.22 +
          (nHi - 0.5) * 0.07
      );

      // Clean, smooth, semi-glossy English Rose foliage (0.48..0.72)
      const rough = clamp01(
        0.52 +
          totalVein * 0.14 +
          net * 0.06 +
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
