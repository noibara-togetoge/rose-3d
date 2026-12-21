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
 * Generates creamy antique-silk petal textures for Meilland 'Pierre de Ronsard'
 * (メイアン「ピエール ドゥ ロンサール」 / Eden Rose 85):
 * - Warm creamy milk-ivory neutral base so per-petal vertex colors sweep naturally
 *   from warm ivory outer guard shells into a rich antique carmine-rose heart.
 * - Delicate fanning translucent veins & plush antique-silk epidermal grain.
 */
export function createPierreDeRonsardPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 19851);
  const noiseMid = createValueNoise(48, 19852);
  const noiseHi = createValueNoise(144, 19853);
  const rng = mulberry32(19854);

  const veinCount = 46;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.42 + (rng() - 0.5) * 0.022,
      width: 0.0065 + rng() * 0.0085,
      strength: 0.28 + (1 - Math.abs(frac) * 1.12) * 0.5 + rng() * 0.16,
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
      const fineGrain = (rng() - 0.5) * 0.048;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.024 * clamp01(v * 1.35);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0035;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.3) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.68));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 158 + nMid * 2.5) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 316 + nHi * 3.0) * 0.5 + 0.5;

      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.5 * Math.pow(clamp01((v - 0.78) / 0.22), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + striae * 0.1 + fineStriae * 0.05) * veinMask);

      // Warm antique-cream albedo kept around 216..240 so directional lighting & petal
      // overlaps carve rich sculptural folds even when viewed from a distance.
      const clawWarm = Math.exp(-Math.pow(v / 0.26, 1.7));
      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.75)), 2.6);

      let r = lerp(224, 238, clamp01(v * 1.15));
      let g = lerp(206, 228, clamp01(v * 1.12));
      let b = lerp(198, 218, clamp01(v * 1.12));

      // Subtle warm antique-blush undertone near claw
      r = lerp(r, 232, clawWarm * 0.55);
      g = lerp(g, 194, clawWarm * 0.52);
      b = lerp(b, 184, clawWarm * 0.54);

      // Delicate luminous petal-lip catchlight along thin upper rim
      r = lerp(r, 246, rimBright * 0.45);
      g = lerp(g, 240, rimBright * 0.42);
      b = lerp(b, 234, rimBright * 0.38);

      // Subtle translucent radial veins
      r -= combinedVein * 6.0;
      g -= combinedVein * 11.5;
      b -= combinedVein * 9.5;

      // Subtle organic mottling
      const mottle = (nLo - 0.5) * 6 + (nMid - 0.5) * 4 + (nHi - 0.5) * 2.5;
      r = Math.max(198, Math.min(252, r + mottle));
      g = Math.max(182, Math.min(249, g + mottle * 0.94));
      b = Math.max(176, Math.min(246, b + mottle * 0.92));

      // Plush antique-silk bump: fine fanning veins & delicate tissue undulation
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.065;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.26) * 0.24 +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.16 +
          fineGrain
      );

      // Soft silky-satin petal roughness (0.58..0.76)
      const rough = clamp01(
        0.65 +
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
 * Generates healthy Meilland climbing-rose foliage textures for 'Pierre de Ronsard':
 * - Balanced sunlit garden green with gentle yellow-green luminosity that harmonizes with
 *   creamy-ivory outer petals and rich rose-pink centers without overpowering them.
 * - Natural satin-matte botanical cuticle (0.54..0.82) that stays organic under strong rim light.
 */
export function createPierreDeRonsardLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 19855);
  const noiseMid = createValueNoise(40, 19856);
  const noiseHi = createValueNoise(100, 19857);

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
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.4) * Math.PI)), 10) * 0.14 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 28 + nMid * 1.2) * Math.PI)), 10) * 0.12;

      const totalVein = clamp01(midrib * 0.95 + lateralVein * 0.72);

      // Calm warm yellow-olive Meilland climber green (shifted from blue toward warm yellow)
      const baseGrad = lerp(0.85, 1.09, clamp01(v * 0.78 + 0.16));
      const sunMottle = clamp01(nLo * 0.68 + v * 0.32 - 0.16);
      let r = (43 + nLo * 13 + nMid * 6 + sunMottle * 8) * baseGrad;
      let g = (66 + nLo * 18 + nMid * 8 + sunMottle * 8) * baseGrad;
      let b = (15 + nLo * 4 + nMid * 2) * baseGrad;

      // Clean warm yellow-green veins
      r = lerp(r, 100, totalVein * 0.52);
      g = lerp(g, 122, totalVein * 0.5);
      b = lerp(b, 36, totalVein * 0.4);

      // Subtle warm copper-rose kiss along serrated margins of healthy climber foliage
      const marginProximity = clamp01((absDu - 0.34) / 0.16);
      const marginBlush = Math.pow(marginProximity, 2.0) * (0.45 + 0.55 * nMid);
      r = lerp(r, 110, marginBlush * 0.22);
      g = lerp(g, 70, marginBlush * 0.18);
      b = lerp(b, 50, marginBlush * 0.16);

      r = Math.max(12, Math.min(188, r - net * 5));
      g = Math.max(24, Math.min(208, g - net * 7));
      b = Math.max(10, Math.min(140, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.24 +
          (nHi - 0.5) * 0.08
      );

      // Natural satin-matte cuticle (0.54..0.82), soft under strong rim light
      const rough = clamp01(
        0.58 +
          totalVein * 0.17 +
          net * 0.08 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.06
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
