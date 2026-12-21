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
 * Generates pure snow-white wild-rose petal textures for Rosa multiflora (ノイバラ):
 * - Delicate papery-silk pure white with a gentle warm lemon-ivory / pale celadon glow
 *   right at the narrow basal claw where the 5 petals meet the golden stamen crown.
 * - Fine, airy translucent radiating veins and subtle natural crepe/silk tissue grain.
 * - Albedo balanced at 228..248 so directional lighting sculpts the heart-notched saucer
 *   without blowing out into flat pure white.
 */
export function createNoibaraPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 51011);
  const noiseMid = createValueNoise(48, 51012);
  const noiseHi = createValueNoise(144, 51013);
  const rng = mulberry32(51014);

  const veinCount = 38;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.48 + (rng() - 0.5) * 0.025,
      width: 0.006 + rng() * 0.008,
      strength: 0.25 + (1 - Math.abs(frac) * 1.1) * 0.52 + rng() * 0.16,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.14;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 72, v * 72);
      const fineGrain = (rng() - 0.5) * 0.042;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.024 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 13 + vein.wavePhase) * 0.0035;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.65));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 140 + nMid * 2.4) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 280 + nHi * 2.8) * 0.5 + 0.5;

      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.45 * Math.pow(clamp01((v - 0.76) / 0.24), 1.4));
      const combinedVein = clamp01((veinSignal * 0.36 + striae * 0.11 + fineStriae * 0.05) * veinMask);

      // Luminous wild-rose pure white (slightly warm ivory-cream at base -> crisp snow white blade)
      const clawYellow = Math.exp(-Math.pow(v / 0.22, 1.65));
      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.65)), 2.4);

      let r = lerp(234, 246, clamp01(v * 1.25));
      let g = lerp(233, 245, clamp01(v * 1.25));
      let b = lerp(226, 242, clamp01(v * 1.25));

      // Subtle warm creamy-lemon claw where the petal meets the golden-green floral disc
      r = lerp(r, 238, clawYellow * 0.52);
      g = lerp(g, 230, clawYellow * 0.52);
      b = lerp(b, 186, clawYellow * 0.58);

      // Crisp thin translucent lip highlight along the notched upper rim
      r = lerp(r, 251, rimBright * 0.36);
      g = lerp(g, 250, rimBright * 0.36);
      b = lerp(b, 248, rimBright * 0.34);

      // Delicate fanning translucent veins
      r -= combinedVein * 6.5;
      g -= combinedVein * 7.2;
      b -= combinedVein * 5.8;

      const mottle = (nLo - 0.5) * 4.5 + (nMid - 0.5) * 3.2 + (nHi - 0.5) * 2.0;
      r = Math.max(214, Math.min(253, r + mottle));
      g = Math.max(212, Math.min(252, g + mottle * 0.98));
      b = Math.max(198, Math.min(250, b + mottle * 0.96));

      // Delicate thin papery-silk bump with radiating veins
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.05;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.26 +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.15 +
          fineGrain
      );

      // Soft airy matte-satin petal roughness (0.60..0.78)
      const rough = clamp01(
        0.66 +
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
 * Generates authentic wild-rose matte foliage textures for Rosa multiflora (ノイバラ):
 * - Unlike thick glossy modern HT/CL rose leaves, Rosa multiflora has thin, soft,
 *   completely non-glossy (つやのない) fresh meadow-green / warm yellow-green leaflets
 *   with crisp fine pinnate venation and subtle soft epidermal texture.
 */
export function createNoibaraLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 51021);
  const noiseMid = createValueNoise(40, 51022);
  const noiseHi = createValueNoise(108, 51023);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 48, v * 48);

      const midribWidth = lerp(0.02, 0.005, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Finer, slightly denser pinnate veins characteristic of slender wild-rose leaflets
      const veinFreq = 13.6;
      const curveOffset = Math.pow(absDu * 2.0, 1.35) * 0.25;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 28 + v * 20 + nMid * 1.4) * Math.PI)), 10) * 0.14 +
        Math.pow(Math.abs(Math.sin((u * 24 - v * 30 + nMid * 1.2) * Math.PI)), 10) * 0.12;

      const totalVein = clamp01(midrib * 0.96 + lateralVein * 0.74);

      // Fresh sunlit spring meadow-green (lighter & warmer than dark glossy modern roses,
      // letting the tiny snowy-white blossoms sparkle against a natural wild-foliage backdrop!)
      const baseGrad = lerp(0.86, 1.08, clamp01(v * 0.78 + 0.16));
      const sunMottle = clamp01(nLo * 0.66 + v * 0.34 - 0.14);
      let r = (54 + nLo * 15 + nMid * 7 + sunMottle * 10) * baseGrad;
      let g = (84 + nLo * 20 + nMid * 9 + sunMottle * 10) * baseGrad;
      let b = (22 + nLo * 6 + nMid * 3) * baseGrad;

      // Crisp pale yellow-green midrib & lateral veins
      r = lerp(r, 126, totalVein * 0.56);
      g = lerp(g, 148, totalVein * 0.54);
      b = lerp(b, 54, totalVein * 0.42);

      // Delicate fine-serration edge brightening (zero heavy red-bronze modern tint)
      const marginProximity = clamp01((absDu - 0.36) / 0.14);
      const marginKiss = Math.pow(marginProximity, 2.2) * (0.4 + 0.6 * nMid);
      r = lerp(r, 98, marginKiss * 0.18);
      g = lerp(g, 118, marginKiss * 0.16);
      b = lerp(b, 44, marginKiss * 0.14);

      r = Math.max(18, Math.min(198, r - net * 6));
      g = Math.max(36, Math.min(218, g - net * 8));
      b = Math.max(12, Math.min(148, b - net * 4));

      // Crisp fine sunken pinnate veins & soft matte leaf lamina
      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.14;
      const bump = clamp01(
        0.56 +
          cushion -
          lateralVein * 0.38 -
          midrib * 0.42 -
          net * 0.22 +
          (nHi - 0.5) * 0.1
      );

      // Truly non-glossy matte wild-rose leaf cuticle (0.70..0.90)
      const rough = clamp01(
        0.74 +
          totalVein * 0.12 +
          net * 0.06 +
          (nMid - 0.5) * 0.06 +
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
