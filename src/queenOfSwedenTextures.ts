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
 * Generates luminous, porcelain-silk petal textures for David Austin 'Queen of Sweden' (AUStiger):
 * - Clean neutral-ivory / faint blush base (224..245) so dynamic vertex colors shift purely
 *   from warm glowing apricot-pink at early cup stage into clear luminous soft pink at full bloom.
 * - Ultra-fine fanning translucent veins & smooth silky epidermal sheen (formal chalice elegance).
 */
export function createQueenOfSwedenPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 20041);
  const noiseMid = createValueNoise(48, 20042);
  const noiseHi = createValueNoise(144, 20043);
  const rng = mulberry32(20044);

  // Delicate fanning veins radiating cleanly from the rounded petal claw
  const veinCount = 46;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.42 + (rng() - 0.5) * 0.018,
      width: 0.0058 + rng() * 0.0072,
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

      const oy = v + 0.18;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 72, v * 72);
      const fineGrain = (rng() - 0.5) * 0.04;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.018 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 13 + vein.wavePhase) * 0.0028;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.65));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 168 + nMid * 2.2) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 330 + nHi * 2.8) * 0.5 + 0.5;

      const veinMask =
        Math.pow(clamp01(v * 1.5), 0.7) * (1 - 0.56 * Math.pow(clamp01((v - 0.78) / 0.22), 1.4));
      const combinedVein = clamp01(
        (veinSignal * 0.3 + striae * 0.09 + fineStriae * 0.045) * veinMask
      );

      // Clean luminous pearl-porcelain base (232..250) so outer guard collar stays pure
      // luminous pearl-white while dynamic vertex colors paint the warm apricot-peach throat
      // and clear luminous rose-pink inner rosette cleanly!
      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.65)), 2.4);

      let r = lerp(232, 245, clamp01(v * 1.15));
      let g = lerp(230, 244, clamp01(v * 1.15));
      let b = lerp(232, 246, clamp01(v * 1.15));

      // Translucent silk-porcelain luminescence along thin rounded petal margin
      r = lerp(r, 252, rimBright * 0.44);
      g = lerp(g, 251, rimBright * 0.44);
      b = lerp(b, 252, rimBright * 0.44);

      // Delicate translucent fanning radial vein shading (clearly visible on outer white petals!)
      r -= combinedVein * 6.5;
      g -= combinedVein * 8.2;
      b -= combinedVein * 7.2;

      const mottle = (nLo - 0.5) * 4.2 + (nMid - 0.5) * 2.8 + (nHi - 0.5) * 1.8;
      r = Math.max(214, Math.min(254, r + mottle));
      g = Math.max(210, Math.min(253, g + mottle * 0.98));
      b = Math.max(212, Math.min(254, b + mottle * 0.98));

      // Silky fine bump: gentle pillow curve + crisp radial fanning micro-veins
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.055;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.24 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.12 +
          fineGrain
      );

      // Refined silk-satin roughness (0.56..0.72) for luminous porcelain petal sheen
      const rough = clamp01(
        0.6 +
          (1 - rimBright) * 0.058 +
          combinedVein * 0.045 +
          (nMid - 0.5) * 0.045 +
          (nHi - 0.5) * 0.032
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
 * Generates David Austin 'Queen of Sweden' signature foliage textures:
 * - Distinctly cool blue-green / glaucous sage-green medium foliage (musk-rose heritage!)
 *   that provides aristocratic contrast against the warm apricot-to-soft-pink blooms.
 * - Clean MATTE finish (high roughness 0.74..0.92, minimal gloss) with refined venation
 *   and a whisper of delicate copper-rose tint along the finely serrated leaf margin.
 */
export function createQueenOfSwedenLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 20045);
  const noiseMid = createValueNoise(40, 20046);
  const noiseHi = createValueNoise(100, 20047);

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

      const veinFreq = 11.2;
      const curveOffset = Math.pow(absDu * 2.0, 1.3) * 0.23;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 17);
      const latFade = clamp01(absDu * 9.5) * clamp01(v * 5.8) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 25 + v * 17 + nMid * 1.4) * Math.PI)), 10) * 0.13 +
        Math.pow(Math.abs(Math.sin((u * 21 - v * 26 + nMid * 1.2) * Math.PI)), 10) * 0.11;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.7);

      // Deep, rich matte dark-emerald / cool forest-green foliage (matches real photos!)
      // Provides rich velvety dark-green contrast behind the luminous pearl-white & soft-pink blooms
      const baseGrad = lerp(0.84, 1.08, clamp01(v * 0.78 + 0.14));
      const glaucousBloom = clamp01(nLo * 0.5 + (1 - absDu * 1.35) * 0.25);
      let r = (24 + nLo * 9 + nMid * 4.5 + glaucousBloom * 4) * baseGrad;
      let g = (58 + nLo * 15 + nMid * 6.5 + glaucousBloom * 6) * baseGrad;
      let b = (30 + nLo * 8 + nMid * 4.0 + glaucousBloom * 5) * baseGrad;

      // Crisp natural forest-sage veins (subtly lighter along midrib, recessed along lateral veins)
      r = lerp(r, 64, totalVein * 0.42);
      g = lerp(g, 102, totalVein * 0.44);
      b = lerp(b, 50, totalVein * 0.36);

      // Very subtle delicate serration edge highlight
      const edgeBand = Math.pow(clamp01((absDu - 0.38) / 0.12), 2.0) * Math.sin(clamp01(v) * Math.PI);
      r = lerp(r, 72, edgeBand * 0.18);
      g = lerp(g, 92, edgeBand * 0.18);
      b = lerp(b, 54, edgeBand * 0.14);

      r = Math.max(10, Math.min(152, r - net * 5.0));
      g = Math.max(22, Math.min(176, g - net * 7.2));
      b = Math.max(12, Math.min(138, b - net * 4.8));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.57 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.24 +
          (nHi - 0.5) * 0.08
      );

      // Distinctly MATTE velvety dark-green foliage (roughness 0.72..0.89 — natural, non-plastic!)
      const rough = clamp01(
        0.74 +
          totalVein * 0.1 +
          net * 0.05 +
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
