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
 * Generates luminous, nearly-neutral silk-velvet petal carrier textures for
 * Rosa Orientis Progressio 'Chaleur' (シャルール):
 * - Because Chaleur dramatically transforms in hue from fiery crimson-red buds ->
 *   glowing golden-yellow & tangerine-orange cups -> salmon-coral mid blooms ->
 *   saturated deep magenta-rose pompons -> powdery pastel lilac-pink late pompons,
 *   the albedo map stays bright & hue-neutral (242..254) so dynamic per-vertex colors
 *   retain both warm golden-orange brilliance AND cool magenta-pink purity without muddiness!
 * - Rich fanning botanical venation & fine tissue striae give sculptural definition
 *   both on smooth early pointed cups and on densely ruffled mature pompons.
 */
export function createChaleurPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 84011);
  const noiseMid = createValueNoise(48, 84012);
  const noiseHi = createValueNoise(144, 84013);
  const rng = mulberry32(84014);

  const veinCount = 36;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.26 + (rng() - 0.5) * 0.022,
      width: 0.0058 + rng() * 0.0078,
      strength: 0.26 + (1 - Math.abs(frac) * 1.12) * 0.56 + rng() * 0.14,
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
      const fineGrain = (rng() - 0.5) * 0.045;

      const warp = (nMid - 0.5) * 0.025 * clamp01(v * 1.35);
      const aWarped = angle + warp;

      let veinSignal = 0;
      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0035;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.65));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 155 + nMid * 2.6) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 310 + nHi * 3.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) *
        (1 - 0.38 * Math.pow(clamp01((v - 0.78) / 0.22), 1.4));
      const combinedVein = clamp01(
        (veinSignal * 0.36 + striae * 0.13 + fineStriae * 0.05) * veinMask
      );

      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.65)), 2.5);

      // Neutral high-value silk carrier (multiplies cleanly with orange, coral, magenta & pale pink!)
      let r = lerp(244, 253, clamp01(v * 1.1));
      let g = lerp(240, 251, clamp01(v * 1.1));
      let b = lerp(240, 252, clamp01(v * 1.1));

      // Delicate luminous edge translucency
      r = lerp(r, 255, rimBright * 0.24);
      g = lerp(g, 253, rimBright * 0.24);
      b = lerp(b, 254, rimBright * 0.24);

      // Subtle botanical tonal venation (crisp on both orange cups & ruffled pink pompons)
      r -= combinedVein * 9.5;
      g -= combinedVein * 11.5;
      b -= combinedVein * 10.5;

      const mottle = (nLo - 0.5) * 4.8 + (nMid - 0.5) * 3.6 + (nHi - 0.5) * 2.2;
      r = Math.max(214, Math.min(255, r + mottle));
      g = Math.max(208, Math.min(255, g + mottle * 0.94));
      b = Math.max(208, Math.min(255, b + mottle * 0.94));

      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.06;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.28 +
          (nMid - 0.5) * 0.11 +
          (nHi - 0.5) * 0.16 +
          fineGrain
      );

      // Soft satin-velvet petal roughness (0.58..0.76) — rich velvety glow on magenta & orange
      const rough = clamp01(
        0.64 +
          (1 - rimBright) * 0.05 +
          combinedVein * 0.06 +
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
 * Generates healthy Type-0 Rosa Orientis Progressio 'Chaleur' foliage textures:
 * - Rich, deep forest-sage green semi-glossy leaves (半照り葉) providing an ideal dark-emerald
 *   canvas that makes Chaleur's fiery orange, magenta, and blush-pink blooms pop vibrantly!
 * - Subtle warm burgundy-bronze rim blush echoing Chaleur's reddish young shoots seen in nature.
 */
export function createChaleurLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 84021);
  const noiseMid = createValueNoise(40, 84022);
  const noiseHi = createValueNoise(104, 84023);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 44, v * 44);

      const midribWidth = lerp(0.022, 0.0055, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      const veinFreq = 9.4;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.31;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.014) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 22 + v * 16 + nMid * 1.2) * Math.PI)), 10) * 0.13 +
        Math.pow(Math.abs(Math.sin((u * 20 - v * 24 + nMid * 1.1) * Math.PI)), 10) * 0.11;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.68);

      // Rich deep healthy forest-green Type-0 foliage (just slightly cooler/deeper than Silk Road)
      const baseGrad = lerp(0.84, 1.06, clamp01(v * 0.78 + 0.16));
      const sunMottle = clamp01(nLo * 0.64 + v * 0.3 - 0.16);

      let r = (25 + nLo * 9 + nMid * 5 + sunMottle * 6) * baseGrad;
      let g = (58 + nLo * 14 + nMid * 7 + sunMottle * 8) * baseGrad;
      let b = (27 + nLo * 7 + nMid * 3 + sunMottle * 3) * baseGrad;

      // Crisp pale green-sage veins
      r = lerp(r, 76, totalVein * 0.48);
      g = lerp(g, 108, totalVein * 0.46);
      b = lerp(b, 50, totalVein * 0.36);

      // Subtle warm crimson-bronze leaf edge kiss characteristic of Chaleur's red-anthocyanin genetics
      const marginProx = clamp01((absDu - 0.36) / 0.14);
      const edgeKiss = Math.pow(marginProx, 2.0) * (0.45 + 0.55 * nMid);
      r = lerp(r, 118, edgeKiss * 0.34);
      g = lerp(g, 52, edgeKiss * 0.24);
      b = lerp(b, 48, edgeKiss * 0.22);

      r = Math.max(10, Math.min(168, r - net * 5));
      g = Math.max(20, Math.min(188, g - net * 6));
      b = Math.max(12, Math.min(136, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.12;
      const bump = clamp01(
        0.55 +
          cushion -
          lateralVein * 0.28 -
          midrib * 0.34 -
          net * 0.16 +
          (nHi - 0.5) * 0.06
      );

      // Healthy semi-glossy (半照り葉) cuticle: 0.42..0.54 on lamina, 0.72..0.80 on veins
      const rough = clamp01(
        0.44 +
          totalVein * 0.3 +
          net * 0.08 +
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
