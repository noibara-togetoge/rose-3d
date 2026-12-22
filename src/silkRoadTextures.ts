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
 * Generates luminous silky petal textures for Rosa Orientis Progressio 'Silk Road' (シルクロード):
 * - Neutral-warm translucent silk base calibrated to multiply cleanly with per-petal vertex
 *   colors (radiant tangerine-orange heart transitioning into calm exotic coral-pink outer tiers).
 * - Fine fanning botanical veins & delicate silk tissue grain so each of the ~80 slender
 *   rosette petals catches soft sculptural light without clipping.
 */
export function createSilkRoadPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 72011);
  const noiseMid = createValueNoise(48, 72012);
  const noiseHi = createValueNoise(144, 72013);
  const rng = mulberry32(72014);

  const veinCount = 34;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.22 + (rng() - 0.5) * 0.022,
      width: 0.006 + rng() * 0.008,
      strength: 0.24 + (1 - Math.abs(frac) * 1.15) * 0.54 + rng() * 0.16,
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
      const nMid = noiseMid(u * 20, v * 20);
      const nHi = noiseHi(u * 76, v * 76);
      const fineGrain = (rng() - 0.5) * 0.045;

      const warp = (nMid - 0.5) * 0.024 * clamp01(v * 1.35);
      const aWarped = angle + warp;

      let veinSignal = 0;
      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0036;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.65));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 150 + nMid * 2.6) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 300 + nHi * 3.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) *
        (1 - 0.42 * Math.pow(clamp01((v - 0.76) / 0.24), 1.4));
      const combinedVein = clamp01(
        (veinSignal * 0.34 + striae * 0.12 + fineStriae * 0.05) * veinMask
      );

      // Luminous warm peach-silk carrier texture (multiplied by rich orange -> coral-pink vertex colors!)
      const clawWarm = Math.exp(-Math.pow(v / 0.22, 1.7));
      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.7)), 2.6);

      let r = lerp(244, 250, clamp01(v * 1.15));
      let g = lerp(230, 240, clamp01(v * 1.15));
      let b = lerp(218, 236, clamp01(v * 1.2));

      // Subtle warm golden-apricot glow right at the basal claw
      r = lerp(r, 252, clawWarm * 0.42);
      g = lerp(g, 224, clawWarm * 0.48);
      b = lerp(b, 178, clawWarm * 0.56);

      // Soft airy silk translucency along thin margins
      r = lerp(r, 253, rimBright * 0.28);
      g = lerp(g, 248, rimBright * 0.28);
      b = lerp(b, 246, rimBright * 0.28);

      // Delicate radiating tonal veins
      r -= combinedVein * 8.0;
      g -= combinedVein * 12.5;
      b -= combinedVein * 10.0;

      const mottle = (nLo - 0.5) * 5.0 + (nMid - 0.5) * 3.6 + (nHi - 0.5) * 2.4;
      r = Math.max(210, Math.min(254, r + mottle));
      g = Math.max(196, Math.min(252, g + mottle * 0.9));
      b = Math.max(170, Math.min(250, b + mottle * 0.85));

      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.06;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.26 +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.16 +
          fineGrain
      );

      // Fine luminous silk-satin roughness (0.56..0.74)
      const rough = clamp01(
        0.62 +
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
 * Generates healthy, glossy, rounded exotic foliage textures for 'Silk Road' (シルクロード):
 * - Spotless Type-S/Type-0 resilient rich deep emerald-olive green with a clean glossy
 *   waxy sheen (照り葉) and refined rounded-elliptic pinnate venation.
 * - Subtle warm terracotta-bronze kiss along the fine rounded margin echoing Silk Road's
 *   warm orange-coral blooms!
 */
export function createSilkRoadLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 72021);
  const noiseMid = createValueNoise(40, 72022);
  const noiseHi = createValueNoise(104, 72023);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 44, v * 44);

      const midribWidth = lerp(0.022, 0.006, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Gently arching pinnate veins suited to Silk Road's broad, rounded leaflets!
      const veinFreq = 8.4;
      const curveOffset = Math.pow(absDu * 2.0, 1.38) * 0.28;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.014) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 22 + v * 16 + nMid * 1.2) * Math.PI)), 10) * 0.12 +
        Math.pow(Math.abs(Math.sin((u * 20 - v * 24 + nMid * 1.1) * Math.PI)), 10) * 0.1;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.68);

      // Clean, rich, slightly cool-emerald deep green Type-0 glossy foliage
      const baseGrad = lerp(0.84, 1.06, clamp01(v * 0.78 + 0.16));
      const sunMottle = clamp01(nLo * 0.64 + v * 0.32 - 0.15);

      let r = (28 + nLo * 10 + nMid * 5 + sunMottle * 7) * baseGrad;
      let g = (66 + nLo * 16 + nMid * 7 + sunMottle * 9) * baseGrad;
      let b = (28 + nLo * 7 + nMid * 3 + sunMottle * 2) * baseGrad;

      // Clean pale sage-green midrib & fine veins
      r = lerp(r, 82, totalVein * 0.5);
      g = lerp(g, 114, totalVein * 0.48);
      b = lerp(b, 50, totalVein * 0.38);

      // Subtle warm copper-rose edge rim characteristic of vigorous warm-orange modern shrubs
      const marginProx = clamp01((absDu - 0.37) / 0.13);
      const edgeKiss = Math.pow(marginProx, 2.1) * (0.45 + 0.55 * nMid);
      r = lerp(r, 108, edgeKiss * 0.32);
      g = lerp(g, 62, edgeKiss * 0.24);
      b = lerp(b, 42, edgeKiss * 0.22);

      r = Math.max(10, Math.min(170, r - net * 5));
      g = Math.max(22, Math.min(192, g - net * 6));
      b = Math.max(12, Math.min(138, b - net * 4));

      // Smooth waxy lamina with subtle inter-vein cushion (NOT heavily wrinkled like rugosa!)
      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.11;
      const bump = clamp01(
        0.56 +
          cushion -
          lateralVein * 0.28 -
          midrib * 0.34 -
          net * 0.16 +
          (nHi - 0.5) * 0.06
      );

      // Glossy healthy Type-0照り葉 (smooth waxy cuticle 0.34..0.48, matte veins 0.68..0.78)
      const rough = clamp01(
        0.38 +
          totalVein * 0.32 +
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
