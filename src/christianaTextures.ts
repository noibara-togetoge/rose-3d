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
 * Generates silky porcelain-white & shell-blush textures for Kordes 'Herzogin Christiana'
 * (コルデス「クリスティアーナ」) petals:
 * - Subtle neutral-ivory to soft-blush base texture so per-petal vertex colors can sweep
 *   cleanly from creamy-white outer guard petals into luminous pastel-rose inner petals.
 * - Delicate fanning translucent veins & silky-satin epidermal micro-grain (much smoother
 *   and more luminous than Krabat's matte black velvet).
 */
export function createChristianaPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 3101);
  const noiseMid = createValueNoise(48, 3202);
  const noiseHi = createValueNoise(144, 3303);
  const rng = mulberry32(3404);

  // Fine radial fanning veins from the petal claw
  const veinCount = 42;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.38 + (rng() - 0.5) * 0.022,
      width: 0.0065 + rng() * 0.0085,
      strength: 0.28 + (1 - Math.abs(frac) * 1.15) * 0.48 + rng() * 0.16,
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
      const fineGrain = (rng() - 0.5) * 0.05;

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

      const striae = Math.sin(aWarped * 155 + nMid * 2.6) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 310 + nHi * 3.0) * 0.5 + 0.5;

      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.52 * Math.pow(clamp01((v - 0.78) / 0.22), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + striae * 0.1 + fineStriae * 0.05) * veinMask);

      // Base porcelain-ivory albedo kept cleanly below 246 so bright studio key lights
      // preserve delicate form shading and never clip to flat white.
      // Very subtle warm cream-apricot glow near the claw (v < 0.25) -> pure silk ivory mid -> airy white margin
      const clawWarm = Math.exp(-Math.pow(v / 0.22, 1.8));
      const rimBright = Math.pow(clamp01(Math.max(v, absDu * 1.75)), 2.8);

      let r = lerp(236, 244, clamp01(v * 1.2));
      let g = lerp(222, 238, clamp01(v * 1.15));
      let b = lerp(224, 240, clamp01(v * 1.15));

      // Subtle warm creamy-blush tint at the claw
      r = lerp(r, 238, clawWarm * 0.55);
      g = lerp(g, 214, clawWarm * 0.5);
      b = lerp(b, 206, clawWarm * 0.52);

      // Faint porcelain translucency brightening along thin rounded petal margin
      r = lerp(r, 250, rimBright * 0.45);
      g = lerp(g, 247, rimBright * 0.42);
      b = lerp(b, 248, rimBright * 0.44);

      // Subtle translucent vein lines (slightly pinker/cooler delicate striation)
      r -= combinedVein * 4.5;
      g -= combinedVein * 8.5;
      b -= combinedVein * 6.5;

      // Gentle organic mottling
      const mottle = (nLo - 0.5) * 6 + (nMid - 0.5) * 4 + (nHi - 0.5) * 2.5;
      r = Math.max(200, Math.min(252, r + mottle));
      g = Math.max(185, Math.min(250, g + mottle * 0.95));
      b = Math.max(188, Math.min(251, b + mottle * 0.95));

      // Delicate silky bump: fine radial veins + ultra-soft tissue ripples
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.06;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.26) * 0.24 +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.16 +
          fineGrain
      );

      // Silky-satin roughness (0.56..0.74): soft pearlescent sheen on curved cups,
      // slightly silkier near the translucent margins
      const rough = clamp01(
        0.64 +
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
 * Generates Kordes ADR-grade glossy deep forest-green serrated leaflet textures
 * matching the lush dark healthy foliage visible in the Christiana reference photos.
 */
export function createChristianaLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 3505);
  const noiseMid = createValueNoise(40, 3606);
  const noiseHi = createValueNoise(100, 3707);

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

      const veinFreq = 12.0;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.4) * Math.PI)), 10) * 0.14 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 28 + nMid * 1.2) * Math.PI)), 10) * 0.12;

      const totalVein = clamp01(midrib * 0.95 + lateralVein * 0.72);

      // Rich deep Kordes forest-emerald green (healthier, slightly deeper & less bronzed than Krabat)
      const baseGrad = lerp(0.84, 1.08, clamp01(v * 0.75 + 0.18));
      let r = (24 + nLo * 10 + nMid * 5) * baseGrad;
      let g = (56 + nLo * 18 + nMid * 8) * baseGrad;
      let b = (22 + nLo * 7 + nMid * 4) * baseGrad;

      // Clean lighter green veins
      r = lerp(r, 64, totalVein * 0.56);
      g = lerp(g, 98, totalVein * 0.54);
      b = lerp(b, 38, totalVein * 0.42);

      r = Math.max(6, Math.min(160, r - net * 5));
      g = Math.max(14, Math.min(180, g - net * 7));
      b = Math.max(6, Math.min(120, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.25 +
          (nHi - 0.5) * 0.07
      );

      // Semi-glossy Kordes foliage (0.36..0.58)
      const rough = clamp01(
        0.40 +
          totalVein * 0.18 +
          net * 0.08 +
          (nMid - 0.5) * 0.06 +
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
