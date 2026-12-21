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

export interface SakuyaPetalOptions {
  /** 0 = inner sakura-rose high center, 1 = outer airy translucent sakura-pink pointed petal */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates luminous translucent sakura-pink textures for Rosa Orientis Mini
 * 'Konohanahime Sakuya' (ロサオリエンティス ミニ「木花姫 さくや」):
 * - Delicate spring cherry-blossom pink with a whisper of cool luminous blue-pink clarity
 * - Deeper, softly glowing sakura-rose heart on inner spiral petals (`whorlFactor -> 0`)
 * - Airy, ethereal pale sakura-blush body fading gently toward porcelain-sakura edges,
 *   kissed with a faint cool cherry-blossom tint near the pointed 剣弁 tip (`whorlFactor -> 1`)
 * - Ultra-fine silky radial veins & smooth pearlescent sakura satin micro-texture
 */
export function createSakuyaPetalTextures(
  anisotropy = 8,
  opts: SakuyaPetalOptions = { whorlFactor: 0.5 }
): ProceduralTextureSet {
  const size = 512;
  const wf = clamp01(opts.whorlFactor);
  const seedOff = opts.seedOffset ?? 0;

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

  const noiseLo = createValueNoise(14, 7101 + seedOff);
  const noiseMid = createValueNoise(42, 7202 + seedOff);
  const noiseHi = createValueNoise(132, 7303 + seedOff);
  const rng = mulberry32(7404 + seedOff);

  // Delicate fanning vascular veins radiating from the petal claw
  const veinCount = 46;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.36 + (rng() - 0.5) * 0.02,
      width: 0.005 + rng() * 0.006,
      strength: 0.25 + (1 - Math.abs(frac) * 1.15) * 0.45 + rng() * 0.14,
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

      const nLo = noiseLo(u * 5.2, v * 5.2);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 70, v * 70);
      const fineGrain = (rng() - 0.5) * 0.04;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.02 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 15 + vein.wavePhase) * 0.003;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.7));
          veinSignal += g * vein.strength;
        }
      }

      const microStriae = Math.sin(aWarped * 185 + nMid * 2.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.48), 0.72) * (1 - 0.46 * Math.pow(clamp01((v - 0.8) / 0.2), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + microStriae * 0.08) * veinMask);

      // === Konohanahime Sakuya (木花姫 さくや) Sakura-Pink Color Choreography ===
      // Inner whorl (wf = 0): richer luminous cherry-blossom rose pink (#f090b2 -> #f7bcd2)
      // Mid whorl   (wf = 0.5): pure spring sakura pink (#f6adc6 -> #fbd8e6)
      // Outer whorl (wf = 1): airy translucent cool-tinged sakura blush (#f9c3d5 -> #fceaf1)
      const innerBodyR = lerp(240, 249, wf);
      const innerBodyG = lerp(142, 196, wf);
      const innerBodyB = lerp(176, 216, wf);

      const outerEdgeR = lerp(248, 252, wf);
      const outerEdgeG = lerp(186, 226, wf);
      const outerEdgeB = lerp(210, 238, wf);

      // Smooth upward bloom from richer lower heart -> airy translucent upper blade
      const bodyBlend = smoothstep(0.16, 0.86, v);
      let r = lerp(innerBodyR, outerEdgeR, bodyBlend);
      let g = lerp(innerBodyG, outerEdgeG, bodyBlend);
      let b = lerp(innerBodyB, outerEdgeB, bodyBlend);

      // Subtle warm creamy-ivory glow right at the tiny claw base (classic sakura heart luminescence)
      const clawLight = Math.exp(-Math.pow(v / 0.16, 1.85)) * Math.exp(-(du * du) / 0.16);
      r = lerp(r, 251, clawLight * 0.55);
      g = lerp(g, 236, clawLight * 0.62);
      b = lerp(b, 224, clawLight * 0.45);

      // Delicate cool-sakura rose blush kissing the pointed 剣弁 apex & rolled upper shoulders
      // (gives crisp cherry-blossom elegance against both light and dark studios!)
      const tipBlush =
        smoothstep(0.68, 0.99, v) * Math.exp(-(du * du) / 0.22) * lerp(0.32, 0.46, wf);
      const upperSideKiss =
        smoothstep(0.45, 0.94, v) * smoothstep(0.28, 0.5, absDu) * lerp(0.18, 0.3, wf);
      const sakurabeni = clamp01(tipBlush + upperSideKiss);
      r = lerp(r, 240, sakurabeni * 0.72);
      g = lerp(g, 152, sakurabeni * 0.78);
      b = lerp(b, 188, sakurabeni * 0.7);

      // Translucent radial veining (slightly cooler rose-tinted lines like real sakura petals)
      r -= combinedVein * 3.5;
      g -= combinedVein * 10.5;
      b -= combinedVein * 6.0;

      // Subtle airy watercolor mottling
      const mottle = (nLo - 0.5) * 5.0 + (nMid - 0.5) * 3.2 + (nHi - 0.5) * 2.2;
      r = Math.max(198, Math.min(252, r + mottle));
      g = Math.max(120, Math.min(244, g + mottle * 0.88));
      b = Math.max(152, Math.min(248, b + mottle * 0.92));

      // Silky-smooth sakura petal bump with delicate radiating venation
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.06;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.25) * 0.22 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.12 +
          fineGrain
      );

      // Luminous pearlescent sakura satin roughness (0.50..0.66)
      const rimSilky = Math.pow(clamp01(Math.max(v, absDu * 1.7)), 2.5);
      const rough = clamp01(
        0.58 -
          rimSilky * 0.05 +
          combinedVein * 0.04 +
          (nMid - 0.5) * 0.04 +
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
 * Generates Rosa Orientis Type-0 healthy glossy miniature-rose foliage textures:
 * - Clean vibrant medium-deep emerald green (spotless, vigorous Type-0 health)
 * - Fine crisp miniature-rose venation and polished cuticle sheen
 * - Whisper of fresh reddish-plum tint along the fine serrated margin
 */
export function createSakuyaLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 7505);
  const noiseMid = createValueNoise(40, 7606);
  const noiseHi = createValueNoise(100, 7707);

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

      const veinFreq = 12.5;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.014) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 28 + v * 20 + nMid * 1.4) * Math.PI)), 10) * 0.12 +
        Math.pow(Math.abs(Math.sin((u * 24 - v * 30 + nMid * 1.2) * Math.PI)), 10) * 0.1;

      const totalVein = clamp01(midrib * 0.92 + lateralVein * 0.68);

      // Calm fresh yellow-green miniature-rose foliage (pairs gracefully with pale sakura pink)
      const baseGrad = lerp(0.86, 1.09, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.68 + v * 0.32 - 0.16);
      let r = (40 + nLo * 13 + nMid * 6 + sunMottle * 8) * baseGrad;
      let g = (72 + nLo * 19 + nMid * 8 + sunMottle * 9) * baseGrad;
      let b = (24 + nLo * 6 + nMid * 3 + sunMottle * 2) * baseGrad;

      r = lerp(r, 96, totalVein * 0.5);
      g = lerp(g, 132, totalVein * 0.48);
      b = lerp(b, 50, totalVein * 0.38);

      // Very delicate soft rose-tinted rim on young serrated edge
      const marginProximity = clamp01((absDu - 0.36) / 0.14);
      const softRim = Math.pow(marginProximity, 2.0) * (0.45 + 0.55 * nMid);
      r = lerp(r, 106, softRim * 0.16);
      g = lerp(g, 74, softRim * 0.14);
      b = lerp(b, 58, softRim * 0.12);

      r = Math.max(14, Math.min(194, r - net * 4));
      g = Math.max(26, Math.min(214, g - net * 5));
      b = Math.max(10, Math.min(144, b - net * 3));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.14;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.32 -
          midrib * 0.36 -
          net * 0.2 +
          (nHi - 0.5) * 0.07
      );

      // Natural soft-satin miniature leaf cuticle (0.52..0.78)
      const rough = clamp01(
        0.56 +
          totalVein * 0.17 +
          net * 0.07 +
          (nMid - 0.5) * 0.07 +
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
