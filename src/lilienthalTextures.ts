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

export interface LilienthalPetalOptions {
  /** 0 = deep wisteria-violet heart, 1 = muted lilac-mauve outer guard petal */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates authentic Japanese wisteria-mauve (しっとり落ち着いた藤色〜くすみラベンダー)
 * petal textures for Rosa Orientis Progressio 'Lilienthal' (リリエンタール), calibrated
 * against Rose-no-Ie reference photographs so blooms keep rich cool-wisteria depth under
 * studio lighting without washing out to white:
 * - Inner whorls (whorlFactor -> 0): rich blue-leaning wisteria-purple (#8a6ca8 -> #b094c8)
 * - Mid whorls   (whorlFactor ~ 0.5): serene mauve-lavender (#9e84b8 -> #c2add4)
 * - Outer whorls (whorlFactor -> 1): soft muted lilac-wisteria (#ab96be -> #ccbadd)
 *   with delicate translucent veins and firm velvety-satin petal substance (花持ちの良いしっかりした弁質).
 */
export function createLilienthalPetalTextures(
  anisotropy = 8,
  opts: LilienthalPetalOptions = { whorlFactor: 0.5 }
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

  const noiseLo = createValueNoise(14, 9101 + seedOff);
  const noiseMid = createValueNoise(44, 9202 + seedOff);
  const noiseHi = createValueNoise(144, 9303 + seedOff);
  const rng = mulberry32(9404 + seedOff);

  const veinCount = 52;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.42 + (rng() - 0.5) * 0.022,
      width: 0.0048 + rng() * 0.0056,
      strength: 0.28 + (1 - Math.abs(frac) * 1.1) * 0.46 + rng() * 0.14,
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
      const nHi = noiseHi(u * 74, v * 74);
      const fineGrain = (rng() - 0.5) * 0.036;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.022 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.003;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.72));
          veinSignal += g * vein.strength;
        }
      }

      const microStriae = Math.sin(aWarped * 195 + nMid * 2.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.7) * (1 - 0.36 * Math.pow(clamp01((v - 0.84) / 0.16), 1.4));
      const combinedVein = clamp01((veinSignal * 0.38 + microStriae * 0.09) * veinMask);

      // === Lilienthal (リリエンタール) Authentic Wisteria-Mauve Palette ===
      // Calibrated mid-value pigment so petals show rich cool wisteria-lavender even in bright studio key light:
      // Inner (wf=0): deep cool wisteria-violet (#8d6fab -> #b296ca)
      // Mid   (wf=0.5): poised lavender-mauve   (#9f85ba -> #c3afd6)
      // Outer (wf=1): airy muted lilac          (#ad98c0 -> #cdbce0)
      const lowerR = lerp(141, 173, wf);
      const lowerG = lerp(111, 152, wf);
      const lowerB = lerp(171, 192, wf);

      const upperR = lerp(178, 205, wf);
      const upperG = lerp(150, 188, wf);
      const upperB = lerp(202, 224, wf);

      const bodyBlend = smoothstep(0.12, 0.86, v);
      let r = lerp(lowerR, upperR, bodyBlend);
      let g = lerp(lowerG, upperG, bodyBlend);
      let b = lerp(lowerB, upperB, bodyBlend);

      // Subtle warm mauve-pink undertone on upper mid-blade (seen in sunlit photos 4 & 5)
      const warmMauveZone = smoothstep(0.32, 0.88, v) * (1 - absDu * 0.65);
      r = lerp(r, r + 8, warmMauveZone * lerp(0.38, 0.55, wf));
      g = lerp(g, g - 2, warmMauveZone * lerp(0.35, 0.45, wf));
      b = lerp(b, b + 4, warmMauveZone * 0.3);

      // Soft warm ivory-cream base right at the hidden petal claw
      const clawGlow = Math.exp(-Math.pow(v / 0.14, 1.9)) * Math.exp(-(du * du) / 0.16);
      r = lerp(r, 206, clawGlow * 0.35);
      g = lerp(g, 198, clawGlow * 0.38);
      b = lerp(b, 202, clawGlow * 0.28);

      // Delicate lilac-violet translucent venation (adds silky organic texture up close)
      r -= combinedVein * 10.5;
      g -= combinedVein * 14.5;
      b -= combinedVein * 6.5;

      // Subtle darker mauve-violet shading right at the pointed tip & upper crease
      const tipTone =
        smoothstep(0.7, 0.99, v) * Math.exp(-(du * du) / 0.22) * lerp(0.28, 0.16, wf);
      r = lerp(r, 154, tipTone * 0.42);
      g = lerp(g, 122, tipTone * 0.48);
      b = lerp(b, 178, tipTone * 0.35);

      // Gentle botanical watercolor mottling
      const mottle = (nLo - 0.5) * 6.8 + (nMid - 0.5) * 3.8 + (nHi - 0.5) * 2.4;
      r = Math.max(96, Math.min(228, r + mottle));
      g = Math.max(74, Math.min(216, g + mottle * 0.88));
      b = Math.max(122, Math.min(238, b + mottle * 0.92));

      // Firm, velvety-silky petal bump with crisp fine radial pleats
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.08;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.26) * 0.28 +
          (nMid - 0.5) * 0.09 +
          (nHi - 0.5) * 0.13 +
          fineGrain
      );

      // Natural velvety-matte petal surface (0.60..0.76) — avoids plastic specular glare!
      const rimSilky = Math.pow(clamp01(Math.max(v, absDu * 1.7)), 2.5);
      const rough = clamp01(
        0.68 -
          rimSilky * 0.06 +
          combinedVein * 0.05 +
          (nMid - 0.5) * 0.045 +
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
 * Generates Rosa Orientis Progressio Type-0 vigorous deep emerald semi-glossy shrub-rose foliage
 * textures for 'Lilienthal' (リリエンタール), matching the rich dark green sunlit leaves in the photos.
 */
export function createLilienthalLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 9505);
  const noiseMid = createValueNoise(40, 9606);
  const noiseHi = createValueNoise(100, 9707);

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

      const veinFreq = 12.0;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.4) * Math.PI)), 10) * 0.13 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 28 + nMid * 1.2) * Math.PI)), 10) * 0.11;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.7);

      // Rich deep healthy emerald Type-0 foliage (pairs harmoniously with wisteria-mauve blooms)
      const baseGrad = lerp(0.84, 1.08, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.66 + v * 0.32 - 0.16);
      let r = (30 + nLo * 11 + nMid * 4 + sunMottle * 6) * baseGrad;
      let g = (58 + nLo * 16 + nMid * 7 + sunMottle * 7) * baseGrad;
      let b = (20 + nLo * 6 + nMid * 2 + sunMottle * 2) * baseGrad;

      r = lerp(r, 78, totalVein * 0.46);
      g = lerp(g, 110, totalVein * 0.44);
      b = lerp(b, 42, totalVein * 0.38);

      // Subtle muted plum-bronze tint on serrated leaf margin
      const marginProximity = clamp01((absDu - 0.35) / 0.15);
      const plumEdge = Math.pow(marginProximity, 2.0) * (0.45 + 0.55 * nMid);
      r = lerp(r, 94, plumEdge * 0.22);
      g = lerp(g, 58, plumEdge * 0.2);
      b = lerp(b, 56, plumEdge * 0.18);

      r = Math.max(10, Math.min(176, r - net * 4));
      g = Math.max(20, Math.min(198, g - net * 5));
      b = Math.max(10, Math.min(138, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.16;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.35 -
          midrib * 0.39 -
          net * 0.22 +
          (nHi - 0.5) * 0.07
      );

      // Healthy semi-glossy Type-0 cuticle (0.42..0.72, catching crisp sunlit leaf highlights as in photos 4 & 5)
      const rough = clamp01(
        0.46 +
          totalVein * 0.18 +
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
