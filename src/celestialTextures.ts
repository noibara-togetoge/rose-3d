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

export interface CelestialPetalOptions {
  /** 0 = inner cool mauve-lavender heart, 1 = outer bluish silver-gray petal with whisper of celadon bud mist */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates ethereal bluish silver-gray & pale wisteria-mauve textures for
 * Rosa Orientis Progressio 'The Celestial' (ザ セレスティアル):
 * - Inner whorls (whorlFactor -> 0): cool luminous dusty wisteria / pale amethyst-mauve heart
 * - Mid whorls   (whorlFactor ~ 0.5): pearlescent bluish silver-lavender fading to misty silver margins
 * - Outer whorls (whorlFactor -> 1): cool bluish silver-gray with a whisper of translucent celadon-green
 *   bud blush along the outer shoulders & pointed jewel-tip (蕾の緑の名残)
 * - Ultra-fine cool crystalline radial veining and ethereal satin-pearl micro-texture
 */
export function createCelestialPetalTextures(
  anisotropy = 8,
  opts: CelestialPetalOptions = { whorlFactor: 0.5 }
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

  const noiseLo = createValueNoise(14, 8101 + seedOff);
  const noiseMid = createValueNoise(42, 8202 + seedOff);
  const noiseHi = createValueNoise(136, 8303 + seedOff);
  const rng = mulberry32(8404 + seedOff);

  const veinCount = 48;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.42 + (rng() - 0.5) * 0.02,
      width: 0.0048 + rng() * 0.0055,
      strength: 0.24 + (1 - Math.abs(frac) * 1.15) * 0.44 + rng() * 0.14,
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

      const nLo = noiseLo(u * 5.0, v * 5.0);
      const nMid = noiseMid(u * 15, v * 15);
      const nHi = noiseHi(u * 72, v * 72);
      const fineGrain = (rng() - 0.5) * 0.04;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.02 * clamp01(v * 1.3);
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

      const microStriae = Math.sin(aWarped * 195 + nMid * 1.9) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.42 * Math.pow(clamp01((v - 0.82) / 0.18), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + microStriae * 0.08) * veinMask);

      // === The Celestial (ザ セレスティアル) Ethereal Silver-Wisteria Palette ===
      // Inner heart (wf=0): cool dusty wisteria-mauve (#b29dc6 -> #ccbfd9)
      // Mid whorls (wf=0.5): luminous bluish silver-lavender (#c1bad6 -> #d8d8e6)
      // Outer guard (wf=1): cool bluish silver-gray (#c4c9d8 -> #dce1ea)
      const lowerR = lerp(178, 196, wf);
      const lowerG = lerp(158, 198, wf);
      const lowerB = lerp(198, 216, wf);

      const upperR = lerp(204, 218, wf);
      const upperG = lerp(192, 222, wf);
      const upperB = lerp(220, 232, wf);

      const bodyBlend = smoothstep(0.14, 0.84, v);
      let r = lerp(lowerR, upperR, bodyBlend);
      let g = lerp(lowerG, upperG, bodyBlend);
      let b = lerp(lowerB, upperB, bodyBlend);

      // Subtle cool moonlit-ivory glow at the deep petal claw
      const clawGlow = Math.exp(-Math.pow(v / 0.16, 1.85)) * Math.exp(-(du * du) / 0.18);
      r = lerp(r, 232, clawGlow * 0.42);
      g = lerp(g, 228, clawGlow * 0.46);
      b = lerp(b, 238, clawGlow * 0.42);

      // Subtle deeper cool lilac-plum contour kissing the pointed jewel-tip (宝珠の尖り)
      const tipShadow =
        smoothstep(0.7, 0.99, v) * Math.exp(-(du * du) / 0.2) * lerp(0.36, 0.24, wf);
      r = lerp(r, 178, tipShadow * 0.65);
      g = lerp(g, 166, tipShadow * 0.68);
      b = lerp(b, 202, tipShadow * 0.56);

      // Ethereal celadon-silver green bud mist on outer guard petals (蕾の淡緑の名残!)
      const guardGreenMask =
        smoothstep(0.55, 1.0, wf) *
        (smoothstep(0.5, 0.96, v) * 0.6 + smoothstep(0.24, 0.5, absDu) * smoothstep(0.2, 0.85, v) * 0.5);
      const greenMist = clamp01(guardGreenMask * (0.45 + 0.55 * nLo));
      r = lerp(r, 198, greenMist * 0.42);
      g = lerp(g, 214, greenMist * 0.36);
      b = lerp(b, 206, greenMist * 0.38);

      // Delicate crystalline lavender-silver veins
      r -= combinedVein * 9.5;
      g -= combinedVein * 10.5;
      b -= combinedVein * 5.0;

      // Soft atmospheric cloud mottling
      const mottle = (nLo - 0.5) * 6.0 + (nMid - 0.5) * 3.5 + (nHi - 0.5) * 2.2;
      r = Math.max(138, Math.min(242, r + mottle));
      g = Math.max(130, Math.min(244, g + mottle * 0.95));
      b = Math.max(162, Math.min(250, b + mottle * 0.92));

      // Silky pearlescent bump with delicate radiating veins
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.065;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.22 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.12 +
          fineGrain
      );

      // Cool ethereal satin-pearl roughness (0.48..0.64) for silvery-mist sheen
      const rimPearl = Math.pow(clamp01(Math.max(v, absDu * 1.7)), 2.4);
      const rough = clamp01(
        0.56 -
          rimPearl * 0.06 +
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
 * Generates Rosa Orientis Progressio Type-0 cool deep forest-slate rose foliage textures
 * that frame the bluish silver-wisteria blooms of 'The Celestial' harmoniously.
 */
export function createCelestialLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 8505);
  const noiseMid = createValueNoise(40, 8606);
  const noiseHi = createValueNoise(100, 8707);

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

      // Calm warm olive-yellow-green Type-0 foliage (shifted from cool blue toward warm yellow)
      const baseGrad = lerp(0.85, 1.08, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.66 + v * 0.32 - 0.16);
      let r = (43 + nLo * 13 + nMid * 5 + sunMottle * 8) * baseGrad;
      let g = (67 + nLo * 17 + nMid * 7 + sunMottle * 8) * baseGrad;
      let b = (17 + nLo * 4 + nMid * 2) * baseGrad;

      r = lerp(r, 98, totalVein * 0.48);
      g = lerp(g, 122, totalVein * 0.46);
      b = lerp(b, 38, totalVein * 0.4);

      // Very delicate warm muted edge on serrated margin
      const marginProximity = clamp01((absDu - 0.35) / 0.15);
      const plumEdge = Math.pow(marginProximity, 2.0) * (0.45 + 0.55 * nMid);
      r = lerp(r, 98, plumEdge * 0.16);
      g = lerp(g, 70, plumEdge * 0.14);
      b = lerp(b, 52, plumEdge * 0.14);

      r = Math.max(12, Math.min(185, r - net * 4));
      g = Math.max(24, Math.min(205, g - net * 5));
      b = Math.max(14, Math.min(155, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.34 -
          midrib * 0.38 -
          net * 0.22 +
          (nHi - 0.5) * 0.07
      );

      // Soft natural botanical satin-matte cuticle (0.55..0.82)
      const rough = clamp01(
        0.59 +
          totalVein * 0.17 +
          net * 0.07 +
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
