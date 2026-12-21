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

/** Simple 2D smooth value noise for organic watercolor & tissue micro-variation. */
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

export interface ApricotChiffonPetalOptions {
  /** 0 = rich glowing mango-apricot heart, 0.5 = luscious coral-apricot ruffles, 1 = soft peach-apricot outer guard */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates saturated yet airy chiffon-silk petal textures for Kordes 'Apricot Chiffon':
 * - Rich luminous mango-gold / warm tangerine throat & claw (v = 0..0.38)
 * - Luscious apricot-orange to warm coral-salmon peach body (calibrated for ACES tone mapping
 *   so petals glow vividly warm apricot rather than washing out to pale beige)
 * - Crisp, sheer pale champagne-peach luminous edge right along the ruffled outer border
 *   (v = 0.87..1.0), outlining every overlapping wavy fold just like the reference photos!
 * - Delicate fanning vascular veins & fine chiffon crepe micro-fluting.
 */
export function createApricotChiffonPetalTextures(
  anisotropy = 8,
  opts: ApricotChiffonPetalOptions = { whorlFactor: 0.5 }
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

  const noiseLo = createValueNoise(12, 7101 + seedOff);
  const noiseMid = createValueNoise(36, 7202 + seedOff);
  const noiseHi = createValueNoise(136, 7303 + seedOff);
  const rng = mulberry32(7404 + seedOff);

  const veinCount = 50;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.44 + (rng() - 0.5) * 0.02,
      width: 0.0045 + rng() * 0.005,
      strength: 0.28 + (1 - Math.abs(frac) * 1.06) * 0.46 + rng() * 0.14,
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

      const nLo = noiseLo(u * 4.8, v * 4.8);
      const nMid = noiseMid(u * 15.0, v * 15.0);
      const nHi = noiseHi(u * 70.0, v * 70.0);
      const fineGrain = (rng() - 0.5) * 0.045;

      let veinSignal = 0;
      const warp = (nLo - 0.5) * 0.022 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14.0 + vein.wavePhase) * 0.003;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.7));
          veinSignal += g * vein.strength;
        }
      }

      const crepeStriae = Math.sin(aWarped * 175 + nMid * 2.6) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 320 + nHi * 2.8) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.5), 0.68) * (1 - 0.3 * Math.pow(clamp01((v - 0.86) / 0.14), 1.4));
      const combinedVein = clamp01(
        (veinSignal * 0.38 + crepeStriae * 0.12 + fineStriae * 0.05) * veinMask
      );

      // === Vivid Warm Apricot-Coral Chiffon Palette (Photos 1, 2, 3 & 4) ===
      // Inner (wf=0): glowing mango-gold & rich apricot orange (Photos 1 & 3)
      // Mid   (wf=0.5): luscious apricot-peach with sweet coral-salmon blush (Photo 2!)
      // Outer (wf=1): airy peach-apricot fading gracefully to soft champagne-cream rims (Photo 4)
      let r = lerp(244, 242, wf);
      let g = lerp(114, 144, wf);
      let b = lerp(38, 102, wf);

      // Sweet coral-salmon / rosy-peach watercolor blush across the mid-upper belly (Photo 2 & 3!)
      const coralPatch =
        smoothstep(0.24, 0.74, v) *
        (1 - smoothstep(0.86, 0.99, v) * 0.48) *
        (0.62 + 0.38 * nLo) *
        lerp(0.82, 0.68, wf);
      r = lerp(r, 242, coralPatch * 0.78);
      g = lerp(g, 96, coralPatch * 0.72);
      b = lerp(b, 78, coralPatch * 0.68);

      // Glowing golden-mango honey throat at the lower cup / claw (Photo 1 & 3!)
      const throatMask = Math.exp(-Math.pow(v / lerp(0.46, 0.32, wf), 1.55));
      r = lerp(r, 248, throatMask * lerp(0.95, 0.64, wf));
      g = lerp(g, 166, throatMask * lerp(0.92, 0.6, wf));
      b = lerp(b, 26, throatMask * lerp(0.94, 0.54, wf));

      // Rich apricot-orange bridge between golden throat and coral-peach belly
      const apricotBridge =
        smoothstep(0.1, 0.36, v) * (1 - smoothstep(0.44, 0.76, v)) * lerp(0.7, 0.34, wf);
      r = lerp(r, 246, apricotBridge);
      g = lerp(g, 126, apricotBridge);
      b = lerp(b, 42, apricotBridge);

      // Signature Apricot Chiffon sheer light-cream / pastel-peach ruffled border!
      // Smoothly feathered near the wavy margin so every ruffle catches soft luminous rim light.
      const edgeCoord = Math.max(v, absDu * 1.92 * smoothstep(0.32, 0.76, v));
      const softRimNoise = (nLo - 0.5) * 0.048 + (nMid - 0.5) * 0.025;
      const rimGlow = smoothstep(lerp(0.81, 0.7, wf), 0.985, edgeCoord + softRimNoise);
      const crispChiffonLip = smoothstep(lerp(0.9, 0.84, wf), 1.0, edgeCoord + softRimNoise * 0.45);

      // Soft warm peach-cream transition approaching the margin
      r = lerp(r, 249, rimGlow * lerp(0.5, 0.72, wf));
      g = lerp(g, 184, rimGlow * lerp(0.48, 0.72, wf));
      b = lerp(b, 142, rimGlow * lerp(0.46, 0.7, wf));

      // Sheer champagne-peach luminous lip right along the wave crest
      r = lerp(r, 252, crispChiffonLip * lerp(0.64, 0.84, wf));
      g = lerp(g, 218, crispChiffonLip * lerp(0.6, 0.82, wf));
      b = lerp(b, 184, crispChiffonLip * lerp(0.56, 0.8, wf));

      // Subtle pale creamy-celadon tint right at the claw of outermost guard petals (Photo 4)
      const guardClaw = wf * wf * Math.exp(-Math.pow(v / 0.2, 1.8));
      r = lerp(r, 212, guardClaw * 0.42);
      g = lerp(g, 214, guardClaw * 0.42);
      b = lerp(b, 168, guardClaw * 0.42);

      // Delicate warm-apricot vascular veins (adds rich organic texture in closeups)
      r -= combinedVein * 6.0;
      g -= combinedVein * 14.0;
      b -= combinedVein * 10.5;

      // Soft organic mottling
      const mottle = (nLo - 0.5) * 6.5 + (nMid - 0.5) * 4.0 + (nHi - 0.5) * 2.5;
      r = Math.max(150, Math.min(252, r + mottle));
      g = Math.max(52, Math.min(234, g + mottle * 0.82));
      b = Math.max(16, Math.min(204, b + mottle * 0.76));

      // Chiffon silk-crepe bump: fine fanning veins + delicate pleated fluting toward the wavy edge
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.06;
      const crepeRipple = (crepeStriae - 0.5) * 0.18 * smoothstep(0.38, 0.96, v);
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.26 +
          crepeRipple +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.13 +
          fineGrain
      );

      // Silky-chiffon roughness (0.56..0.72)
      const rough = clamp01(
        0.62 +
          (1 - rimGlow) * 0.05 +
          combinedVein * 0.045 +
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
 * Generates Kordes healthy dark glossy forest-green serrated foliage textures
 * matching the lush deep-green leaves framing Apricot Chiffon in the reference photos.
 */
export function createApricotChiffonLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

      // Calm medium-deep yellow-green-infused rose foliage (balanced against soft apricot blooms)
      const baseGrad = lerp(0.85, 1.09, clamp01(v * 0.78 + 0.16));
      const sunMottle = clamp01(nLo * 0.68 + v * 0.32 - 0.16);
      let r = (36 + nLo * 12 + nMid * 6 + sunMottle * 7) * baseGrad;
      let g = (66 + nLo * 18 + nMid * 8 + sunMottle * 8) * baseGrad;
      let b = (21 + nLo * 6 + nMid * 3 + sunMottle * 1) * baseGrad;

      r = lerp(r, 90, totalVein * 0.52);
      g = lerp(g, 122, totalVein * 0.5);
      b = lerp(b, 45, totalVein * 0.4);

      r = Math.max(12, Math.min(185, r - net * 5));
      g = Math.max(24, Math.min(205, g - net * 7));
      b = Math.max(10, Math.min(135, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.25 +
          (nHi - 0.5) * 0.08
      );

      // Natural satin-matte botanical cuticle (0.54..0.82), soft under strong rim light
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
