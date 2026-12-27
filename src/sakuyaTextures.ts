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
  /** 0 = inner clear sakura-pink heart, 1 = outer blush sakura-white star petal */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates clear, velvety-matte sakura-pink silk carrier textures for Rosa Orientis Mini
 * 'Konohanahime Sakuya' (ロサオリエンティス ミニ「木花姫 さくや」), tuned to October bloom photos:
 * - Clean neutral-cool pearl-sakura carrier (multiplied by dynamic bloom-stage vertex colors)
 *   so inner whorls hold clear sakura rose-pink, mid petals glow soft baby-sakura pink,
 *   and outer star petals fade gracefully to frosty blush sakura-white with crisp pale rolled rims.
 * - Delicate fine radiating vascular veins, subtle paler central midrib striation, and
 *   soft powdery-velvet micro-roughness (never glossy plastic).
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
  const veinCount = 44;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.42 + (rng() - 0.5) * 0.02,
      width: 0.0048 + rng() * 0.006,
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

      const nLo = noiseLo(u * 5.2, v * 5.2);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 78, v * 78);
      const fineGrain = (rng() - 0.5) * 0.045;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.02 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0028;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.68));
          veinSignal += g * vein.strength;
        }
      }

      const microStriae = Math.sin(aWarped * 190 + nMid * 2.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.7) * (1 - 0.35 * Math.pow(clamp01((v - 0.84) / 0.16), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + microStriae * 0.08) * veinMask);

      // === Clear Sakura-Pink Velvety Carrier Texture ===
      // Clean luminous neutral-cool carrier so vertex colors render true sakura pink
      // (zero orange/apricot cast) with crisp pale rolled-edge highlights & subtle veining.
      const lowerBodyR = lerp(246, 248, wf);
      const lowerBodyG = lerp(236, 240, wf);
      const lowerBodyB = lerp(240, 243, wf);

      const upperBladeR = lerp(251, 253, wf);
      const upperBladeG = lerp(244, 248, wf);
      const upperBladeB = lerp(247, 250, wf);

      const bodyBlend = smoothstep(0.12, 0.8, v);
      let r = lerp(lowerBodyR, upperBladeR, bodyBlend);
      let g = lerp(lowerBodyG, upperBladeG, bodyBlend);
      let b = lerp(lowerBodyB, upperBladeB, bodyBlend);

      // Very subtle pale ivory-white midrib streak visible on outer pointed petals (Photo 4)
      const midribStreak =
        Math.exp(-(du * du) / (0.00055 + v * 0.0006)) *
        smoothstep(0.08, 0.32, v) *
        (1 - smoothstep(0.75, 0.98, v)) *
        lerp(0.12, 0.42, wf);
      r = lerp(r, 254, midribStreak);
      g = lerp(g, 252, midribStreak);
      b = lerp(b, 253, midribStreak);

      // Crisp pale sakura-white highlight along the rolled upper side margins & pointed apex
      const sideEdge = smoothstep(0.78, 0.99, absDu * 2.0) * smoothstep(0.42, 0.88, v);
      const tipEdge = smoothstep(0.84, 0.995, v);
      const rimEdge = clamp01(Math.max(sideEdge * 0.88, tipEdge));
      r = lerp(r, 255, rimEdge * 0.55);
      g = lerp(g, 252, rimEdge * 0.58);
      b = lerp(b, 254, rimEdge * 0.56);

      // Delicate sakura-pink radiating vascular veins (slightly deeper pink, never muddy)
      const veinTint = combinedVein * lerp(1.0, 0.85, wf);
      r -= veinTint * 3.0;
      g -= veinTint * 12.5;
      b -= veinTint * 7.5;

      // Soft powdery organic mottling
      const mottle = (nLo - 0.5) * 4.5 + (nMid - 0.5) * 3.0 + (nHi - 0.5) * 2.0;
      r = Math.max(222, Math.min(255, r + mottle));
      g = Math.max(206, Math.min(254, g + mottle * 0.92));
      b = Math.max(212, Math.min(255, b + mottle * 0.94));

      // Fine papery-velvet petal bump with subtle central keel & radiating veins
      const keelBump = Math.exp(-(du * du) / 0.004) * smoothstep(0.25, 0.9, v) * 0.05;
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.045;
      const bump = clamp01(
        0.5 +
          pillow +
          keelBump +
          (combinedVein - 0.22) * 0.2 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.13 +
          fineGrain
      );

      // Soft velvety-matte sakura petal roughness (0.68..0.82) — authentic matte velvet, never plastic
      const rimVelvet = Math.pow(clamp01(Math.max(v, absDu * 1.8)), 2.2);
      const rough = clamp01(
        0.76 -
          rimVelvet * 0.05 +
          combinedVein * 0.045 +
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
 * Generates authentic Sakuya sepal textures matching the real bud:
 * - Rich deep olive-moss green lower calyx blade
 * - Distinct reddish-copper / wine-bronze flush toward the long slender tips & side barbs
 * - Fine silvery-white downy fuzz (毛縁 / 細毛) along the lower margins & calyx clasp
 */
export function createSakuyaSepalTextures(anisotropy = 4): ProceduralTextureSet {
  const size = 256;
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

  const noiseLo = createValueNoise(12, 7811);
  const noiseHi = createValueNoise(64, 7822);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2; // 0 center -> 1 margin

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 48, v * 48);

      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.16, 2)) * 0.24;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;

      // Deep olive-moss green blade (matching the rich calyx tone framing the berry-rose bud)
      let r = lerp(56, 78, v * 0.5 + ridge) + (nLo - 0.5) * 12 + striae * 5;
      let g = lerp(80, 104, v * 0.45 + ridge) + (nLo - 0.5) * 14 + striae * 6;
      let b = lerp(30, 40, v * 0.4) + (nLo - 0.5) * 8;

      // Subtle bronze-tint only at the very sepal tip (fresh green calyx matches Photo 5)
      const tipBronze = smoothstep(0.76, 0.99, v);
      const marginBronze = smoothstep(0.74, 1.0, du) * smoothstep(0.45, 0.9, v) * 0.35;
      const bronzeMask = clamp01(tipBronze * 0.45 + marginBronze * 0.3);
      r = lerp(r, 128, bronzeMask);
      g = lerp(g, 72, bronzeMask * 0.55);
      b = lerp(b, 48, bronzeMask * 0.35);

      // Silvery-white downy fuzz along the lower calyx edges & base (clearly visible on bud sepals)
      const edgeFuzz = clamp01((du - 0.8 + (nHi - 0.5) * 0.14) / 0.2);
      const lowerFuzz = (1 - smoothstep(0.45, 0.78, v)) * clamp01(v / 0.06);
      const fuzzMask = edgeFuzz * lowerFuzz;
      const baseDown = (1 - smoothstep(0.0, 0.28, v)) * (0.28 + 0.42 * nHi) * 0.32;
      const totalFuzz = clamp01(fuzzMask * 0.72 + baseDown);
      r = lerp(r, 198, totalFuzz);
      g = lerp(g, 206, totalFuzz);
      b = lerp(b, 188, totalFuzz);

      const bump = clamp01(
        0.46 + striae * 0.1 + ridge * 0.18 + totalFuzz * 0.3 + (nHi - 0.5) * 0.18
      );
      const rough = clamp01(0.78 + totalFuzz * 0.18 + (1 - striae) * 0.04 + (nHi - 0.5) * 0.06);

      const idx = (py * size + px) * 4;
      cImg.data[idx] = Math.max(0, Math.min(255, r));
      cImg.data[idx + 1] = Math.max(0, Math.min(255, g));
      cImg.data[idx + 2] = Math.max(0, Math.min(255, b));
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
 * Generates Rosa Orientis Type-0 healthy miniature-rose foliage textures:
 * - Calm, medium-deep olive-forest green (harmonizing naturally with warm coral-rose blooms)
 * - Fine crisp miniature-rose venation and natural soft-satin cuticle
 * - Authentic subtle reddish-bronze anthocyanin tint along the fine serrated margin & petiole base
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

      // Calm medium-deep olive-forest green foliage (matches the real plant in the photo)
      const baseGrad = lerp(0.84, 1.06, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.68 + v * 0.32 - 0.16);
      let r = (38 + nLo * 12 + nMid * 6 + sunMottle * 7) * baseGrad;
      let g = (64 + nLo * 17 + nMid * 7 + sunMottle * 8) * baseGrad;
      let b = (28 + nLo * 7 + nMid * 3 + sunMottle * 3) * baseGrad;

      r = lerp(r, 88, totalVein * 0.46);
      g = lerp(g, 114, totalVein * 0.44);
      b = lerp(b, 50, totalVein * 0.36);

      // Delicate reddish-bronze anthocyanin rim along the serrated margin (as on real Sakuya shoots)
      const marginProximity = clamp01((absDu - 0.34) / 0.16);
      const softRim = Math.pow(marginProximity, 1.85) * (0.45 + 0.55 * nMid);
      r = lerp(r, 120, softRim * 0.32);
      g = lerp(g, 62, softRim * 0.24);
      b = lerp(b, 48, softRim * 0.18);

      r = Math.max(14, Math.min(188, r - net * 4));
      g = Math.max(24, Math.min(204, g - net * 5));
      b = Math.max(12, Math.min(144, b - net * 3));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.14;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.32 -
          midrib * 0.36 -
          net * 0.2 +
          (nHi - 0.5) * 0.07
      );

      // Natural soft-matte satin miniature leaf cuticle (0.60..0.84)
      const rough = clamp01(
        0.62 +
          totalVein * 0.16 +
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
