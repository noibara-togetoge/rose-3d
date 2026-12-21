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
  /** 0 = rich luminous wisteria-lilac heart, 1 = soft pale wisteria outer petal with subtle green nuance */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates rich, refined wisteria-lavender (藤色) petal textures for
 * Rosa Orientis Progressio 'Lilienthal' (リリエンタール):
 * - Distinct from The Celestial's cool silver-gray: Lilienthal carries a classic,
 *   luminous Japanese wisteria purple-lilac hue with graceful rose-violet warmth in the heart
 * - Inner whorls (whorlFactor -> 0): vivid yet refined wisteria-violet (#b985cc -> #d4aae2)
 * - Mid whorls   (whorlFactor ~ 0.5): serene lavender-wisteria (#cca2dc -> #e3c8ec)
 * - Outer whorls (whorlFactor -> 1): soft airy pale wisteria (#dec2e8 -> #ede0f2) with
 *   a whisper of pale green bud blush along the outer shoulders (少しグリーンを帯びた藤色)
 * - Firm, substantial petal substance (花持ち抜群のしっかりした弁質) rendered with silky-matte depth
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
  const noiseMid = createValueNoise(42, 9202 + seedOff);
  const noiseHi = createValueNoise(136, 9303 + seedOff);
  const rng = mulberry32(9404 + seedOff);

  const veinCount = 46;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.38 + (rng() - 0.5) * 0.02,
      width: 0.005 + rng() * 0.0058,
      strength: 0.25 + (1 - Math.abs(frac) * 1.15) * 0.44 + rng() * 0.14,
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
      const nMid = noiseMid(u * 15, v * 15);
      const nHi = noiseHi(u * 70, v * 70);
      const fineGrain = (rng() - 0.5) * 0.04;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.02 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.003;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.7));
          veinSignal += g * vein.strength;
        }
      }

      const microStriae = Math.sin(aWarped * 185 + nMid * 1.9) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.44 * Math.pow(clamp01((v - 0.82) / 0.18), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + microStriae * 0.08) * veinMask);

      // === Lilienthal (リリエンタール) Graceful Wisteria-Lilac Gradient ===
      // Inner heart (wf=0): luminous wisteria-lavender (#b782ca -> #d6ade4)
      // Mid petals  (wf=0.5): serene pastel wisteria (#cca2dd -> #e3c8ee)
      // Outer guard (wf=1): airy pale lilac-wisteria (#dcc4e6 -> #eee2f4)
      const lowerR = lerp(183, 220, wf);
      const lowerG = lerp(130, 196, wf);
      const lowerB = lerp(202, 230, wf);

      const upperR = lerp(214, 238, wf);
      const upperG = lerp(173, 226, wf);
      const upperB = lerp(228, 244, wf);

      const bodyBlend = smoothstep(0.14, 0.85, v);
      let r = lerp(lowerR, upperR, bodyBlend);
      let g = lerp(lowerG, upperG, bodyBlend);
      let b = lerp(lowerB, upperB, bodyBlend);

      // Subtle warm creamy-ivory glow at the deep petal claw
      const clawGlow = Math.exp(-Math.pow(v / 0.16, 1.85)) * Math.exp(-(du * du) / 0.18);
      r = lerp(r, 242, clawGlow * 0.48);
      g = lerp(g, 232, clawGlow * 0.52);
      b = lerp(b, 236, clawGlow * 0.42);

      // Gentle deeper lilac-orchid shading near the tip & rolled shoulders (accentuates semi-pointed phase)
      const tipBlush =
        smoothstep(0.66, 0.99, v) * Math.exp(-(du * du) / 0.24) * lerp(0.32, 0.22, wf);
      r = lerp(r, 186, tipBlush * 0.62);
      g = lerp(g, 134, tipBlush * 0.68);
      b = lerp(b, 206, tipBlush * 0.54);

      // Subtle translucent pale-green bud flush on outermost guard petals (少しグリーンを帯びた藤色)
      const guardGreenMask =
        smoothstep(0.62, 1.0, wf) *
        (smoothstep(0.55, 0.96, v) * 0.5 + smoothstep(0.28, 0.5, absDu) * smoothstep(0.2, 0.85, v) * 0.45);
      const greenNuance = clamp01(guardGreenMask * (0.45 + 0.55 * nLo));
      r = lerp(r, 204, greenNuance * 0.34);
      g = lerp(g, 222, greenNuance * 0.34);
      b = lerp(b, 206, greenNuance * 0.32);

      // Delicate lilac-purple translucent veins
      r -= combinedVein * 8.0;
      g -= combinedVein * 12.5;
      b -= combinedVein * 5.0;

      // Soft watercolor mottling
      const mottle = (nLo - 0.5) * 5.5 + (nMid - 0.5) * 3.4 + (nHi - 0.5) * 2.2;
      r = Math.max(140, Math.min(248, r + mottle));
      g = Math.max(96, Math.min(242, g + mottle * 0.9));
      b = Math.max(160, Math.min(252, b + mottle * 0.92));

      // Substantial firm petal bump (花持ち抜群の弁質)
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.07;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.23 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.12 +
          fineGrain
      );

      // Refined silky-satin roughness (0.52..0.67)
      const rimSilky = Math.pow(clamp01(Math.max(v, absDu * 1.7)), 2.5);
      const rough = clamp01(
        0.59 -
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
 * Generates Rosa Orientis Progressio Type-0 vigorous deep emerald shrub-rose foliage textures
 * for 'Lilienthal' (リリエンタール).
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

      // Calm healthy yellow-green-infused Type-0 foliage (pairs softly with wisteria-lilac blooms)
      const baseGrad = lerp(0.85, 1.09, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.66 + v * 0.32 - 0.16);
      let r = (37 + nLo * 12 + nMid * 5 + sunMottle * 7) * baseGrad;
      let g = (68 + nLo * 18 + nMid * 8 + sunMottle * 8) * baseGrad;
      let b = (26 + nLo * 7 + nMid * 3 + sunMottle * 2) * baseGrad;

      r = lerp(r, 92, totalVein * 0.5);
      g = lerp(g, 126, totalVein * 0.48);
      b = lerp(b, 52, totalVein * 0.4);

      // Subtle muted plum tint on serrated leaf margin
      const marginProximity = clamp01((absDu - 0.35) / 0.15);
      const plumEdge = Math.pow(marginProximity, 2.0) * (0.45 + 0.55 * nMid);
      r = lerp(r, 102, plumEdge * 0.2);
      g = lerp(g, 68, plumEdge * 0.18);
      b = lerp(b, 66, plumEdge * 0.16);

      r = Math.max(12, Math.min(188, r - net * 4));
      g = Math.max(24, Math.min(208, g - net * 5));
      b = Math.max(12, Math.min(148, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.34 -
          midrib * 0.38 -
          net * 0.22 +
          (nHi - 0.5) * 0.07
      );

      // Natural satin-matte Type-0 cuticle (0.54..0.82)
      const rough = clamp01(
        0.58 +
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
