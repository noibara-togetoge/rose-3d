import * as THREE from 'three';

export interface ProceduralTextureSet {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
}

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
 * Generates deep blackish-crimson velvety Krabat (クラバート) petal textures:
 * - u = 0..1 across petal width (0.5 = centerline)
 * - v = 0..1 from claw/base (0) to tip/margin (1)
 * Color ramps from near-black plum-burgundy base -> ultra-deep blackened crimson mid
 * -> rich velvety ruby-crimson margin & fold highlight (never bright scarlet).
 * Bump and roughness maps carry dense epidermal velvet papillae and fine fanning veins.
 */
export function createPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 101);
  const noiseMid = createValueNoise(48, 202);
  const noiseHi = createValueNoise(144, 303);
  const rng = mulberry32(404);

  // Pre-generate fanning vein angles emanating below the claw (0.5, -0.18)
  const veinCount = 38;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.24 + (rng() - 0.5) * 0.024,
      width: 0.007 + rng() * 0.01,
      strength: 0.32 + (1 - Math.abs(frac) * 1.2) * 0.5 + rng() * 0.18,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    // Canvas y=0 is top, which maps to UV v=1 (petal tip) in Three.js flipY=true
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      // Polar coords from a point slightly below the petal base
      const oy = v + 0.16;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      // Multi-scale organic noise (stronger fine velvet pile)
      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 20, v * 20);
      const nHi = noiseHi(u * 76, v * 76);
      const fineGrain = (rng() - 0.5) * 0.14;

      // Primary fanning veins + secondary higher-frequency striations
      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.026 * clamp01(v * 1.4);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 15 + vein.wavePhase) * 0.004;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.4) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.65));
          veinSignal += g * vein.strength;
        }
      }

      // Fine radiating striae (micro-capillaries / velvet ribs)
      const striae = Math.sin(aWarped * 165 + nMid * 3.2) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 330 + nHi * 3.8) * 0.5 + 0.5;

      // Fade veins softly near the claw and edge so the velvet reads lush and organic
      const veinMask = Math.pow(clamp01(v * 1.5), 0.72) * (1 - 0.48 * Math.pow(clamp01((v - 0.76) / 0.24), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + striae * 0.12 + fineStriae * 0.06) * veinMask);

      // Krabat blackened-crimson gradient (true near-black velvet heart -> deep dark ruby edge)
      const edgeProximity = clamp01(Math.max(v, absDu * 1.85));
      const rimGlow = Math.pow(edgeProximity, 3.2) * 0.2 + Math.pow(clamp01(v), 4.6) * 0.14;

      const tBaseToMid = clamp01(v / 0.48);
      const tMidToEdge = clamp01((v - 0.42) / 0.58);

      // Deep velvety blackened burgundy-crimson matching Krabat (黒赤ビロード):
      // Keeps dark near-black heart while preserving readable fold separation & ruby velvet rims
      let r = lerp(12, 44, Math.pow(tBaseToMid, 0.94));
      let g = lerp(1.0, 2.2, tBaseToMid);
      let b = lerp(2.8, 6.2, tBaseToMid);

      r = lerp(r, 78, Math.pow(tMidToEdge, 1.08));
      g = lerp(g, 4.5, Math.pow(tMidToEdge, 1.2));
      b = lerp(b, 10.0, Math.pow(tMidToEdge, 1.12));

      // Subtle ruby-carmine gleam right on curled rims & tip margin
      const sideEdge = Math.pow(clamp01((absDu - 0.32) / 0.18), 2.2);
      const tipRuby = Math.pow(clamp01((v - 0.8) / 0.2), 1.9);
      r += (rimGlow + sideEdge * 0.16 + tipRuby * 0.18) * 26;
      g += (rimGlow + sideEdge * 0.08 + tipRuby * 0.1) * 3.4;
      b += (rimGlow + sideEdge * 0.12 + tipRuby * 0.14) * 5.8;

      // Darken petal heart & lower-middle for deep black-velvet absorption without crushing folds
      const lowerCenterShade = Math.exp(-(du * du) / 0.11 - (v - 0.18) * (v - 0.18) / 0.15);
      r *= 1 - lowerCenterShade * 0.44;
      g *= 1 - lowerCenterShade * 0.48;
      b *= 1 - lowerCenterShade * 0.42;

      // Subtle velvety vein darkening
      const veinDark = combinedVein * 0.15;
      r *= 1 - veinDark;
      g *= 1 - veinDark * 1.15;
      b *= 1 - veinDark * 0.95;

      // Fine velvet pile mottling & epidermal shimmer
      const mottle = (nLo - 0.5) * 10 + (nMid - 0.5) * 6 + (nHi - 0.5) * 6;
      r = Math.max(7, Math.min(138, r + mottle));
      g = Math.max(0, Math.min(22, g + mottle * 0.08));
      b = Math.max(1, Math.min(30, b + mottle * 0.12));

      // Bump height: soft inter-vein cushions + delicate vein grooves + dense velvet papillae
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.09;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.3) * 0.28 +
          (nMid - 0.5) * 0.13 +
          (nHi - 0.5) * 0.32 +
          fineGrain
      );

      // Roughness: rich dead-matte velvet pile (0.93..0.99)
      const velvetZone = Math.sin(clamp01(v * 0.92) * Math.PI);
      const rough = clamp01(
        0.93 +
          velvetZone * 0.05 +
          combinedVein * 0.02 -
          edgeProximity * 0.025 +
          (nHi - 0.5) * 0.045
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
 * Generates fresh-green Krabat sepal textures with characteristic pale silvery-white
 * woolly/fuzzy margins (毛縁) clearly visible on the buds and open blooms.
 */
export function createSepalTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 1111);
  const noiseHi = createValueNoise(64, 2222);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2; // 0 at center, 1 at edge

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 48, v * 48);

      // Fresh olive-yellow green blade (matches the buds in Krabat photos)
      const tipWarm = clamp01((v - 0.65) / 0.35);
      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.14, 2)) * 0.25;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;

      let r = lerp(74, 96, v * 0.6 + ridge) + (nLo - 0.5) * 14 + striae * 6;
      let g = lerp(118, 142, v * 0.5 + ridge) + (nLo - 0.5) * 18 + striae * 7;
      let b = lerp(42, 54, v * 0.5) + (nLo - 0.5) * 10;

      // Subtle reddish-bronze blush near the very tip of sepal
      r = lerp(r, 128, tipWarm * 0.38);
      g = lerp(g, 96, tipWarm * 0.25);

      // Delicate pale silvery-white fuzzy margins (毛縁) hugging just the very edge
      const fuzzEdge = clamp01((du - 0.86 + (nHi - 0.5) * 0.11) / 0.14);
      const fuzzMask = fuzzEdge * (1 - clamp01((v - 0.72) / 0.28) * 0.85) * clamp01(v / 0.08);
      r = lerp(r, 218, fuzzMask * 0.78);
      g = lerp(g, 226, fuzzMask * 0.78);
      b = lerp(b, 206, fuzzMask * 0.74);

      const bump = clamp01(0.46 + striae * 0.1 + ridge * 0.18 + fuzzMask * 0.28 + (nHi - 0.5) * 0.16);
      const rough = clamp01(0.76 + fuzzMask * 0.18 + (1 - striae) * 0.05 + (nHi - 0.5) * 0.06);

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
 * Generates dark glossy serrated rose leaflet textures:
 * - u = 0..1 across width (0.5 = midrib)
 * - v = 0..1 from petiolule base (0) to leaflet tip (1)
 */
export function createLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 505);
  const noiseMid = createValueNoise(40, 606);
  const noiseHi = createValueNoise(100, 707);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 40, v * 40);

      // Central midrib
      const midribWidth = lerp(0.022, 0.005, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Pinnate lateral veins curving upward toward the serrated margin
      const veinFreq = 11.5;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      // Subtle tertiary reticulate network between lateral veins
      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.4) * Math.PI)), 10) * 0.16 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 28 + nMid * 1.2) * Math.PI)), 10) * 0.14;

      const totalVein = clamp01(midrib * 0.95 + lateralVein * 0.72);

      // Deep, rich olive-forest green with anthocyanin bronze margin matching dark-crimson Krabat
      const marginProximity = clamp01((absDu - 0.33) / 0.17);
      const baseDark = lerp(0.84, 1.06, clamp01(v * 0.78 + 0.16));
      const sunMottle = clamp01(nLo * 0.65 + v * 0.3 - 0.18);

      let r = (29 + nLo * 10 + nMid * 5 + sunMottle * 5) * baseDark;
      let g = (56 + nLo * 16 + nMid * 7 + sunMottle * 6) * baseDark;
      let b = (22 + nLo * 6 + nMid * 3 + sunMottle * 1) * baseDark;

      // Subdued olive-green midrib & lateral veins
      r = lerp(r, 76, totalVein * 0.54);
      g = lerp(g, 102, totalVein * 0.5);
      b = lerp(b, 42, totalVein * 0.4);

      // Anthocyanin reddish-bronze serrated edge tint characteristic of deep-crimson rose foliage
      const edgeTint = Math.pow(marginProximity, 1.85) * (0.55 + 0.45 * nMid);
      r = lerp(r, 94, edgeTint * 0.48);
      g = lerp(g, 42, edgeTint * 0.34);
      b = lerp(b, 32, edgeTint * 0.26);

      // Slight darkening inside fine inter-vein cushions
      r = Math.max(8, Math.min(165, r - net * 6));
      g = Math.max(14, Math.min(180, g - net * 8));
      b = Math.max(8, Math.min(130, b - net * 5));

      // Bump: inter-vein leaf blade gently convex, veins delicately recessed on upper surface
      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.14;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.34 -
          midrib * 0.38 -
          net * 0.28 +
          (nHi - 0.5) * 0.08
      );

      // Natural rose leaf roughness: matte-satin foliage (0.62..0.86) on blade, rougher in veins
      const rough = clamp01(
        0.66 +
          totalVein * 0.16 +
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

/**
 * Generates subtle striated olive-green cane textures with gentle burgundy blush.
 */
export function createStemTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 808);
  const noiseHi = createValueNoise(48, 909);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const nLo = noiseLo(u * 8, v * 4);
      const nHi = noiseHi(u * 36, v * 10);
      const striation = Math.sin(u * Math.PI * 2 * 18 + nLo * 2.2) * 0.5 + 0.5;

      // Fresh olive-green with subtle wine-red blush patches
      const blush = clamp01((nLo - 0.62) * 1.9) * 0.45;
      let r = lerp(58, 86, blush) + striation * 4 + (nHi - 0.5) * 5;
      let g = lerp(96, 68, blush) + striation * 5 + (nHi - 0.5) * 5;
      let b = lerp(42, 40, blush) + striation * 2 + (nHi - 0.5) * 3;

      const bump = clamp01(0.47 + striation * 0.14 + (nHi - 0.5) * 0.14);
      const rough = clamp01(0.62 + (1 - striation) * 0.12 + (nHi - 0.5) * 0.07);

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

  const map = configureTexture(colorCanvas, true, anisotropy, THREE.RepeatWrapping, THREE.RepeatWrapping);
  const bumpMap = configureTexture(bumpCanvas, false, anisotropy, THREE.RepeatWrapping, THREE.RepeatWrapping);
  const roughnessMap = configureTexture(roughCanvas, false, anisotropy, THREE.RepeatWrapping, THREE.RepeatWrapping);
  map.repeat.set(1, 3);
  bumpMap.repeat.set(1, 3);
  roughnessMap.repeat.set(1, 3);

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
