import * as THREE from 'three';
import type { ProceduralTextureSet } from './textures';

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

/**
 * Generates W. Kordes' Söhne Märchenrosen 'Novalis' (ノヴァーリス / KORfriedhar, ADR 2013)
 * petal textures:
 * - Clean, luminous cool porcelain-lavender modulation canvas (222..250) so dynamic vertex colors
 *   capture Novalis's celebrated pure blue-lavender / cool lilac tone without muddying or turning pink:
 *     dusty lavender-lilac bud -> luminous cool lilac-violet cup
 *     -> pure cool wisteria-lavender multi-petal rosette -> pale moonlit silver-lavender reflexed bloom!
 * - Crisp, silky-porcelain translucent surface (roughness 0.56..0.76) with delicate fanning veins
 *   and refined pearlescent luminance toward the pointed 宝珠弁 tip.
 */
export function createNovalisPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 201001);
  const noiseMid = createValueNoise(48, 201002);
  const noiseHi = createValueNoise(128, 201003);
  const rng = mulberry32(201004);

  // Delicate fanning vascular veins radiating toward the pointed jewel apex
  const veinCount = 42;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.24 + (rng() - 0.5) * 0.018,
      width: 0.0054 + rng() * 0.0072,
      strength: 0.28 + (1 - Math.abs(frac) * 1.15) * 0.44 + rng() * 0.14,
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
      const fineSilk = (rng() - 0.5) * 0.08;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.018 * clamp01(v * 1.28);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 12.0 + vein.wavePhase) * 0.0026;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.62));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 156 + nMid * 2.2) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 296 + nHi * 2.6) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.36 * Math.pow(clamp01((v - 0.82) / 0.18), 1.3));
      const combinedVein = clamp01(
        (veinSignal * 0.3 + striae * 0.1 + fineStriae * 0.05) * veinMask
      );

      // Luminous porcelain-lavender modulation canvas
      const vLift = smoothstep(0.05, 0.64, v);
      let r = lerp(222, 246, vLift);
      let g = lerp(218, 244, vLift);
      let b = lerp(234, 252, vLift);

      // Subtle cool silvery-lilac luminous rim along the pointed 宝珠弁 margin
      const topRim = smoothstep(0.78, 0.99, v);
      const sideRim = smoothstep(0.36, 0.5, absDu) * smoothstep(0.3, 0.82, v);
      const silverEdge = clamp01(Math.max(topRim * 0.78, sideRim * 0.48) * (0.8 + 0.2 * nMid));
      r = lerp(r, 244, silverEdge * 0.46);
      g = lerp(g, 244, silverEdge * 0.46);
      b = lerp(b, 254, silverEdge * 0.55);

      // Faint pale creamy-pearl claw at extreme petal base
      const clawMask = Math.exp(-(du * du) / 0.024 - (v * v) / 0.012) * (0.76 + 0.24 * nMid);
      r = lerp(r, 250, clawMask * 0.44);
      g = lerp(g, 248, clawMask * 0.46);
      b = lerp(b, 242, clawMask * 0.34);

      // Delicate cool lavender vascular veining (adds crisp translucent porcelain detail!)
      const veinTint = combinedVein * 0.095;
      r *= 1 - veinTint * 1.04;
      g *= 1 - veinTint * 1.12;
      b *= 1 - veinTint * 0.72;

      // Soft botanical micro-variation
      const mottle = (nLo - 0.5) * 9 + (nMid - 0.5) * 6 + (nHi - 0.5) * 3.5;
      r = Math.max(180, Math.min(254, r + mottle));
      g = Math.max(176, Math.min(254, g + mottle * 0.96));
      b = Math.max(198, Math.min(255, b + mottle * 0.88));

      // Bump: smooth crisp silk-porcelain blade with delicate radiating venation
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.075;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.22) * 0.24 +
          (nMid - 0.5) * 0.085 +
          (nHi - 0.5) * 0.14 +
          fineSilk
      );

      // Roughness: crisp porcelain-silky petal sheen (0.56..0.76) — lighter & silkier than dark velvet roses!
      const silkyBody = Math.sin(clamp01(v * 0.94) * Math.PI);
      const rough = clamp01(
        0.58 +
          silkyBody * 0.11 +
          combinedVein * 0.032 -
          silverEdge * 0.04 +
          (nHi - 0.5) * 0.035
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
 * Generates clean, vigorous Kordes ADR semi-glossy green foliage textures for 'Novalis' (ノヴァーリス):
 * - Crisp, healthy medium-dark emerald green that sets off Novalis's cool lavender-blue blooms
 * - Semi-glossy waxy cuticle (roughness 0.30..0.52) with clean pinnate veins and minimal red edge
 */
export function createNovalisLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 201011);
  const noiseMid = createValueNoise(40, 201012);
  const noiseHi = createValueNoise(100, 201013);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 42, v * 42);

      const midribWidth = lerp(0.022, 0.0052, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      const veinFreq = 11.6;
      const curveOffset = Math.pow(absDu * 2.0, 1.26) * 0.23;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.013) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 16);
      const latFade = clamp01(absDu * 9.5) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 25 + v * 19 + nMid * 1.3) * Math.PI)), 10) * 0.14 +
        Math.pow(Math.abs(Math.sin((u * 21 - v * 27 + nMid * 1.2) * Math.PI)), 10) * 0.12;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.72);

      // Healthy, cool-leaning Kordes ADR medium-dark green foliage
      const marginProximity = clamp01((absDu - 0.37) / 0.13);
      const baseGrad = lerp(0.84, 1.06, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.6 + v * 0.24 - 0.14);

      let r = (24 + nLo * 8.5 + nMid * 4.0 + sunMottle * 4.5) * baseGrad;
      let g = (66 + nLo * 16 + nMid * 6.5 + sunMottle * 7.5) * baseGrad;
      let b = (30 + nLo * 7.5 + nMid * 3.5 + sunMottle * 3.0) * baseGrad;

      // Crisp light-emerald venation
      r = lerp(r, 76, totalVein * 0.48);
      g = lerp(g, 118, totalVein * 0.48);
      b = lerp(b, 54, totalVein * 0.38);

      // Very subtle cool bronze-plum whisper right at serrated tips
      const edgeTint = Math.pow(marginProximity, 2.2) * (0.5 + 0.5 * nMid);
      r = lerp(r, 78, edgeTint * 0.22);
      g = lerp(g, 52, edgeTint * 0.18);
      b = lerp(b, 62, edgeTint * 0.18);

      r = Math.max(8, Math.min(168, r - net * 5.0));
      g = Math.max(18, Math.min(196, g - net * 7.0));
      b = Math.max(12, Math.min(144, b - net * 4.5));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.14;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.32 -
          midrib * 0.36 -
          net * 0.22 +
          (nHi - 0.5) * 0.07
      );

      // Semi-glossy healthy ADR cuticle (roughness 0.30..0.52)
      const rough = clamp01(
        0.31 +
          totalVein * 0.16 +
          net * 0.07 +
          (nMid - 0.5) * 0.06 +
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
 * Generates clean fresh-green sepals with a delicate cool lavender-sage tip blush for Novalis.
 */
export function createNovalisSepalTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 201021);
  const noiseHi = createValueNoise(64, 201022);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2;

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 48, v * 48);

      const tipBlush = smoothstep(0.6, 1.0, v);
      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.15, 2)) * 0.24;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;

      let r = lerp(58, 84, v * 0.55 + ridge) + (nLo - 0.5) * 12 + striae * 5;
      let g = lerp(110, 134, v * 0.45 + ridge) + (nLo - 0.5) * 14 + striae * 6;
      let b = lerp(48, 60, v * 0.45) + (nLo - 0.5) * 8;

      // Subtle cool lavender-mauve whisper at sepal tips
      const edgeTint = smoothstep(0.74, 0.96, du) * smoothstep(0.2, 0.74, v);
      const blushMask = clamp01(tipBlush * 0.44 + edgeTint * 0.3);
      r = lerp(r, 114, blushMask * 0.72);
      g = lerp(g, 82, blushMask * 0.52);
      b = lerp(b, 118, blushMask * 0.68);

      const fuzzEdge = clamp01((du - 0.87 + (nHi - 0.5) * 0.1) / 0.13);
      const fuzzMask = fuzzEdge * (1 - tipBlush * 0.88) * smoothstep(0.0, 0.1, v);
      r = lerp(r, 214, fuzzMask * 0.56);
      g = lerp(g, 218, fuzzMask * 0.56);
      b = lerp(b, 212, fuzzMask * 0.54);

      const bump = clamp01(
        0.46 + striae * 0.1 + ridge * 0.18 + fuzzMask * 0.24 + (nHi - 0.5) * 0.15
      );
      const rough = clamp01(0.7 + fuzzMask * 0.16 + (1 - striae) * 0.06 + (nHi - 0.5) * 0.06);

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
