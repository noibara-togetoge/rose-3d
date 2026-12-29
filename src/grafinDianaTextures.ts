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
 * Generates W. Kordes' Söhne Parfuma® 'Gräfin Diana' (グレーフィン ディアナ / KORdiagraf, ADR 2012)
 * petal textures:
 * - Clean luminous neutral-wine modulation canvas (202..240) so dynamic vertex colors accurately
 *   drive Gräfin Diana's iconic evolution:
 *     dramatic near-black violet bud -> deep burgundy-wine high-centered cup
 *     -> royal purple-red / deep wine-crimson nostalgic rosette -> glowing magenta-burgundy mature bloom!
 * - Thick, resilient velvety epidermal pile (roughness 0.80..0.93) with fanning vascular veins
 *   and subtle blackberry-velvet shading along the petal rims.
 */
export function createGrafinDianaPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 201201);
  const noiseMid = createValueNoise(48, 201202);
  const noiseHi = createValueNoise(144, 201203);
  const rng = mulberry32(201204);

  // Fanning vascular veins radiating gracefully from the thick petal claw
  const veinCount = 46;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.36 + (rng() - 0.5) * 0.018,
      width: 0.006 + rng() * 0.008,
      strength: 0.32 + (1 - Math.abs(frac) * 1.1) * 0.48 + rng() * 0.14,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.17;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 20, v * 20);
      const nHi = noiseHi(u * 80, v * 80);
      const finePile = (rng() - 0.5) * 0.12;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.02 * clamp01(v * 1.3);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 13.0 + vein.wavePhase) * 0.003;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.62));
          veinSignal += g * vein.strength;
        }
      }

      const striae = Math.sin(aWarped * 168 + nMid * 2.6) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 324 + nHi * 3.0) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.4 * Math.pow(clamp01((v - 0.8) / 0.2), 1.35));
      const combinedVein = clamp01(
        (veinSignal * 0.34 + striae * 0.11 + fineStriae * 0.055) * veinMask
      );

      // Luminous clean canvas (bright enough so vivid crimson-magenta inner petals glow brilliantly!)
      const vLift = smoothstep(0.04, 0.52, v);
      let r = lerp(218, 246, vLift);
      let g = lerp(206, 238, vLift);
      let b = lerp(214, 244, vLift);

      // Subtle velvety darkening right at the extreme edge (adds plush suede depth without muddying)
      const topRim = smoothstep(0.86, 0.995, v);
      const sideRim = smoothstep(0.38, 0.5, absDu) * smoothstep(0.3, 0.78, v);
      const velvetRim = clamp01(Math.max(topRim * 0.72, sideRim * 0.45) * (0.78 + 0.22 * nMid));
      r = lerp(r, 188, velvetRim * 0.42);
      g = lerp(g, 170, velvetRim * 0.48);
      b = lerp(b, 198, velvetRim * 0.34);

      // Subtle warm ivory-rose basal claw highlight deep inside the petal base
      const clawMask = Math.exp(-(du * du) / 0.02 - (v * v) / 0.01) * (0.74 + 0.26 * nMid);
      const clawStreaks =
        Math.exp(-(du * du) / 0.048) *
        Math.exp(-Math.pow(v / 0.14, 1.75)) *
        Math.pow(striae, 2.2) *
        0.3;
      const basalFleck = clamp01(clawMask * 0.55 + clawStreaks);
      r = lerp(r, 246, basalFleck * 0.44);
      g = lerp(g, 232, basalFleck * 0.44);
      b = lerp(b, 228, basalFleck * 0.4);

      // Subtle darker wine vascular veins
      const veinDark = combinedVein * 0.14;
      r *= 1 - veinDark * 0.92;
      g *= 1 - veinDark * 1.12;
      b *= 1 - veinDark * 0.95;

      // Rich organic velvety mottling
      const mottle = (nLo - 0.5) * 13 + (nMid - 0.5) * 8 + (nHi - 0.5) * 5.5;
      r = Math.max(126, Math.min(252, r + mottle));
      g = Math.max(108, Math.min(246, g + mottle * 0.88));
      b = Math.max(128, Math.min(250, b + mottle * 0.94));

      // Bump: substantial thick petal body + crisp vascular striations + lush velvet papillae
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.1;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.25) * 0.28 +
          (nMid - 0.5) * 0.12 +
          (nHi - 0.5) * 0.28 +
          finePile
      );

      // Roughness: rich plush suede-velvet pile (0.84..0.96) matching real Gräfin Diana's matte-velvet petals!
      const velvetBody = Math.sin(clamp01(v * 0.92) * Math.PI);
      const rough = clamp01(
        0.84 +
          velvetBody * 0.085 +
          combinedVein * 0.02 +
          velvetRim * 0.018 +
          (nHi - 0.5) * 0.036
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
 * Generates iconic Kordes ADR glossy, thick, deep dark emerald-green foliage textures
 * for 'Gräfin Diana' (グレーフィン ディアナ):
 * - Deep, leathery dark green leaf blades with crisp pinnate venation
 * - Authentic wine-bronze / burgundy anthocyanin flush along serrated margins and midrib
 * - High-gloss waxy cuticle (roughness 0.22..0.44) typical of Kordes' most disease-resistant roses!
 */
export function createGrafinDianaLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 201211);
  const noiseMid = createValueNoise(40, 201212);
  const noiseHi = createValueNoise(100, 201213);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 42, v * 42);

      // Strong glossy midrib
      const midribWidth = lerp(0.023, 0.0054, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Pinnate lateral veins arching toward serrated margin
      const veinFreq = 11.2;
      const curveOffset = Math.pow(absDu * 2.0, 1.26) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.013) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 16);
      const latFade = clamp01(absDu * 9.5) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 24 + v * 18 + nMid * 1.3) * Math.PI)), 10) * 0.14 +
        Math.pow(Math.abs(Math.sin((u * 20 - v * 26 + nMid * 1.2) * Math.PI)), 10) * 0.12;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.72);

      // Deep, rich Kordes ADR glossy dark green foliage
      const marginProximity = clamp01((absDu - 0.32) / 0.18);
      const baseGrad = lerp(0.82, 1.05, clamp01(v * 0.78 + 0.14));
      const sunMottle = clamp01(nLo * 0.58 + v * 0.25 - 0.14);

      let r = (20 + nLo * 8 + nMid * 4 + sunMottle * 4.5) * baseGrad;
      let g = (54 + nLo * 14 + nMid * 6 + sunMottle * 6.5) * baseGrad;
      let b = (22 + nLo * 5.5 + nMid * 2.8 + sunMottle * 2.0) * baseGrad;

      // Subtle olive-bronze venation
      r = lerp(r, 72, totalVein * 0.46);
      g = lerp(g, 98, totalVein * 0.44);
      b = lerp(b, 40, totalVein * 0.34);

      // Signature Gräfin Diana reddish-burgundy anthocyanin edge & tip flush!
      const tipFlush = smoothstep(0.74, 1.0, v) * 0.36;
      const edgeTint = clamp01(Math.pow(marginProximity, 1.75) * (0.58 + 0.42 * nMid) + tipFlush);
      r = lerp(r, 106, edgeTint * 0.48);
      g = lerp(g, 34, edgeTint * 0.34);
      b = lerp(b, 46, edgeTint * 0.3);

      r = Math.max(6, Math.min(168, r - net * 5.0));
      g = Math.max(14, Math.min(186, g - net * 7.0));
      b = Math.max(8, Math.min(132, b - net * 4.0));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.14;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.32 -
          midrib * 0.36 -
          net * 0.22 +
          (nHi - 0.5) * 0.065
      );

      // Glossy Kordes ADR照り葉 cuticle (roughness 0.22..0.44)
      const rough = clamp01(
        0.24 +
          totalVein * 0.16 +
          net * 0.06 +
          (nMid - 0.5) * 0.055 +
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
 * Generates dark-green sepals deeply blushed with wine-burgundy along tips & margins for Gräfin Diana.
 */
export function createGrafinDianaSepalTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 201221);
  const noiseHi = createValueNoise(64, 201222);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2;

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 48, v * 48);

      const tipBlush = smoothstep(0.5, 1.0, v);
      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.15, 2)) * 0.24;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;

      let r = lerp(52, 76, v * 0.55 + ridge) + (nLo - 0.5) * 12 + striae * 5;
      let g = lerp(94, 118, v * 0.45 + ridge) + (nLo - 0.5) * 14 + striae * 6;
      let b = lerp(38, 48, v * 0.45) + (nLo - 0.5) * 8;

      // Rich burgundy-wine anthocyanin flush on sepal tips & serrated flanks
      const edgeWine = smoothstep(0.66, 0.95, du) * smoothstep(0.14, 0.7, v);
      const wineMask = clamp01(tipBlush * 0.64 + edgeWine * 0.48);
      r = lerp(r, 116, wineMask);
      g = lerp(g, 38, wineMask * 0.74);
      b = lerp(b, 62, wineMask * 0.58);

      const fuzzEdge = clamp01((du - 0.89 + (nHi - 0.5) * 0.1) / 0.11);
      const fuzzMask = fuzzEdge * (1 - tipBlush * 0.9) * smoothstep(0.0, 0.1, v);
      r = lerp(r, 206, fuzzMask * 0.5);
      g = lerp(g, 204, fuzzMask * 0.5);
      b = lerp(b, 198, fuzzMask * 0.48);

      const bump = clamp01(
        0.46 + striae * 0.1 + ridge * 0.18 + fuzzMask * 0.22 + (nHi - 0.5) * 0.15
      );
      const rough = clamp01(0.66 + fuzzMask * 0.16 + (1 - striae) * 0.06 + (nHi - 0.5) * 0.06);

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
