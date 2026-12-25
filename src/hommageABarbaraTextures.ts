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
 * Generates Delbard 'Hommage à Barbara' (オマージュ・ア・バルバラ / DELchifrou) petal textures:
 * - u = 0..1 across petal width (0.5 = centerline)
 * - v = 0..1 from claw/base (0) to ruffled rim (1)
 *
 * Signature botanical traits:
 * - Intense theatrical blood-crimson / deep velvet-red face (richer and more saturated than Krabat)
 * - Subtle creamy-ivory/warm-gold micro-fleck right at the very claw base (visible when stamens open)
 * - Smoky blackened-cassis velvet rim hugging the extreme ruffled margin (amplified on the reverse
 *   face by our custom two-sided velvet shader!)
 * - Dense velvety epidermal papillae and firm fanning veins giving the petals their famous thick,
 *   heavy-velvet durability.
 */
export function createHommageABarbaraPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 200401);
  const noiseMid = createValueNoise(48, 200402);
  const noiseHi = createValueNoise(144, 200403);
  const rng = mulberry32(200404);

  // Fanning vascular veins radiating from the thick claw
  const veinCount = 42;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.32 + (rng() - 0.5) * 0.022,
      width: 0.0068 + rng() * 0.0095,
      strength: 0.34 + (1 - Math.abs(frac) * 1.15) * 0.48 + rng() * 0.18,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.15;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 22, v * 22);
      const nHi = noiseHi(u * 82, v * 82);
      const finePile = (rng() - 0.5) * 0.14;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.024 * clamp01(v * 1.35);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0038;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.3) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.62));
          veinSignal += g * vein.strength;
        }
      }

      // Fine velvety ribs following the ruffled pleats
      const striae = Math.sin(aWarped * 158 + nMid * 3.0) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 310 + nHi * 3.5) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) * (1 - 0.36 * Math.pow(clamp01((v - 0.78) / 0.22), 1.35));
      const combinedVein = clamp01((veinSignal * 0.34 + striae * 0.13 + fineStriae * 0.07) * veinMask);

      // Rich theatrical crimson-velvet color ramp:
      // Deep wine-crimson lower body -> glowing vivid blood-crimson mid-blade -> smoky blackened-burgundy ruffled edge!
      const tLowToMid = smoothstep(0.05, 0.44, v);
      const tMidToUpper = smoothstep(0.4, 0.86, v);

      let r = lerp(74, 152, tLowToMid);
      let g = lerp(4.0, 9.5, tLowToMid);
      let b = lerp(9.0, 17.5, tLowToMid);

      // Vivid velvety blood-red / deep ruby upper blade (clearly crimson, not washed orange-red!)
      r = lerp(r, 174, tMidToUpper * 0.72);
      g = lerp(g, 13.0, tMidToUpper * 0.62);
      b = lerp(b, 23.0, tMidToUpper * 0.65);

      // Signature smoky black-velvet rim along the extreme ruffled edge (v > 0.86 & outer side borders)
      const topRim = smoothstep(0.84, 0.995, v);
      const sideRim = smoothstep(0.36, 0.5, absDu) * smoothstep(0.28, 0.72, v);
      const smokyRim = clamp01(Math.max(topRim * 0.92, sideRim * 0.64) * (0.76 + 0.24 * nMid));
      r = lerp(r, 42, smokyRim * 0.68);
      g = lerp(g, 2.2, smokyRim * 0.76);
      b = lerp(b, 8.5, smokyRim * 0.62);

      // Subtle creamy-ivory / warm yellow-white marbling right at the basal claw (authentic Delchifrou trait)
      const clawMask =
        Math.exp(-(du * du) / 0.018 - (v * v) / 0.0085) * (0.7 + 0.3 * nMid);
      const clawStreaks =
        Math.exp(-(du * du) / 0.045) *
        Math.exp(-Math.pow(v / 0.14, 1.8)) *
        Math.pow(striae, 2.4) *
        0.34;
      const basalFleck = clamp01(clawMask * 0.62 + clawStreaks);
      r = lerp(r, 238, basalFleck * 0.58);
      g = lerp(g, 220, basalFleck * 0.54);
      b = lerp(b, 186, basalFleck * 0.48);

      // Velvet vein shading (slightly darker velvety furrows along veins)
      const veinDark = combinedVein * 0.17;
      r *= 1 - veinDark;
      g *= 1 - veinDark * 1.15;
      b *= 1 - veinDark * 0.92;

      // Rich organic crushed-velvet mottling
      const mottle = (nLo - 0.5) * 16 + (nMid - 0.5) * 10 + (nHi - 0.5) * 8;
      r = Math.max(14, Math.min(238, r + mottle));
      g = Math.max(1, Math.min(220, g + mottle * 0.08));
      b = Math.max(2, Math.min(188, b + mottle * 0.12));

      // Bump: thick leathery-velvet inter-vein cushions + firm veins + dense velvet papillae
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.1;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.28) * 0.3 +
          (nMid - 0.5) * 0.14 +
          (nHi - 0.5) * 0.34 +
          finePile
      );

      // Roughness: lush heavy cut-velvet matte pile (0.91..0.99)
      const velvetZone = Math.sin(clamp01(v * 0.92) * Math.PI);
      const rough = clamp01(
        0.91 +
          velvetZone * 0.065 +
          combinedVein * 0.02 +
          smokyRim * 0.025 +
          (nHi - 0.5) * 0.042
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
 * Generates thick, robust, deep-green semi-matte foliage textures for Delbard 'Hommage à Barbara':
 * - Rich dark forest green with crisp pinnate veins and subtle deep-wine anthocyanin margin blush
 * - Semi-matte leathery finish (distinct from mirror-glossy ADR leaves, showcasing the red blooms!)
 */
export function createHommageABarbaraLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 200411);
  const noiseMid = createValueNoise(40, 200412);
  const noiseHi = createValueNoise(100, 200413);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 42, v * 42);

      // Sturdy midrib
      const midribWidth = lerp(0.023, 0.0055, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Pinnate lateral veins curving crisply toward the serrated margin
      const veinFreq = 11.0;
      const curveOffset = Math.pow(absDu * 2.0, 1.3) * 0.23;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.014) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 16);
      const latFade = clamp01(absDu * 9.5) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 25 + v * 19 + nMid * 1.3) * Math.PI)), 10) * 0.16 +
        Math.pow(Math.abs(Math.sin((u * 21 - v * 27 + nMid * 1.2) * Math.PI)), 10) * 0.14;

      const totalVein = clamp01(midrib * 0.95 + lateralVein * 0.74);

      // Deep, rich Delbard dark-forest green with refined wine-bronze serrated rim
      const marginProximity = clamp01((absDu - 0.34) / 0.16);
      const baseGrad = lerp(0.84, 1.05, clamp01(v * 0.75 + 0.18));
      const sunMottle = clamp01(nLo * 0.62 + v * 0.28 - 0.16);

      let r = (25 + nLo * 9 + nMid * 4.5 + sunMottle * 4.5) * baseGrad;
      let g = (55 + nLo * 15 + nMid * 6.5 + sunMottle * 5.5) * baseGrad;
      let b = (24 + nLo * 6 + nMid * 3 + sunMottle * 1.5) * baseGrad;

      // Firm olive-emerald veins
      r = lerp(r, 68, totalVein * 0.52);
      g = lerp(g, 98, totalVein * 0.48);
      b = lerp(b, 42, totalVein * 0.38);

      // Subtle deep burgundy-bronze anthocyanin edge typical of deep red French roses
      const edgeTint = Math.pow(marginProximity, 1.8) * (0.58 + 0.42 * nMid);
      r = lerp(r, 98, edgeTint * 0.44);
      g = lerp(g, 38, edgeTint * 0.32);
      b = lerp(b, 34, edgeTint * 0.24);

      r = Math.max(8, Math.min(165, r - net * 6));
      g = Math.max(14, Math.min(180, g - net * 8));
      b = Math.max(8, Math.min(130, b - net * 5));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.16;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.26 +
          (nHi - 0.5) * 0.08
      );

      // Semi-matte thick foliage roughness (0.56..0.82)
      const rough = clamp01(
        0.58 +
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
 * Generates deep-green sepals with burgundy-crimson tips and delicate pale edges for Hommage à Barbara.
 */
export function createHommageABarbaraSepalTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 200421);
  const noiseHi = createValueNoise(64, 200422);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2;

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 48, v * 48);

      const tipBlush = smoothstep(0.58, 1.0, v);
      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.15, 2)) * 0.24;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;

      let r = lerp(58, 82, v * 0.55 + ridge) + (nLo - 0.5) * 12 + striae * 5;
      let g = lerp(100, 124, v * 0.45 + ridge) + (nLo - 0.5) * 15 + striae * 6;
      let b = lerp(38, 48, v * 0.45) + (nLo - 0.5) * 8;

      // Burgundy-reddish tint on the sepal tips & margins matching dark-red Delbard rose calyxes
      const edgeRed = smoothstep(0.7, 0.96, du) * smoothstep(0.15, 0.7, v);
      const wineMask = clamp01(tipBlush * 0.56 + edgeRed * 0.4);
      r = lerp(r, 118, wineMask);
      g = lerp(g, 48, wineMask * 0.65);
      b = lerp(b, 46, wineMask * 0.45);

      // Subtle pale down along extreme lower margin
      const fuzzEdge = clamp01((du - 0.88 + (nHi - 0.5) * 0.1) / 0.12);
      const fuzzMask = fuzzEdge * (1 - tipBlush * 0.9) * smoothstep(0.0, 0.1, v);
      r = lerp(r, 206, fuzzMask * 0.55);
      g = lerp(g, 212, fuzzMask * 0.55);
      b = lerp(b, 194, fuzzMask * 0.52);

      const bump = clamp01(0.46 + striae * 0.1 + ridge * 0.18 + fuzzMask * 0.24 + (nHi - 0.5) * 0.16);
      const rough = clamp01(0.74 + fuzzMask * 0.16 + (1 - striae) * 0.06 + (nHi - 0.5) * 0.06);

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
