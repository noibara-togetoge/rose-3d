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
 * Generates Weeks Roses / Tom Carruth 'Ebb Tide' (エブタイド / WEKsmopur) petal textures:
 * - Clean luminous neutral-lavender-plum base (196..238) so dynamic vertex colors can drive
 *   the full authentic botanical color evolution without muddying:
 *     smoky near-black eggplant bud -> rich velvety smoky royal plum cup-rosette
 *     -> bluing dusk-violet / antique slate-plum mature full bloom!
 * - Subtle creamy-ivory / pale-lavender basal claw fleck (characteristic of Ebb Tide's deep center)
 * - Rich velvety epidermal papillae (micro-pile bump & high velvet roughness 0.86..0.97)
 *   plus fanning vascular veins that subtly darken in the ruffled pleats.
 */
export function createEbbTidePetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 200601);
  const noiseMid = createValueNoise(48, 200602);
  const noiseHi = createValueNoise(144, 200603);
  const rng = mulberry32(200604);

  // Fanning vascular veins radiating gracefully from the petal claw
  const veinCount = 44;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.38 + (rng() - 0.5) * 0.02,
      width: 0.0064 + rng() * 0.0086,
      strength: 0.3 + (1 - Math.abs(frac) * 1.12) * 0.48 + rng() * 0.16,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.16;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 20, v * 20);
      const nHi = noiseHi(u * 80, v * 80);
      const finePile = (rng() - 0.5) * 0.13;

      let veinSignal = 0;
      const warp = (nMid - 0.5) * 0.022 * clamp01(v * 1.32);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 13.5 + vein.wavePhase) * 0.0034;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.25) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.64));
          veinSignal += g * vein.strength;
        }
      }

      // Fine velvety pleats running along the ruffled petal blade
      const striae = Math.sin(aWarped * 162 + nMid * 2.8) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 316 + nHi * 3.2) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.48), 0.72) * (1 - 0.42 * Math.pow(clamp01((v - 0.8) / 0.2), 1.35));
      const combinedVein = clamp01(
        (veinSignal * 0.34 + striae * 0.12 + fineStriae * 0.06) * veinMask
      );

      // Luminous neutral-plum modulation canvas (vertex colors provide the exact smoky plum hues)
      const vLift = smoothstep(0.04, 0.55, v);
      let r = lerp(206, 232, vLift);
      let g = lerp(196, 224, vLift);
      let b = lerp(212, 238, vLift);

      // Subtle smoky-velvet darkening along the extreme ruffled margin (deepens Ebb Tide's smoky edge)
      const topRim = smoothstep(0.84, 0.995, v);
      const sideRim = smoothstep(0.36, 0.5, absDu) * smoothstep(0.3, 0.76, v);
      const smokyRim = clamp01(Math.max(topRim * 0.85, sideRim * 0.58) * (0.78 + 0.22 * nMid));
      r = lerp(r, 174, smokyRim * 0.52);
      g = lerp(g, 158, smokyRim * 0.58);
      b = lerp(b, 192, smokyRim * 0.38);

      // Authentic pale creamy-silver claw streaks right at the petal base
      const clawMask = Math.exp(-(du * du) / 0.022 - (v * v) / 0.011) * (0.72 + 0.28 * nMid);
      const clawStreaks =
        Math.exp(-(du * du) / 0.055) *
        Math.exp(-Math.pow(v / 0.16, 1.75)) *
        Math.pow(striae, 2.2) *
        0.36;
      const basalFleck = clamp01(clawMask * 0.65 + clawStreaks);
      r = lerp(r, 248, basalFleck * 0.52);
      g = lerp(g, 244, basalFleck * 0.55);
      b = lerp(b, 242, basalFleck * 0.46);

      // Subtle darker velvety vascular vein furrows (distinct smoky plum texture!)
      const veinDark = combinedVein * 0.15;
      r *= 1 - veinDark;
      g *= 1 - veinDark * 1.12;
      b *= 1 - veinDark * 0.86;

      // Rich organic velvet mottling
      const mottle = (nLo - 0.5) * 14 + (nMid - 0.5) * 9 + (nHi - 0.5) * 6;
      r = Math.max(132, Math.min(252, r + mottle));
      g = Math.max(118, Math.min(248, g + mottle * 0.92));
      b = Math.max(144, Math.min(254, b + mottle * 0.96));

      // Bump: plush velvet cushions + delicate fanning veins + dense epidermal papillae
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.09;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.26) * 0.28 +
          (nMid - 0.5) * 0.13 +
          (nHi - 0.5) * 0.3 +
          finePile
      );

      // Roughness: lush smoky velvet pile (0.86..0.97) with slightly silkier ruffled rim crests
      const velvetBody = Math.sin(clamp01(v * 0.92) * Math.PI);
      const rough = clamp01(
        0.86 +
          velvetBody * 0.075 +
          combinedVein * 0.022 +
          smokyRim * 0.018 +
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
 * Generates healthy, semi-glossy dark-to-medium green foliage textures for Weeks Roses 'Ebb Tide':
 * - Rich deep emerald-forest green with crisp pinnate venation and subtle plum-wine edge flush
 * - Semi-glossy waxy cuticle (roughness 0.34..0.56) that contrasts vividly against the smoky
 *   velvet-matte plum-purple flowers!
 */
export function createEbbTideLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 200611);
  const noiseMid = createValueNoise(40, 200612);
  const noiseHi = createValueNoise(100, 200613);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 16, v * 16);
      const nHi = noiseHi(u * 42, v * 42);

      // Crisp midrib
      const midribWidth = lerp(0.022, 0.0052, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Pinnate lateral veins arching neatly toward serrated teeth
      const veinFreq = 11.4;
      const curveOffset = Math.pow(absDu * 2.0, 1.28) * 0.23;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.014) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 16);
      const latFade = clamp01(absDu * 9.5) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 25 + v * 19 + nMid * 1.3) * Math.PI)), 10) * 0.15 +
        Math.pow(Math.abs(Math.sin((u * 21 - v * 27 + nMid * 1.2) * Math.PI)), 10) * 0.13;

      const totalVein = clamp01(midrib * 0.94 + lateralVein * 0.72);

      // Healthy, deep medium-dark green foliage with clean semi-glossy vitality
      const marginProximity = clamp01((absDu - 0.35) / 0.15);
      const baseGrad = lerp(0.84, 1.06, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.6 + v * 0.26 - 0.14);

      let r = (24 + nLo * 9 + nMid * 4.5 + sunMottle * 5.0) * baseGrad;
      let g = (62 + nLo * 16 + nMid * 6.5 + sunMottle * 7.0) * baseGrad;
      let b = (26 + nLo * 6.5 + nMid * 3.0 + sunMottle * 2.0) * baseGrad;

      // Fresh olive-green veins
      r = lerp(r, 74, totalVein * 0.5);
      g = lerp(g, 112, totalVein * 0.48);
      b = lerp(b, 46, totalVein * 0.38);

      // Subtle plum-burgundy anthocyanin margin whisper matching purple-rose genetics
      const edgeTint = Math.pow(marginProximity, 1.9) * (0.55 + 0.45 * nMid);
      r = lerp(r, 94, edgeTint * 0.36);
      g = lerp(g, 38, edgeTint * 0.28);
      b = lerp(b, 56, edgeTint * 0.26);

      r = Math.max(8, Math.min(168, r - net * 5.5));
      g = Math.max(16, Math.min(192, g - net * 7.5));
      b = Math.max(10, Math.min(138, b - net * 4.5));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.15;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.34 -
          midrib * 0.38 -
          net * 0.24 +
          (nHi - 0.5) * 0.075
      );

      // Semi-glossy healthy foliage roughness (0.34..0.58)
      const rough = clamp01(
        0.37 +
          totalVein * 0.16 +
          net * 0.08 +
          (nMid - 0.5) * 0.07 +
          (nHi - 0.5) * 0.05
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
 * Generates deep-green sepals kissed with smoky plum-wine along their tips & margins for Ebb Tide.
 */
export function createEbbTideSepalTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 200621);
  const noiseHi = createValueNoise(64, 200622);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2;

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 48, v * 48);

      const tipBlush = smoothstep(0.56, 1.0, v);
      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.15, 2)) * 0.24;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;

      let r = lerp(56, 80, v * 0.55 + ridge) + (nLo - 0.5) * 12 + striae * 5;
      let g = lerp(102, 126, v * 0.45 + ridge) + (nLo - 0.5) * 14 + striae * 6;
      let b = lerp(42, 52, v * 0.45) + (nLo - 0.5) * 8;

      // Smoky plum-burgundy blush on sepal tips & margins
      const edgePlum = smoothstep(0.7, 0.96, du) * smoothstep(0.16, 0.72, v);
      const plumMask = clamp01(tipBlush * 0.56 + edgePlum * 0.42);
      r = lerp(r, 108, plumMask);
      g = lerp(g, 48, plumMask * 0.68);
      b = lerp(b, 78, plumMask * 0.56);

      // Delicate pale silky margin down near lower edge
      const fuzzEdge = clamp01((du - 0.88 + (nHi - 0.5) * 0.1) / 0.12);
      const fuzzMask = fuzzEdge * (1 - tipBlush * 0.9) * smoothstep(0.0, 0.1, v);
      r = lerp(r, 208, fuzzMask * 0.54);
      g = lerp(g, 212, fuzzMask * 0.54);
      b = lerp(b, 200, fuzzMask * 0.52);

      const bump = clamp01(
        0.46 + striae * 0.1 + ridge * 0.18 + fuzzMask * 0.24 + (nHi - 0.5) * 0.16
      );
      const rough = clamp01(0.72 + fuzzMask * 0.16 + (1 - striae) * 0.06 + (nHi - 0.5) * 0.06);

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
