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

export interface EnchantedPeacePetalOptions {
  /** 0 = inner golden-apricot high center with crisp pink rim, 1 = outer flared petal with wide painterly pink blush */
  whorlFactor: number;
  seedOffset?: number;
}

/**
 * Generates silky airbrushed watercolor tri-color picotee textures for
 * Meilland 'Enchanted Peace' (エンチャンテッド ピース):
 * - Sunny buttercup-yellow throat & claw (v = 0..0.34)
 * - Luminous warm vanilla-gold / golden-apricot belly (v = 0.30..0.72)
 * - Soft peach-salmon transition into vivid coral-rose / raspberry-pink picotee margin
 *   with ultra-fine, delicate radial vascular translucency (never harsh stripes!).
 */
export function createEnchantedPeacePetalTextures(
  anisotropy = 8,
  opts: EnchantedPeacePetalOptions = { whorlFactor: 0.5 }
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

  const noiseLo = createValueNoise(12, 5101 + seedOff);
  const noiseMid = createValueNoise(36, 5202 + seedOff);
  const noiseHi = createValueNoise(128, 5303 + seedOff);
  const rng = mulberry32(5404 + seedOff);

  // Ultra-fine straight-fanning vascular hairlines (delicate natural rose veining)
  const veinCount = 52;
  const veins: { angle: number; width: number; strength: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.38 + (rng() - 0.5) * 0.018,
      width: 0.004 + rng() * 0.0045,
      strength: 0.24 + (1 - Math.abs(frac) * 1.1) * 0.42 + rng() * 0.14,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.18;
      const angle = Math.atan2(du, oy);

      // Soft multi-scale watercolor cloud noise
      const nLo = noiseLo(u * 4.5, v * 4.5);
      const nMid = noiseMid(u * 14, v * 14);
      const nHi = noiseHi(u * 68, v * 68);
      const fineGrain = (rng() - 0.5) * 0.04;

      // Delicate straight-fanning vascular veins (subtle gentle warp only)
      let veinSignal = 0;
      const warp = (nLo - 0.5) * 0.016 * clamp01(v * 1.2);
      const aWarped = angle + warp;

      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const d = Math.abs(aWarped - vein.angle);
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.72));
          veinSignal += g * vein.strength;
        }
      }

      const microStriae = Math.sin(aWarped * 210 + nMid * 1.6) * 0.5 + 0.5;
      const veinMask =
        Math.pow(clamp01(v * 1.5), 0.7) * (1 - 0.38 * Math.pow(clamp01((v - 0.82) / 0.18), 1.4));
      const combinedVein = clamp01((veinSignal * 0.34 + microStriae * 0.08) * veinMask);

      // === Silky Airbrushed Enchanted Peace Tri-Color Gradient (Photos 1, 2, 3) ===
      // 1) Rich sunny buttercup-yellow throat -> warm luminous vanilla-gold / apricot belly
      const throatYellow = Math.exp(-Math.pow(v / lerp(0.5, 0.38, wf), 1.6));
      const innerApricot =
        (1 - wf) * smoothstep(0.12, 0.58, v) * (1 - smoothstep(0.68, 0.94, v));

      // Warm buttercream-gold belly (warm peach-ivory, NEVER cool greenish-cream!)
      let r = lerp(252, 250, v);
      let g = lerp(218, 226, smoothstep(0.14, 0.62, v));
      let b = lerp(102, 162, smoothstep(0.12, 0.64, v));

      // Pure sunny lemon-buttercup yellow in the lower throat & claw (Photo 2!)
      r = lerp(r, 252, throatYellow * 0.88);
      g = lerp(g, 208, throatYellow * 0.88);
      b = lerp(b, 58, throatYellow * 0.9);

      // Rich glowing warm golden-apricot / mango-peach inside inner spiral cone (Photo 1!)
      r = lerp(r, 252, innerApricot * 0.72);
      g = lerp(g, 178, innerApricot * 0.72);
      b = lerp(b, 92, innerApricot * 0.74);

      // 2) Smooth airbrushed picotee distance hugging top & upper side margins
      const sideEdge = absDu * 2.0;
      const upperSideMask = smoothstep(0.26, 0.74, v);
      // Smooth max (soft blend) so corner transition is completely seamless
      const sideTerm = sideEdge * lerp(0.8, 0.94, upperSideMask) * upperSideMask;
      const edgeCoord = Math.max(v, sideTerm);

      // Gentle soft watercolor mottling + ultra-subtle hairline vein bleed (NO zebra stripes!)
      const softCloud = (nLo - 0.5) * 0.09 + (nMid - 0.5) * 0.045 + (nHi - 0.5) * 0.025;
      const gentleVeinBleed = combinedVein * lerp(0.025, 0.055, wf) * smoothstep(0.4, 0.92, v);
      const smoothEdge = clamp01(edgeCoord + softCloud + gentleVeinBleed);

      // Crisp yellow-cream center on inner/mid petals; wider dreamy coral-pink wash on outer petals
      const peachStart = lerp(0.66, 0.44, wf);
      const pinkStart = lerp(0.76, 0.56, wf);
      const deepRimStart = lerp(0.89, 0.78, wf);

      const peachBand = smoothstep(peachStart, pinkStart + 0.14, smoothEdge);
      const pinkBand = smoothstep(pinkStart, 0.97, smoothEdge);
      const deepRim = smoothstep(deepRimStart, 1.0, smoothEdge);

      // Soft coral-raspberry blush intensified gracefully near the tip
      const tipKiss =
        smoothstep(0.72, 0.98, v) * Math.exp(-(du * du) / 0.18) * lerp(0.28, 0.55, wf);

      // Warm salmon-apricot bridge between yellow and rose-pink
      r = lerp(r, 250, peachBand * 0.68);
      g = lerp(g, 166, peachBand * 0.68);
      b = lerp(b, 126, peachBand * 0.68);

      // Luminous coral-rose pink picotee (Photos 1, 2, 3!)
      const totalPink = clamp01(pinkBand * 0.9 + tipKiss * 0.42);
      r = lerp(r, 240, totalPink);
      g = lerp(g, 92, totalPink);
      b = lerp(b, 134, totalPink);

      // Rich cerise-raspberry kiss right along the rolled outer lip
      const totalDeep = clamp01(deepRim * 0.72 + tipKiss * 0.36);
      r = lerp(r, 226, totalDeep);
      g = lerp(g, 52, totalDeep);
      b = lerp(b, 108, totalDeep);

      // Ultra-subtle translucent hairline veining (soft pinker veins in pink zone, faint cream in yellow)
      const subtleVein = combinedVein * 0.065;
      r = lerp(r, r * 0.97, subtleVein);
      g = lerp(g, g * lerp(0.95, 0.84, totalPink), subtleVein);
      b = lerp(b, b * lerp(0.93, 0.91, totalPink), subtleVein);

      // Fine misty epidermal grain
      const mottle = (nLo - 0.5) * 4.5 + (nMid - 0.5) * 3.0 + (nHi - 0.5) * 2.5;
      r = Math.max(150, Math.min(252, r + mottle));
      g = Math.max(36, Math.min(242, g + mottle * 0.85));
      b = Math.max(30, Math.min(220, b + mottle * 0.85));

      // Smooth waxy-satin bump with fine delicate branching vein impression (Photo 2!)
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.07;
      const bump = clamp01(
        0.5 +
          pillow +
          (combinedVein - 0.24) * 0.22 +
          (nMid - 0.5) * 0.08 +
          (nHi - 0.5) * 0.12 +
          fineGrain
      );

      // Silky-satin hybrid-tea roughness (0.50..0.66)
      const rough = clamp01(
        0.54 +
          (1 - totalPink) * 0.04 +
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
 * Generates Meilland glossy deep dark-green hybrid-tea foliage textures
 * with subtle reddish-mahogany bronze margin blush (seen in Photo 1 & 2!).
 */
export function createEnchantedPeaceLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 5505);
  const noiseMid = createValueNoise(40, 5606);
  const noiseHi = createValueNoise(100, 5707);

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

      const veinFreq = 11.5;
      const curveOffset = Math.pow(absDu * 2.0, 1.32) * 0.24;
      const phase = (v - curveOffset + (nMid - 0.5) * 0.015) * veinFreq * Math.PI * 2;
      const latWave = Math.pow(Math.max(0, Math.cos(phase)), 18);
      const latFade = clamp01(absDu * 10) * clamp01(v * 6) * clamp01((1 - v) * 4.5);
      const lateralVein = latWave * latFade;

      const net =
        Math.pow(Math.abs(Math.sin((u * 26 + v * 18 + nMid * 1.4) * Math.PI)), 10) * 0.14 +
        Math.pow(Math.abs(Math.sin((u * 22 - v * 28 + nMid * 1.2) * Math.PI)), 10) * 0.12;

      const totalVein = clamp01(midrib * 0.95 + lateralVein * 0.72);

      const marginProximity = clamp01((absDu - 0.32) / 0.18);
      const baseGrad = lerp(0.85, 1.08, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.66 + v * 0.32 - 0.16);
      let r = (36 + nLo * 12 + nMid * 5 + sunMottle * 7) * baseGrad;
      let g = (64 + nLo * 17 + nMid * 7 + sunMottle * 8) * baseGrad;
      let b = (22 + nLo * 6 + nMid * 3 + sunMottle * 1) * baseGrad;

      r = lerp(r, 90, totalVein * 0.5);
      g = lerp(g, 118, totalVein * 0.46);
      b = lerp(b, 46, totalVein * 0.38);

      const bronzeEdge = Math.pow(marginProximity, 1.8) * (0.55 + 0.45 * nMid);
      r = lerp(r, 112, bronzeEdge * 0.34);
      g = lerp(g, 64, bronzeEdge * 0.26);
      b = lerp(b, 42, bronzeEdge * 0.22);

      r = Math.max(12, Math.min(188, r - net * 5));
      g = Math.max(22, Math.min(202, g - net * 6));
      b = Math.max(10, Math.min(135, b - net * 4));

      const cushion = Math.sin(clamp01(Math.cos(phase * 0.5)) * Math.PI) * 0.16;
      const bump = clamp01(
        0.58 +
          cushion -
          lateralVein * 0.36 -
          midrib * 0.4 -
          net * 0.24 +
          (nHi - 0.5) * 0.08
      );

      // Healthy natural HT satin cuticle (0.50..0.78), softly diffused under rim light
      const rough = clamp01(
        0.54 +
          totalVein * 0.18 +
          net * 0.08 +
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
