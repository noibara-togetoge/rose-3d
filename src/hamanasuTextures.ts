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
 * Generates vivid crimson-magenta / rose-purple crepe-silk petal textures for
 * Rosa rugosa (ハマナス / 浜茄子):
 * - Rich luminous magenta-rose blade (紅紫色) with a delicate pale creamy-blush
 *   basal claw where the 5 broad petals meet the abundant golden stamen crown.
 * - Characteristic fine crepe-paper longitudinal crinkles (ちりめん状の繊細な縦ジワ)
 *   and translucent radiating veins sculpted in both albedo and bump maps.
 */
export function createHamanasuPetalTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(16, 61011);
  const noiseMid = createValueNoise(48, 61012);
  const noiseHi = createValueNoise(144, 61013);
  const rng = mulberry32(61014);

  const veinCount = 44;
  const veins: { angle: number; width: number; strength: number; wavePhase: number }[] = [];
  for (let i = 0; i < veinCount; i++) {
    const frac = i / (veinCount - 1) - 0.5;
    veins.push({
      angle: frac * 1.56 + (rng() - 0.5) * 0.022,
      width: 0.0055 + rng() * 0.0075,
      strength: 0.28 + (1 - Math.abs(frac) * 1.05) * 0.54 + rng() * 0.16,
      wavePhase: rng() * Math.PI * 2,
    });
  }

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const oy = v + 0.13;
      const dist = Math.sqrt(du * du + oy * oy);
      const angle = Math.atan2(du, oy);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 76, v * 76);
      const fineGrain = (rng() - 0.5) * 0.055;

      const warp = (nMid - 0.5) * 0.032 * clamp01(v * 1.35);
      const aWarped = angle + warp;

      let veinSignal = 0;
      for (let i = 0; i < veinCount; i++) {
        const vein = veins[i];
        const wob = Math.sin(dist * 14 + vein.wavePhase) * 0.0042;
        const d = Math.abs(aWarped - (vein.angle + wob));
        if (d < vein.width * 2.2) {
          const g = Math.exp(-(d * d) / (vein.width * vein.width * 0.65));
          veinSignal += g * vein.strength;
        }
      }

      // Signature Rosa rugosa crepe-silk crinkles (radiating pleated micro-wrinkles!)
      const crepeMacro =
        Math.sin(aWarped * 34 + nLo * 3.4 + dist * 6.5) * 0.5 +
        Math.sin(aWarped * 62 - nMid * 2.8 + dist * 10.0) * 0.32 +
        Math.sin(aWarped * 118 + nMid * 3.6) * 0.18;
      const crepeMask = clamp01((v - 0.1) / 0.42) * (0.62 + 0.38 * clamp01(v));
      const crepeSignal = crepeMacro * crepeMask;

      const striae = Math.sin(aWarped * 155 + nMid * 2.5) * 0.5 + 0.5;
      const fineStriae = Math.sin(aWarped * 310 + nHi * 3.0) * 0.5 + 0.5;

      const veinMask =
        Math.pow(clamp01(v * 1.45), 0.72) *
        (1 - 0.35 * Math.pow(clamp01((v - 0.78) / 0.22), 1.4));
      const combinedVein = clamp01(
        (veinSignal * 0.38 + striae * 0.12 + fineStriae * 0.06) * veinMask
      );

      // Authentic Rosa rugosa vivid crimson-magenta / rose-purple (紅紫色) palette:
      // Deep, rich rose-magenta with a cool violet-crimson undertone, luminous rose crests
      // along crepe pleats, and a soft pale blush-ivory wash right at the narrow basal claw.
      const clawWash = Math.exp(-Math.pow(v / 0.16, 1.9));
      const midRichness = Math.sin(clamp01(v) * Math.PI * 0.88);
      const rimGlow = Math.pow(clamp01(Math.max(v, absDu * 1.65)), 2.5);

      let r = lerp(182, 206, midRichness);
      let g = lerp(22, 36, clamp01(v * 0.88));
      let b = lerp(102, 134, clamp01(v * 0.84 + 0.12));

      // Deeper velvety magenta-crimson undertone near the lower-middle throat
      const lowerThroat = Math.exp(-Math.pow((v - 0.26) / 0.24, 2)) * (1 - absDu * 0.72);
      r = lerp(r, 158, lowerThroat * 0.4);
      g = lerp(g, 14, lowerThroat * 0.44);
      b = lerp(b, 92, lowerThroat * 0.34);

      // Subtle pale creamy-pink / ivory lightening right at the very base claw
      r = lerp(r, 238, clawWash * 0.56);
      g = lerp(g, 204, clawWash * 0.52);
      b = lerp(b, 208, clawWash * 0.46);

      // Delicate luminous rose-magenta highlight along thin notched upper margin
      r = lerp(r, 224, rimGlow * 0.26);
      g = lerp(g, 58, rimGlow * 0.24);
      b = lerp(b, 148, rimGlow * 0.26);

      // Slightly darker, richer rose-magenta radiating veins & crepe valley accents
      r -= combinedVein * 20.0;
      g -= combinedVein * 9.5;
      b -= combinedVein * 13.0;

      // Stronger silk-crepe ridge lightness / valley richness so crinkles read vividly
      r += crepeSignal * 13.5;
      g += crepeSignal * 7.5;
      b += crepeSignal * 11.5;

      const mottle = (nLo - 0.5) * 8.0 + (nMid - 0.5) * 5.0 + (nHi - 0.5) * 3.2;
      r = Math.max(82, Math.min(246, r + mottle));
      g = Math.max(8, Math.min(220, g + mottle * 0.38));
      b = Math.max(54, Math.min(232, b + mottle * 0.68));

      // Pronounced silky crepe-paper wrinkle relief + radiating veins in bump map
      const pillow = Math.sin(clamp01(v) * Math.PI) * 0.05;
      const bump = clamp01(
        0.5 +
          pillow +
          crepeSignal * 0.25 +
          (combinedVein - 0.24) * 0.26 +
          (nMid - 0.5) * 0.1 +
          (nHi - 0.5) * 0.16 +
          fineGrain
      );

      // Silky crepe matte-satin roughness (0.58..0.78): catches soft highlights across pleats!
      const rough = clamp01(
        0.64 +
          (1 - rimGlow) * 0.05 -
          crepeSignal * 0.045 +
          combinedVein * 0.05 +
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
 * Generates unmistakable deeply-wrinkled glossy foliage textures for Rosa rugosa (ハマナス):
 * - "rugosa" literally means "wrinkled": thick, leathery, intensely glossy rich green
 *   leaflets crisscrossed by deeply sunken pinnate lateral veins & reticulate tertiary veins,
 *   puffing every inter-vein cell into a plump glossy quilted cushion (ちりめんじわ)!
 * - Glossy specular contrast: puffed lamina pillows are waxy-glossy (roughness 0.24..0.38)
 *   while deeply recessed vein channels are much rougher (0.68..0.84) so highlights sparkle
 *   across the quilted leaf surface just like real coastal Hamanasu leaves!
 */
export function createHamanasuLeafTextures(anisotropy = 8): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(14, 61021);
  const noiseMid = createValueNoise(42, 61022);
  const noiseHi = createValueNoise(112, 61023);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = u - 0.5;
      const absDu = Math.abs(du);

      const nLo = noiseLo(u * 6, v * 6);
      const nMid = noiseMid(u * 18, v * 18);
      const nHi = noiseHi(u * 48, v * 48);

      // Deeply impressed central midrib
      const midribWidth = lerp(0.028, 0.009, clamp01(v));
      const midrib = Math.exp(-(du * du) / (midribWidth * midribWidth));

      // Strong, deeply sunken pinnate lateral veins curving toward the crenate-serrate margin
      const veinFreq = 10.6;
      const curveOffset = Math.pow(absDu * 2.0, 1.24) * 0.25;
      const phaseRaw = (v - curveOffset + (nMid - 0.5) * 0.016) * veinFreq * Math.PI * 2;
      const cosPhase = Math.cos(phaseRaw);
      const latGroove = Math.pow(Math.max(0, cosPhase), 10);
      const latFade = clamp01(absDu * 12) * clamp01(v * 7) * clamp01((1 - v) * 5.0);
      const lateralVein = latGroove * latFade;

      // Cross-veins & reticulate tertiary venation dividing each inter-vein strip into
      // plump quilted bullate pillows (網目状に深く沈む細脈とぷっくりした脈間!)
      const crossPhase1 = (u * 26 + v * 16 + (nMid - 0.5) * 1.1) * Math.PI;
      const crossPhase2 = (u * 22 - v * 28 + (nMid - 0.5) * 1.1) * Math.PI;
      const tert1 = Math.pow(Math.max(0, Math.cos(crossPhase1)), 12);
      const tert2 = Math.pow(Math.max(0, Math.cos(crossPhase2)), 12);
      const reticulateVein = clamp01((tert1 * 0.65 + tert2 * 0.58) * (0.45 + 0.55 * latFade));

      const totalVein = clamp01(midrib * 0.98 + lateralVein * 0.88 + reticulateVein * 0.44);

      // Plump bullate pillow height between lateral & tertiary veins
      const latPillow = Math.pow(Math.max(0, -cosPhase * 0.5 + 0.5), 0.72) * latFade;
      const cellPillow =
        (1 - tert1 * 0.72) * (1 - tert2 * 0.68) * (0.35 + 0.65 * latPillow);

      // Rich vibrant coastal deep-grass green (vivid & healthy, neither muddy dark nor pale matte)
      const baseGrad = lerp(0.84, 1.08, clamp01(v * 0.76 + 0.16));
      const sunMottle = clamp01(nLo * 0.62 + v * 0.34 - 0.12);

      let r = (32 + nLo * 12 + nMid * 6 + sunMottle * 9) * baseGrad;
      let g = (76 + nLo * 20 + nMid * 9 + sunMottle * 12) * baseGrad;
      let b = (20 + nLo * 6 + nMid * 3) * baseGrad;

      // Subtle lighter bright-green sheen on the puffed quilted pillow tops
      r += cellPillow * 7.5;
      g += cellPillow * 13.0;
      b += cellPillow * 3.5;

      // Crisp pale yellow-green midrib & deeply sunken shadowed vein channels
      const midribBright = midrib * 0.68;
      r = lerp(r, 114, midribBright);
      g = lerp(g, 144, midribBright);
      b = lerp(b, 48, midribBright);

      // Deeply incised lateral & tertiary veins read slightly shaded + crisp chartreuse-green edge
      const grooveShade = clamp01(lateralVein * 0.72 + reticulateVein * 0.48);
      r = lerp(r, 56, grooveShade * 0.42);
      g = lerp(g, 92, grooveShade * 0.36);
      b = lerp(b, 26, grooveShade * 0.35);

      r = Math.max(12, Math.min(182, r));
      g = Math.max(28, Math.min(208, g));
      b = Math.max(8, Math.min(120, b));

      // Strong high-relief rugose/quilted bump map!
      const bump = clamp01(
        0.52 +
          cellPillow * 0.34 -
          midrib * 0.48 -
          lateralVein * 0.44 -
          reticulateVein * 0.28 +
          (nHi - 0.5) * 0.06
      );

      // Waxy glossy leaf cuticle on puffed pillows (0.24..0.38), rougher in sunken vein grooves (0.72..0.86)
      const rough = clamp01(
        0.3 +
          (1 - cellPillow) * 0.09 +
          totalVein * 0.46 +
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
 * Generates velvety pubescent pale-olive sepal textures for Rosa rugosa (ハマナス):
 * - Characteristic long entire lanceolate sepals with subtly dilated leafy tips
 *   and soft grayish-white fine pubescence along the blade & margins.
 */
export function createHamanasuSepalTextures(anisotropy = 4): ProceduralTextureSet {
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

  const noiseLo = createValueNoise(12, 61031);
  const noiseHi = createValueNoise(64, 61032);

  for (let py = 0; py < size; py++) {
    const v = 1 - py / (size - 1);
    for (let px = 0; px < size; px++) {
      const u = px / (size - 1);
      const du = Math.abs(u - 0.5) * 2;

      const nLo = noiseLo(u * 8, v * 8);
      const nHi = noiseHi(u * 52, v * 52);

      const ridge = Math.exp(-Math.pow((u - 0.5) / 0.14, 2)) * 0.25;
      const striae = Math.sin(u * Math.PI * 16 + nLo * 1.4) * 0.5 + 0.5;
      const leafyTip = clamp01((v - 0.58) / 0.42);

      // Fresh sage-olive base transitioning to richer leafy green on the elongated foliaceous tip
      let r = lerp(88, 66, leafyTip) + ridge * 10 + (nLo - 0.5) * 14 + striae * 5;
      let g = lerp(124, 118, leafyTip) + ridge * 12 + (nLo - 0.5) * 16 + striae * 6;
      let b = lerp(58, 36, leafyTip) + (nLo - 0.5) * 10;

      // Soft pale silvery-downy pubescence across the margins and lower calyx tube
      const fuzzEdge = clamp01((du - 0.72 + (nHi - 0.5) * 0.14) / 0.28);
      const baseDown = Math.exp(-Math.pow(v / 0.26, 1.5)) * 0.35;
      const fuzzMask = clamp01(fuzzEdge * 0.72 + baseDown);
      r = lerp(r, 198, fuzzMask * 0.48);
      g = lerp(g, 208, fuzzMask * 0.48);
      b = lerp(b, 184, fuzzMask * 0.44);

      const bump = clamp01(
        0.48 + striae * 0.1 + ridge * 0.16 + fuzzMask * 0.22 + (nHi - 0.5) * 0.2
      );
      const rough = clamp01(0.74 + fuzzMask * 0.2 + (nHi - 0.5) * 0.08);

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
