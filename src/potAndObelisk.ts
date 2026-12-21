import * as THREE from 'three';

export type PotSizeKey = 'tenGo' | 'sixGo';

export interface PotDimensions {
  height: number;
  topHalf: number;
  botHalf: number;
  soilSurfaceY: number;
  cornerRadiusBot: number;
  cornerRadiusTop: number;
  collarHeight: number;
  collarOverhang: number;
  rimThickness: number;
  notchHalf: number;
  notchSlope: number;
  notchHeight: number;
  pebbleCount: number;
  pebbleScale: number;
  shadowRadius: number;
}

export const POT_DIMENSIONS: Record<PotSizeKey, PotDimensions> = {
  // 10号角深鉢 (バラの家: 上27cm / 下21cm / 高さ34cm, 1 unit = 10 cm)
  tenGo: {
    height: 3.4,
    topHalf: 1.35,
    botHalf: 1.05,
    soilSurfaceY: 3.12,
    cornerRadiusBot: 0.19,
    cornerRadiusTop: 0.232,
    collarHeight: 0.48,
    collarOverhang: 0.056,
    rimThickness: 0.058,
    notchHalf: 0.44,
    notchSlope: 0.07,
    notchHeight: 0.21,
    pebbleCount: 135,
    pebbleScale: 1.0,
    shadowRadius: 7.2,
  },
  // 6号角深鉢 (バラの家 プレミアローズセレクション: 上15.6cm / 下13.0cm / 高さ21.0cm)
  sixGo: {
    height: 2.1,
    topHalf: 0.78,
    botHalf: 0.65,
    soilSurfaceY: 1.9,
    cornerRadiusBot: 0.12,
    cornerRadiusTop: 0.145,
    collarHeight: 0.31,
    collarOverhang: 0.036,
    rimThickness: 0.04,
    notchHalf: 0.25,
    notchSlope: 0.045,
    notchHeight: 0.135,
    pebbleCount: 72,
    pebbleScale: 0.72,
    shadowRadius: 4.4,
  },
};

export const POT_HEIGHT = POT_DIMENSIONS.tenGo.height; // 34 cm (10号角深鉢 real height, 1 unit = 10 cm)
export const POT_TOP_HALF = POT_DIMENSIONS.tenGo.topHalf; // 27 cm outer top width
export const POT_BOT_HALF = POT_DIMENSIONS.tenGo.botHalf; // 21 cm outer bottom width
export const SOIL_SURFACE_Y = POT_DIMENSIONS.tenGo.soilSurfaceY; // ~2.8 cm below top rim

export const OBELISK_RADIUS = 0.94;
export const OBELISK_SHOULDER_Y = 13.5;
export const OBELISK_APEX_Y = 16.55;
export const OBELISK_FINIAL_TOP_Y = 17.45;

export interface PotAssembly {
  group: THREE.Group;
  dispose: () => void;
}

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

/**
 * Evaluates a point (x, z) and signed distance along the nearest flat face
 * on a rounded-square perimeter for parameter `u in [0, 1)`.
 */
function sampleRoundedSquare(
  u: number,
  halfSize: number,
  cornerRadius: number
): { x: number; z: number; faceCoord: number; onFlat: boolean } {
  const cr = Math.min(cornerRadius, halfSize * 0.45);
  const flatHalf = halfSize - cr;
  const flatLen = flatHalf * 2;
  const arcLen = (Math.PI * 0.5) * cr;
  const sideTotal = flatLen + arcLen;
  const perim = sideTotal * 4;

  const d = ((u % 1) + 1) % 1 * perim;
  const sideIdx = Math.floor(d / sideTotal) % 4;
  const local = d - sideIdx * sideTotal;

  let lx = 0;
  let lz = 0;
  let faceCoord = 0;
  let onFlat = false;

  if (local <= flatLen) {
    // Flat face on +Z edge running from -flatHalf to +flatHalf
    const t = local / flatLen;
    lx = -flatHalf + t * flatLen;
    lz = halfSize;
    faceCoord = lx;
    onFlat = true;
  } else {
    // Corner arc from +Z face toward +X face
    const a = ((local - flatLen) / arcLen) * (Math.PI * 0.5);
    lx = flatHalf + Math.sin(a) * cr;
    lz = flatHalf + Math.cos(a) * cr;
    faceCoord = halfSize;
    onFlat = false;
  }

  // Rotate around Y by sideIdx * 90 deg
  let x = lx;
  let z = lz;
  if (sideIdx === 1) {
    x = lz;
    z = -lx;
  } else if (sideIdx === 2) {
    x = -lx;
    z = -lz;
  } else if (sideIdx === 3) {
    x = -lz;
    z = lx;
  }

  return { x, z, faceCoord, onFlat };
}

/** Creates subtle molded polypropylene plastic micro-grain textures for the 10号角深鉢. */
function createPotPlasticTextures(maxAnisotropy: number): {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
} {
  const size = 512;
  const rng = mulberry32(10101);

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cCtx = colorCanvas.getContext('2d')!;

  // Rich classic "バラの家 10号角深鉢" dark forest-teal polypropylene green
  const grad = cCtx.createLinearGradient(0, 0, 0, size);
  grad.addColorStop(0.0, '#18594e');
  grad.addColorStop(0.16, '#144f45');
  grad.addColorStop(0.55, '#124940');
  grad.addColorStop(1.0, '#0e3c34');
  cCtx.fillStyle = grad;
  cCtx.fillRect(0, 0, size, size);

  // Subtle molded resin sheen variation
  for (let i = 0; i < 650; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const r = 8 + rng() * 34;
    const alpha = 0.012 + rng() * 0.018;
    cCtx.fillStyle = rng() > 0.5 ? `rgba(42, 118, 102, ${alpha})` : `rgba(8, 32, 28, ${alpha})`;
    cCtx.beginPath();
    cCtx.arc(x, y, r, 0, Math.PI * 2);
    cCtx.fill();
  }

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;
  rCtx.fillStyle = '#525252'; // ~0.32 satin-glossy plastic
  rCtx.fillRect(0, 0, size, size);

  // Fine injection-molded satin micro-stipple & faint mold vertical lines
  for (let i = 0; i < 2400; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const w = 1 + rng() * 3;
    const v = Math.floor(118 + rng() * 20);
    bCtx.fillStyle = `rgb(${v},${v},${v})`;
    bCtx.fillRect(x, y, w, w);

    const rv = Math.floor(68 + rng() * 30);
    rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
    rCtx.fillRect(x, y, w + 1, w + 1);
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.ClampToEdgeWrapping;
  map.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.ClampToEdgeWrapping;
  bumpMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.ClampToEdgeWrapping;
  roughnessMap.anisotropy = maxAnisotropy;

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

/** Creates procedural rose potting soil (バラの土: humus, bark, akadama & perlite grains). */
function createSoilTextures(maxAnisotropy: number): {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
} {
  const size = 512;
  const rng = mulberry32(77331);

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cCtx = colorCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;

  cCtx.fillStyle = '#312318';
  cCtx.fillRect(0, 0, size, size);
  bCtx.fillStyle = '#606060';
  bCtx.fillRect(0, 0, size, size);
  rCtx.fillStyle = '#e0e0e0';
  rCtx.fillRect(0, 0, size, size);

  // Dark rich organic humus clumps
  for (let i = 0; i < 4200; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const rx = 2 + rng() * 9;
    const ry = 2 + rng() * 7;
    const ang = rng() * Math.PI;
    const pick = rng();

    if (pick < 0.45) {
      cCtx.fillStyle = `rgb(${38 + Math.floor(rng() * 24)}, ${27 + Math.floor(rng() * 18)}, ${18 + Math.floor(rng() * 14)})`;
    } else if (pick < 0.78) {
      // Warm reddish-brown akadama & bark
      cCtx.fillStyle = `rgb(${78 + Math.floor(rng() * 34)}, ${56 + Math.floor(rng() * 26)}, ${38 + Math.floor(rng() * 18)})`;
    } else if (pick < 0.93) {
      // Dry tan akadama / pumice granules
      cCtx.fillStyle = `rgb(${128 + Math.floor(rng() * 38)}, ${105 + Math.floor(rng() * 32)}, ${80 + Math.floor(rng() * 26)})`;
    } else {
      // Pale perlite / Kanuma flecks
      cCtx.fillStyle = `rgb(${182 + Math.floor(rng() * 35)}, ${170 + Math.floor(rng() * 30)}, ${150 + Math.floor(rng() * 26)})`;
    }

    cCtx.save();
    cCtx.translate(x, y);
    cCtx.rotate(ang);
    cCtx.beginPath();
    cCtx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    cCtx.fill();
    cCtx.restore();

    const bv = Math.floor(70 + rng() * 155);
    bCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
    bCtx.beginPath();
    bCtx.arc(x, y, rx * 0.75, 0, Math.PI * 2);
    bCtx.fill();

    const rv = Math.floor(195 + rng() * 55);
    rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
    rCtx.fillRect(x - rx * 0.5, y - ry * 0.5, rx, ry);
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.anisotropy = maxAnisotropy;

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
 * Builds the custom lofted geometry for a バラの家 square deep rose pot (10号 / 6号角深鉢)
 * featuring:
 * - Rounded square corners with clean flat tapered faces
 * - Signature thick top collar/rim band with crisp stepped lip overhang
 * - Signature 4 bottom ventilation/drainage notch cutouts leaving 4 sturdy corner feet
 * - Thick beveled top rim descending into the inner wall down past the soil line
 */
function createSquareDeepPotGeometry(dims: PotDimensions): THREE.BufferGeometry {
  const h = dims.height;
  const bot = dims.botHalf;
  const top = dims.topHalf;
  const crBot = dims.cornerRadiusBot;
  const crTop = dims.cornerRadiusTop;
  const collarBotY = h - dims.collarHeight;
  const bodyTopHalf = top - dims.collarOverhang;
  const lerpBody = (f: number) => bot + (bodyTopHalf - bot) * f;
  const lerpCr = (f: number) => crBot + (crTop - crBot) * f;

  // Profile stations from outer bottom -> outer body -> stepped collar -> rounded lip -> inner wall
  const rings: { y: number; half: number; cr: number; v: number; notchLift: boolean }[] = [
    { y: 0.0, half: bot, cr: crBot, v: 1.0, notchLift: true },
    { y: h * 0.018, half: lerpBody(0.03), cr: lerpCr(0.03), v: 0.98, notchLift: true },
    { y: h * 0.07, half: lerpBody(0.11), cr: lerpCr(0.1), v: 0.93, notchLift: false },
    { y: h * 0.28, half: lerpBody(0.35), cr: lerpCr(0.32), v: 0.72, notchLift: false },
    { y: h * 0.56, half: lerpBody(0.68), cr: lerpCr(0.62), v: 0.44, notchLift: false },
    { y: collarBotY - 0.04, half: bodyTopHalf, cr: lerpCr(0.84), v: 0.17, notchLift: false },
    // Crisp stepped underside of top collar band
    { y: collarBotY - 0.02, half: bodyTopHalf + 0.003, cr: lerpCr(0.85), v: 0.16, notchLift: false },
    { y: collarBotY + 0.01, half: top - 0.005, cr: crTop - 0.002, v: 0.15, notchLift: false },
    { y: collarBotY + 0.05, half: top + 0.002, cr: crTop, v: 0.14, notchLift: false },
    // Tall signature top collar band
    { y: h - 0.04, half: top + 0.016, cr: crTop + 0.003, v: 0.02, notchLift: false },
    // Beveled rim top
    { y: h, half: top + 0.005, cr: crTop, v: 0.0, notchLift: false },
    { y: h, half: top - dims.rimThickness * 0.78, cr: crTop - 0.012, v: 0.02, notchLift: false },
    { y: h - 0.03, half: top - dims.rimThickness * 1.06, cr: crTop - 0.017, v: 0.04, notchLift: false },
    // Inner pot wall going down below soil surface
    { y: dims.soilSurfaceY - 0.18, half: top - dims.rimThickness * 1.5, cr: crTop - 0.022, v: 0.18, notchLift: false },
    { y: dims.soilSurfaceY - 0.52, half: top - dims.rimThickness * 1.95, cr: crTop - 0.027, v: 0.28, notchLift: false },
  ];

  const perimSegs = 96; // 24 segments per side for super crisp notches & smooth corners
  const ringCount = rings.length;
  const cols = perimSegs + 1;
  const vertCount = ringCount * cols;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  const { notchHalf, notchSlope, notchHeight } = dims;

  for (let r = 0; r < ringCount; r++) {
    const ring = rings[r];
    for (let i = 0; i <= perimSegs; i++) {
      const u = i / perimSegs;
      const sample = sampleRoundedSquare(u, ring.half, ring.cr);
      let y = ring.y;

      if (ring.notchLift && sample.onFlat) {
        const absF = Math.abs(sample.faceCoord);
        if (absF < notchHalf + notchSlope) {
          const t =
            absF <= notchHalf
              ? 1
              : 1 - (absF - notchHalf) / notchSlope;
          const lifted = Math.max(y, notchHeight * (t * t * (3 - 2 * t)));
          y = lifted;
        }
      }

      const idx = r * cols + i;
      positions[idx * 3] = sample.x;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = sample.z;

      uvs[idx * 2] = u * 4;
      uvs[idx * 2 + 1] = ring.v;
    }
  }

  for (let r = 0; r < ringCount - 1; r++) {
    for (let i = 0; i < perimSegs; i++) {
      const a = r * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Creates an organic lumpy soil surface mesh shaped cleanly to the rounded-square pot interior. */
function createSoilSurfaceGeometry(dims: PotDimensions): THREE.BufferGeometry {
  const segs = 28;
  const half = dims.topHalf - dims.rimThickness * 1.18;
  const cornerR = Math.max(0.08, dims.cornerRadiusTop - 0.02);
  const scaleRatio = half / 1.28;
  const rng = mulberry32(55123);

  const cols = segs + 1;
  const vertCount = cols * cols;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  for (let j = 0; j <= segs; j++) {
    const v = j / segs;
    const nz = v * 2 - 1;
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      const nx = u * 2 - 1;

      // Map square [-1, 1]^2 smoothly inside rounded square
      let x = nx * half;
      let z = nz * half;
      const flat = half - cornerR;
      const dx = Math.max(0, Math.abs(x) - flat);
      const dz = Math.max(0, Math.abs(z) - flat);
      const dist = Math.hypot(dx, dz);
      if (dist > cornerR && dist > 1e-6) {
        const scale = cornerR / dist;
        x = Math.sign(x) * (flat + dx * scale);
        z = Math.sign(z) * (flat + dz * scale);
      }

      const rad = Math.hypot(x, z) / half;
      // Gentle root-crown mound at center + organic potting mix lumps
      const mound = Math.max(0, 1 - rad * rad) * 0.095 * scaleRatio;
      const edgeTuck = Math.pow(Math.min(1, rad), 4) * -0.04 * scaleRatio;
      const micro =
        (Math.sin(x * 7.2 + z * 5.3) * 0.014 +
          Math.cos(x * 11.4 - z * 9.8) * 0.011 +
          (rng() - 0.5) * 0.018) *
        scaleRatio *
        (1 - Math.pow(Math.min(1, rad), 3) * 0.6);

      const idx = j * cols + i;
      positions[idx * 3] = x;
      positions[idx * 3 + 1] = dims.soilSurfaceY + mound + edgeTuck + micro;
      positions[idx * 3 + 2] = z;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segs; j++) {
    for (let i = 0; i < segs; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, c, d, a, d, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a complete バラの家 square deep rose pot (10号角深鉢 or 6号角深鉢)
 * with rose potting soil, scattered 3D akadama/pumice/bark mulch granules,
 * and a soft contact-shadow floor catcher.
 */
export function buildSquareDeepPot(
  size: PotSizeKey = 'tenGo',
  maxAnisotropy = 8
): PotAssembly {
  const dims = POT_DIMENSIONS[size];
  const group = new THREE.Group();
  group.name = size === 'sixGo' ? 'SixGoSquarePot' : 'TenGoSquarePot';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const potTex = createPotPlasticTextures(maxAnisotropy);
  const soilTex = createSoilTextures(maxAnisotropy);

  const potMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: potTex.map,
    bumpMap: potTex.bumpMap,
    bumpScale: 0.008,
    roughnessMap: potTex.roughnessMap,
    roughness: 1.0,
    metalness: 0.02,
    clearcoat: 0.44,
    clearcoatRoughness: 0.28,
    reflectivity: 0.48,
    side: THREE.DoubleSide,
  });
  materials.push(potMat);

  const potGeo = createSquareDeepPotGeometry(dims);
  geometries.push(potGeo);
  const potMesh = new THREE.Mesh(potGeo, potMat);
  potMesh.name = 'PotBody';
  potMesh.castShadow = true;
  potMesh.receiveShadow = true;
  group.add(potMesh);

  // Recessed bottom baseplate (sits above the 4 ventilation notch cutouts)
  const basePlateGeo = new THREE.BoxGeometry(dims.botHalf * 1.98, 0.05, dims.botHalf * 1.98);
  geometries.push(basePlateGeo);
  const basePlateMat = new THREE.MeshStandardMaterial({
    color: '#0c332d',
    roughness: 0.65,
    metalness: 0.0,
  });
  materials.push(basePlateMat);
  const basePlate = new THREE.Mesh(basePlateGeo, basePlateMat);
  basePlate.name = 'PotRecessedBase';
  basePlate.position.set(0, dims.notchHeight + 0.02, 0);
  basePlate.castShadow = true;
  basePlate.receiveShadow = true;
  group.add(basePlate);

  // Soil surface
  const soilMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#ffffff'),
    map: soilTex.map,
    bumpMap: soilTex.bumpMap,
    bumpScale: 0.06,
    roughnessMap: soilTex.roughnessMap,
    roughness: 1.0,
    metalness: 0.0,
  });
  materials.push(soilMat);

  const soilGeo = createSoilSurfaceGeometry(dims);
  geometries.push(soilGeo);
  const soilMesh = new THREE.Mesh(soilGeo, soilMat);
  soilMesh.name = 'SoilSurface';
  soilMesh.receiveShadow = true;
  group.add(soilMesh);

  // 3D scattered akadama, pumice, perlite & bark granules on top of the soil
  const pebbleGeo = new THREE.DodecahedronGeometry(0.032 * dims.pebbleScale, 0);
  geometries.push(pebbleGeo);
  const pebbleMat = new THREE.MeshStandardMaterial({
    color: '#ffffff',
    roughness: 0.92,
    metalness: 0.0,
  });
  materials.push(pebbleMat);

  const PEBBLE_COUNT = dims.pebbleCount;
  const pebbleInst = new THREE.InstancedMesh(pebbleGeo, pebbleMat, PEBBLE_COUNT);
  pebbleInst.name = 'SoilGranules';
  pebbleInst.receiveShadow = true;
  pebbleInst.castShadow = false;

  const soilHalf = dims.topHalf - dims.rimThickness * 1.18;
  const scatterHalf = soilHalf * 0.89;
  const scaleRatio = soilHalf / 1.28;
  const rng = mulberry32(size === 'sixGo' ? 66412 : 99812);
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();
  const palette = [
    '#5e4633', // dark akadama
    '#7c6047', // medium akadama
    '#9c8266', // light akadama / pumice
    '#cfc3ae', // perlite / pumice grain
    '#432e1e', // pine bark chip
  ];

  for (let i = 0; i < PEBBLE_COUNT; i++) {
    const px = (rng() * 2 - 1) * scatterHalf;
    const pz = (rng() * 2 - 1) * scatterHalf;
    const rad = Math.hypot(px, pz) / soilHalf;
    const mound = Math.max(0, 1 - rad * rad) * 0.095 * scaleRatio;
    const py = dims.soilSurfaceY + mound + 0.01 * dims.pebbleScale;

    dummy.position.set(px, py, pz);
    dummy.rotation.set(rng() * Math.PI, rng() * Math.PI, rng() * Math.PI);
    const sx = 0.65 + rng() * 1.25;
    const sy = 0.38 + rng() * 0.62;
    const sz = 0.65 + rng() * 1.15;
    dummy.scale.set(sx, sy, sz);
    dummy.updateMatrix();
    pebbleInst.setMatrixAt(i, dummy.matrix);

    const hex = palette[Math.floor(rng() * palette.length)];
    color.set(hex);
    pebbleInst.setColorAt(i, color);
  }
  pebbleInst.instanceMatrix.needsUpdate = true;
  if (pebbleInst.instanceColor) pebbleInst.instanceColor.needsUpdate = true;
  group.add(pebbleInst);

  // Subtle ground shadow-catcher plane at y = 0 so the pot rests convincingly on the studio floor
  const shadowGeo = new THREE.CircleGeometry(dims.shadowRadius, 48);
  shadowGeo.rotateX(-Math.PI / 2);
  geometries.push(shadowGeo);
  const shadowMat = new THREE.ShadowMaterial({
    color: 0x120c0e,
    opacity: 0.24,
  });
  materials.push(shadowMat);
  const shadowFloor = new THREE.Mesh(shadowGeo, shadowMat);
  shadowFloor.name = 'GroundShadowCatcher';
  shadowFloor.position.y = 0.002;
  shadowFloor.receiveShadow = true;
  group.add(shadowFloor);

  return {
    group,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      potTex.dispose();
      soilTex.dispose();
    },
  };
}

export function buildTenGoSquarePot(maxAnisotropy = 8): PotAssembly {
  return buildSquareDeepPot('tenGo', maxAnisotropy);
}

export function buildSixGoSquarePot(maxAnisotropy = 8): PotAssembly {
  return buildSquareDeepPot('sixGo', maxAnisotropy);
}

/**
 * Computes the radius of the white gothic obelisk at height `y` above ground (`y >= SOIL_SURFACE_Y`).
 * Exported so climbing canes in `pottedBuilder.ts` can spiral tightly along the exact obelisk surface!
 */
export function getObeliskRadiusAtY(y: number): number {
  if (y <= OBELISK_SHOULDER_Y) {
    const t = Math.max(0, Math.min(1, (y - SOIL_SURFACE_Y) / (OBELISK_SHOULDER_Y - SOIL_SURFACE_Y)));
    return OBELISK_RADIUS * (1.0 - t * 0.06); // gentle graceful taper 0.94 -> 0.884
  }
  const u = Math.max(
    0,
    Math.min(1, (y - OBELISK_SHOULDER_Y) / (OBELISK_APEX_Y - OBELISK_SHOULDER_Y))
  );
  // Pointed gothic arch convergence to apex collar
  const shoulderR = OBELISK_RADIUS * 0.94;
  return Math.max(0.055, shoulderR * (1 - Math.pow(u, 1.55)));
}

/**
 * Creates procedural hammered wrought-iron (鍛鉄 / ロートアイアン) textures:
 * - Deep matte charcoal-graphite iron with subtle warm antique bronze patina variation
 * - Fine forged hammer-tone & powder-coated micro-grain bump
 * - Satin-matte metallic roughness (0.42..0.64) so edges catch a quiet, authentic iron sheen
 */
function createWroughtIronTextures(maxAnisotropy: number): {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  dispose: () => void;
} {
  const size = 512;
  const rng = mulberry32(41907);

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cCtx = colorCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;

  // Rich forged charcoal-iron base (deep enough to frame white/lilac blooms, light enough to read iron detail)
  cCtx.fillStyle = '#2d2d30';
  cCtx.fillRect(0, 0, size, size);

  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, size, size);

  rCtx.fillStyle = '#868686'; // ~0.52 satin-matte forged iron
  rCtx.fillRect(0, 0, size, size);

  // Subtle hammered dimples & warm graphite/bronze patina clouds
  for (let i = 0; i < 420; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const rad = 10 + rng() * 34;
    const pick = rng();
    const alpha = 0.04 + rng() * 0.06;

    if (pick < 0.45) {
      // Soft graphite metallic lift
      cCtx.fillStyle = `rgba(68, 70, 76, ${alpha})`;
    } else if (pick < 0.78) {
      // Deep forge shadow
      cCtx.fillStyle = `rgba(22, 22, 25, ${alpha})`;
    } else {
      // Whisper of antique dark-bronze iron warmth
      cCtx.fillStyle = `rgba(66, 56, 48, ${alpha * 0.85})`;
    }
    cCtx.beginPath();
    cCtx.arc(x, y, rad, 0, Math.PI * 2);
    cCtx.fill();

    // Gentle hammered surface variation in bump & roughness
    const bv = Math.floor(110 + rng() * 36);
    bCtx.fillStyle = `rgba(${bv},${bv},${bv},0.16)`;
    bCtx.beginPath();
    bCtx.arc(x, y, rad * 0.85, 0, Math.PI * 2);
    bCtx.fill();

    const rv = Math.floor(108 + rng() * 52);
    rCtx.fillStyle = `rgba(${rv},${rv},${rv},0.2)`;
    rCtx.beginPath();
    rCtx.arc(x, y, rad, 0, Math.PI * 2);
    rCtx.fill();
  }

  // Fine forged iron sand-cast micro-grain
  for (let i = 0; i < 3600; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const w = 1 + rng() * 2.5;
    const v = Math.floor(104 + rng() * 48);
    bCtx.fillStyle = `rgb(${v},${v},${v})`;
    bCtx.fillRect(x, y, w, w);

    const rv = Math.floor(112 + rng() * 54);
    rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
    rCtx.fillRect(x, y, w + 1, w + 1);
  }

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 6);
  map.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(2, 6);
  bumpMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(2, 6);
  roughnessMap.anisotropy = maxAnisotropy;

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
 * Builds the antique wrought-iron (ロートアイアン / 鍛鉄調) gothic obelisk:
 * - 6 slender vertical forged iron rods rising from the soil, arching into a pointed gothic spire
 * - 5 horizontal forged support rings
 * - Turned decorative gothic fleur-de-lis / spear finial at the apex
 */
export function buildGothicIronObelisk(maxAnisotropy = 8): PotAssembly {
  const group = new THREE.Group();
  group.name = 'GothicIronObelisk';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const ironTex = createWroughtIronTextures(maxAnisotropy);
  const wroughtIronMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#ffffff'),
    map: ironTex.map,
    bumpMap: ironTex.bumpMap,
    bumpScale: 0.012,
    roughnessMap: ironTex.roughnessMap,
    roughness: 1.0,
    metalness: 0.72,
    clearcoat: 0.14,
    clearcoatRoughness: 0.52,
    reflectivity: 0.72,
  });
  materials.push(wroughtIronMat);

  const ROD_COUNT = 6;
  const rodRadius = 0.042;

  // 6 Vertical -> Gothic Arch Rods
  for (let i = 0; i < ROD_COUNT; i++) {
    const angle = (i / ROD_COUNT) * Math.PI * 2 + Math.PI / 6;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);

    const pts: THREE.Vector3[] = [];
    const steps = 28;
    for (let s = 0; s <= steps; s++) {
      const f = s / steps;
      const y = 2.8 + f * (OBELISK_APEX_Y - 2.8);
      const r = getObeliskRadiusAtY(y);
      pts.push(new THREE.Vector3(cosA * r, y, sinA * r));
    }

    const curve = new THREE.CatmullRomCurve3(pts);
    const rodGeo = new THREE.TubeGeometry(curve, 36, rodRadius, 8, false);
    geometries.push(rodGeo);
    const rodMesh = new THREE.Mesh(rodGeo, wroughtIronMat);
    rodMesh.name = `ObeliskRod_${i}`;
    rodMesh.castShadow = true;
    rodMesh.receiveShadow = true;
    group.add(rodMesh);
  }

  // Horizontal Support Rings
  const ringHeights = [3.75, 6.25, 8.75, 11.2, 13.5];
  ringHeights.forEach((ry, idx) => {
    const r = getObeliskRadiusAtY(ry);
    const ringGeo = new THREE.TorusGeometry(r, 0.036, 8, 40);
    ringGeo.rotateX(Math.PI / 2);
    geometries.push(ringGeo);
    const ringMesh = new THREE.Mesh(ringGeo, wroughtIronMat);
    ringMesh.name = `ObeliskRing_${idx}`;
    ringMesh.position.y = ry;
    ringMesh.castShadow = true;
    ringMesh.receiveShadow = true;
    group.add(ringMesh);
  });

  // Upper decorative arch collar ring
  const upperCollarY = OBELISK_APEX_Y - 0.16;
  const upperCollarGeo = new THREE.TorusGeometry(getObeliskRadiusAtY(upperCollarY) + 0.015, 0.034, 8, 24);
  upperCollarGeo.rotateX(Math.PI / 2);
  geometries.push(upperCollarGeo);
  const upperCollar = new THREE.Mesh(upperCollarGeo, wroughtIronMat);
  upperCollar.position.y = upperCollarY;
  group.add(upperCollar);

  // Decorative Gothic Finial (lathe-turned base collar + sculpted fleur-de-lis spearhead!)
  const finialProfile: THREE.Vector2[] = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.11, 0.0),
    new THREE.Vector2(0.115, 0.05),
    new THREE.Vector2(0.075, 0.1),
    new THREE.Vector2(0.105, 0.16),
    new THREE.Vector2(0.06, 0.24),
    new THREE.Vector2(0.13, 0.42),
    new THREE.Vector2(0.095, 0.56),
    new THREE.Vector2(0.045, 0.72),
    new THREE.Vector2(0.012, 0.86),
    new THREE.Vector2(0.0, 0.92),
  ];
  const finialGeo = new THREE.LatheGeometry(finialProfile, 20);
  finialGeo.computeVertexNormals();
  geometries.push(finialGeo);
  const finialMesh = new THREE.Mesh(finialGeo, wroughtIronMat);
  finialMesh.name = 'ObeliskFinial';
  finialMesh.position.y = OBELISK_APEX_Y - 0.04;
  finialMesh.castShadow = true;
  finialMesh.receiveShadow = true;
  group.add(finialMesh);

  // Side fleur-de-lis scrolled petals on the finial (2 crossed flat sculpted wings)
  const wingShape = new THREE.Shape();
  wingShape.moveTo(0, 0.16);
  wingShape.quadraticCurveTo(0.24, 0.22, 0.21, 0.42);
  wingShape.quadraticCurveTo(0.16, 0.54, 0.06, 0.48);
  wingShape.quadraticCurveTo(0.11, 0.36, 0.04, 0.28);
  wingShape.lineTo(0, 0.16);

  const wingGeo = new THREE.ExtrudeGeometry(wingShape, {
    depth: 0.028,
    bevelEnabled: true,
    bevelThickness: 0.008,
    bevelSize: 0.008,
    bevelSegments: 2,
  });
  wingGeo.translate(0, 0, -0.014);
  geometries.push(wingGeo);

  for (let w = 0; w < 4; w++) {
    const wing = new THREE.Mesh(wingGeo, wroughtIronMat);
    wing.position.y = OBELISK_APEX_Y - 0.04;
    wing.rotation.y = (w / 4) * Math.PI * 2;
    wing.castShadow = true;
    group.add(wing);
  }

  return {
    group,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      ironTex.dispose();
    },
  };
}

export function buildWhiteGothicObelisk(maxAnisotropy = 8): PotAssembly {
  return buildGothicIronObelisk(maxAnisotropy);
}
