import * as THREE from 'three';
import { CultivarPottedKit, FlowerHeadStage } from './flowerPrototype';
import {
  buildSquareDeepPot,
  buildGothicIronObelisk,
  getObeliskRadiusAtY,
  POT_DIMENSIONS,
  PotSizeKey,
  SOIL_SURFACE_Y,
} from './potAndObelisk';
import { createApricotChiffonPottedKit } from './apricotChiffonBuilder';
import { createChristianaPottedKit } from './christianaBuilder';
import { createEnchantedPeacePottedKit } from './enchantedPeaceBuilder';
import { createKrabatPottedKit } from './roseBuilder';
import { createSakuyaPottedKit } from './sakuyaBuilder';
import { createCelestialPottedKit } from './celestialBuilder';
import { createLilienthalPottedKit } from './lilienthalBuilder';
import { createPierreDeRonsardPottedKit } from './pierreDeRonsardBuilder';
import { createNoibaraPottedKit } from './noibaraBuilder';
import {
  createHamanasuNeedlePrickleGeometry,
  createHamanasuPottedKit,
} from './hamanasuBuilder';
import { createSilkRoadPottedKit } from './silkRoadBuilder';
import { createChaleurPottedKit } from './chaleurBuilder';
import { createSimsalabimPottedKit } from './simsalabimBuilder';
import { createHommageABarbaraPottedKit } from './hommageABarbaraBuilder';
import { createChristianDiorPottedKit } from './christianDiorBuilder';
import { createQueenOfSwedenPottedKit } from './queenOfSwedenBuilder';
import { createGrahamThomasPottedKit } from './grahamThomasBuilder';
import { createEbbTidePottedKit } from './ebbTideBuilder';
import { createGrafinDianaPottedKit } from './grafinDianaBuilder';
import { createNovalisPottedKit } from './novalisBuilder';
import type { RoseAssembly } from './roseBuilder';

export type PottedCultivarKey =
  | 'apricotChiffon'
  | 'enchantedPeace'
  | 'christiana'
  | 'krabat'
  | 'sakuya'
  | 'celestial'
  | 'lilienthal'
  | 'pierreDeRonsard'
  | 'noibara'
  | 'hamanasu'
  | 'silkRoad'
  | 'chaleur'
  | 'simsalabim'
  | 'hommageABarbara'
  | 'christianDior'
  | 'queenOfSweden'
  | 'grahamThomas'
  | 'ebbTide'
  | 'grafinDiana'
  | 'novalis';

export interface PottedRoseAssembly extends RoseAssembly {
  /** World-space focus point of a hero bloom/cluster for the closeup camera preset. */
  getHeroBloomFocus: () => THREE.Vector3;
  /** World-space canopy bounding height (top of plant/obelisk) for framing. */
  getTotalHeight: () => number;
  /** Pot size used by this potted cultivar (10号角深鉢 or 6号角深鉢). */
  potSize: PotSizeKey;
  /** Group containing only the plant canopy (pot stays motionless on the ground during sway). */
  canopyGroup: THREE.Group;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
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

interface TubeSpec {
  curve: THREE.CatmullRomCurve3;
  rStart: number;
  rEnd: number;
  tubularSegs: number;
  radialSegs: number;
  colorStart: THREE.Color;
  colorEnd: THREE.Color;
}

interface FlowerPlacement {
  pos: THREE.Vector3;
  dir: THREE.Vector3;
  scale: number;
  stage: 0 | 1 | 2 | 3 | 4 | 5;
  spin: number;
  isHero?: boolean;
}

interface CompoundLeafPlacement {
  pos: THREE.Vector3;
  outDir: THREE.Vector3;
  pitch: number;
  roll: number;
  scale: number;
  leaflets: 3 | 5 | 7 | 9;
  variantSeed: number;
}

interface ThornPlacement {
  pos: THREE.Vector3;
  radialDir: THREE.Vector3;
  upAxis: THREE.Vector3;
  scale: number;
}

interface TiePlacement {
  pos: THREE.Vector3;
  tangent: THREE.Vector3;
  radius: number;
}

/**
 * Merges multiple tapered spline tubes with smooth vertex colors and continuous
 * parallel-transport frames into a single zero-pinch BufferGeometry.
 */
function buildMergedTaperedTubes(specs: TubeSpec[]): THREE.BufferGeometry {
  let totalVerts = 0;
  let totalIndices = 0;

  for (const s of specs) {
    const rings = s.tubularSegs + 1;
    const cols = s.radialSegs + 1;
    totalVerts += rings * cols;
    totalIndices += s.tubularSegs * s.radialSegs * 6;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);
  const indices =
    totalVerts > 65535 ? new Uint32Array(totalIndices) : new Uint16Array(totalIndices);

  let vOff = 0;
  let iOff = 0;

  const tan = new THREE.Vector3();
  const prevTan = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const binormal = new THREE.Vector3();
  const rotAxis = new THREE.Vector3();
  const qStep = new THREE.Quaternion();
  const tmpColor = new THREE.Color();
  const pt = new THREE.Vector3();
  const radial = new THREE.Vector3();

  for (const s of specs) {
    const { curve, rStart, rEnd, tubularSegs, radialSegs, colorStart, colorEnd } = s;
    const cols = radialSegs + 1;
    const baseVert = vOff;

    curve.getTangent(0, prevTan).normalize();
    const ref =
      Math.abs(prevTan.y) < 0.92 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    normal.crossVectors(prevTan, ref).normalize();
    binormal.crossVectors(prevTan, normal).normalize();

    for (let j = 0; j <= tubularSegs; j++) {
      const t = j / tubularSegs;
      curve.getPoint(t, pt);
      curve.getTangent(t, tan).normalize();

      if (j > 0) {
        rotAxis.crossVectors(prevTan, tan);
        const sinA = rotAxis.length();
        const cosA = Math.max(-1, Math.min(1, prevTan.dot(tan)));
        if (sinA > 1e-6) {
          rotAxis.divideScalar(sinA);
          qStep.setFromAxisAngle(rotAxis, Math.atan2(sinA, cosA));
          normal.applyQuaternion(qStep).normalize();
          binormal.crossVectors(tan, normal).normalize();
        }
        prevTan.copy(tan);
      }

      const radius = lerp(rStart, rEnd, t);
      tmpColor.copy(colorStart).lerp(colorEnd, t);

      for (let i = 0; i <= radialSegs; i++) {
        const u = i / radialSegs;
        const a = u * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);

        radial.set(
          normal.x * ca + binormal.x * sa,
          normal.y * ca + binormal.y * sa,
          normal.z * ca + binormal.z * sa
        );

        const idx = vOff;
        positions[idx * 3] = pt.x + radial.x * radius;
        positions[idx * 3 + 1] = pt.y + radial.y * radius;
        positions[idx * 3 + 2] = pt.z + radial.z * radius;

        normals[idx * 3] = radial.x;
        normals[idx * 3 + 1] = radial.y;
        normals[idx * 3 + 2] = radial.z;

        uvs[idx * 2] = u;
        uvs[idx * 2 + 1] = t * 3.5;

        colors[idx * 3] = tmpColor.r;
        colors[idx * 3 + 1] = tmpColor.g;
        colors[idx * 3 + 2] = tmpColor.b;
        vOff++;
      }
    }

    for (let j = 0; j < tubularSegs; j++) {
      for (let i = 0; i < radialSegs; i++) {
        const a = baseVert + j * cols + i;
        const b = a + 1;
        const c = a + cols;
        const d = c + 1;
        indices[iOff++] = a;
        indices[iOff++] = c;
        indices[iOff++] = d;
        indices[iOff++] = a;
        indices[iOff++] = d;
        indices[iOff++] = b;
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  return geo;
}

/** Creates an organic serrated rose leaflet geometry (local origin at base, extending along +Z). */
function createPottedLeafletGeometry(
  length: number,
  width: number,
  droop: number,
  cup: number,
  twist: number
): THREE.BufferGeometry {
  const segsU = 4;
  const segsV = 6;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseProfile = Math.sin(Math.pow(v, 0.7) * Math.PI);
    const tipTaper = 1 - Math.pow(v, 3.6) * 0.24;
    const teeth = 1 + Math.sin(v * Math.PI * 13.0) * 0.068 * Math.sin(v * Math.PI);
    const halfW = width * 0.5 * baseProfile * tipTaper * teeth;

    const spineZ = v * length;
    const spineY = Math.sin(v * Math.PI) * 0.06 * length - Math.pow(v, 2.0) * droop * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const xRaw = s * halfW;
      const vCupY = Math.pow(absS, 1.35) * cup * halfW;
      const twistY = s * Math.sin(v * Math.PI) * twist * halfW;

      const idx = j * cols + i;
      positions[idx * 3] = xRaw;
      positions[idx * 3 + 1] = spineY + vCupY + twistY;
      positions[idx * 3 + 2] = spineZ;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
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

/**
 * Creates a broad, rounded-elliptic quilted rugose leaflet geometry for potted Rosa rugosa
 * (ハマナス特有の丸みのある厚葉と深く沈んだ側脈によるちりめんじわ).
 */
function createRugosePottedLeafletGeometry(
  length: number,
  width: number,
  droop: number,
  cup: number,
  twist: number
): THREE.BufferGeometry {
  const segsU = 8;
  const segsV = 12;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const baseProfile = Math.pow(Math.sin(Math.pow(v, 0.84) * Math.PI), 0.64);
    const tipRound = 1 - Math.pow(v, 4.4) * 0.12;
    const teeth = 1 + Math.sin(v * Math.PI * 11.0) * 0.045 * Math.sin(v * Math.PI);
    const halfW = width * 0.5 * baseProfile * tipRound * teeth;

    const spineZ = v * length;
    const spineY = Math.sin(v * Math.PI) * 0.055 * length - Math.pow(v, 1.85) * droop * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const xRaw = s * halfW;
      const vCupY = Math.pow(absS, 1.25) * cup * halfW;
      const recurvedEdge = -Math.pow(absS, 2.3) * 0.08 * width * Math.sin(v * Math.PI);
      const twistY = s * Math.sin(v * Math.PI) * twist * halfW;

      // Quilted rugose surface pillows between deeply incised lateral veins
      const curveOffset = Math.pow(absS, 1.24) * 0.25;
      const veinPhase = (v - curveOffset) * 10.6 * Math.PI * 2;
      const latMask = Math.sin(v * Math.PI) * Math.min(1, absS * 4.5);
      const rugoseWave = -Math.cos(veinPhase) * 0.022 * width * latMask;

      const idx = j * cols + i;
      positions[idx * 3] = xRaw;
      positions[idx * 3 + 1] = spineY + vCupY + recurvedEdge + twistY + rugoseWave;
      positions[idx * 3 + 2] = spineZ;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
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

/**
 * Creates a charmingly rounded orbicular-ovate leaflet geometry for potted Rosa Orientis
 * Progressio 'Silk Road' (シルクロード特有のコロンと丸っこい小葉!).
 */
function createRoundedPottedLeafletGeometry(
  length: number,
  width: number,
  droop: number,
  cup: number,
  twist: number
): THREE.BufferGeometry {
  const segsU = 6;
  const segsV = 8;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Full circular-oval cheeks and a soft rounded apex (no spear-pointed tip!)
    const circleArc = Math.pow(Math.sin(Math.pow(v, 0.92) * Math.PI), 0.52);
    const softApex = 1 - Math.pow(Math.max(0, (v - 0.88) / 0.12), 2.0) * 0.08;
    const teeth = 1 + Math.sin(v * Math.PI * 10.0) * 0.032 * Math.sin(v * Math.PI);
    const halfW = width * 0.5 * circleArc * softApex * teeth;

    const spineZ = v * length;
    const spineY = Math.sin(v * Math.PI) * 0.055 * length - Math.pow(v, 1.85) * droop * 0.72 * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const xRaw = s * halfW;
      const vCupY = Math.pow(absS, 1.35) * cup * 0.85 * halfW;
      const marginRoll = -Math.pow(absS, 2.3) * 0.055 * width * Math.sin(v * Math.PI);
      const twistY = s * Math.sin(v * Math.PI) * twist * halfW;

      const idx = j * cols + i;
      positions[idx * 3] = xRaw;
      positions[idx * 3 + 1] = spineY + vCupY + marginRoll + twistY;
      positions[idx * 3 + 2] = spineZ;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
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

/**
 * Creates a slender, finely tapered acuminate leaflet geometry for miniature roses (木花姫さくや)
 * and wild Rosa multiflora (ノイバラ) — distinctly narrower and more delicate than standard rose leaves!
 */
function createSlenderPottedLeafletGeometry(
  length: number,
  width: number,
  droop: number,
  cup: number,
  twist: number
): THREE.BufferGeometry {
  const segsU = 5;
  const segsV = 8;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Slender lanceolate-elliptic outline tapering cleanly to a crisp acuminate point
    const baseProfile = Math.pow(Math.sin(Math.pow(v, 0.78) * Math.PI), 0.86);
    const tipTaper = 1 - Math.pow(Math.max(0, (v - 0.55) / 0.45), 1.85) * 0.34;
    const teeth = 1 + Math.sin(v * Math.PI * 15.0) * 0.085 * Math.sin(v * Math.PI);
    const halfW = width * 0.5 * baseProfile * tipTaper * teeth;

    const spineZ = v * length;
    const spineY = Math.sin(v * Math.PI) * 0.05 * length - Math.pow(v, 1.9) * droop * length;

    for (let i = 0; i < cols; i++) {
      const u = i / segsU;
      const s = u * 2 - 1;
      const absS = Math.abs(s);

      const xRaw = s * halfW;
      const vCupY = Math.pow(absS, 1.35) * cup * halfW;
      const twistY = s * Math.sin(v * Math.PI) * twist * halfW;

      const idx = j * cols + i;
      positions[idx * 3] = xRaw;
      positions[idx * 3 + 1] = spineY + vCupY + twistY;
      positions[idx * 3 + 2] = spineZ;

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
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

/** Creates a slender curved rose prickle (thorn) geometry for instancing. */
function createPottedThornGeometry(): THREE.BufferGeometry {
  const segsU = 6;
  const segsV = 6;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const positions = new Float32Array(cols * rows * 3);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    const radiusFactor = Math.pow(1 - v, 1.35);
    const radY = 0.044 * radiusFactor;
    const radZ = 0.018 * radiusFactor;
    const cx = v * 0.088;
    const cy = -Math.pow(v, 2.0) * 0.056;

    for (let i = 0; i < cols; i++) {
      const a = (i / segsU) * Math.PI * 2;
      const idx = j * cols + i;
      positions[idx * 3] = cx;
      positions[idx * 3 + 1] = cy + Math.sin(a) * radY;
      positions[idx * 3 + 2] = Math.cos(a) * radZ;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Creates a bold, broad-based, fiercely hooked wild-rose prickle geometry for Rosa multiflora
 * (ノイバラの野性味あふれる大きく鋭い鉤トゲ!).
 */
function createWildHookedThornGeometry(): THREE.BufferGeometry {
  const segsU = 7;
  const segsV = 8;
  const cols = segsU + 1;
  const rows = segsV + 1;
  const positions = new Float32Array(cols * rows * 3);
  const indices: number[] = [];

  for (let j = 0; j < rows; j++) {
    const v = j / segsV;
    // Sharp, curved wild-rose claw tapering cleanly from a firm base into a fierce hooked tip
    const radiusFactor = Math.pow(1 - v, 1.32);
    const radY = 0.044 * radiusFactor * (1 + Math.exp(-v * 5.0) * 0.35);
    const radZ = 0.017 * radiusFactor;
    const cx = v * 0.14;
    const cy = -Math.pow(v, 2.05) * 0.105;

    for (let i = 0; i < cols; i++) {
      const a = (i / segsU) * Math.PI * 2;
      const idx = j * cols + i;
      positions[idx * 3] = cx;
      positions[idx * 3 + 1] = cy + Math.sin(a) * radY;
      positions[idx * 3 + 2] = Math.cos(a) * radZ;
    }
  }

  for (let j = 0; j < segsV; j++) {
    for (let i = 0; i < segsU; i++) {
      const a = j * cols + i;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Generates a gnarled woody graft union / rootstock crown seated right at soil surface. */
function createGraftUnionMesh(
  stemMaterial: THREE.MeshPhysicalMaterial,
  geometries: THREE.BufferGeometry[],
  materials: THREE.Material[],
  soilSurfaceY = SOIL_SURFACE_Y,
  crownScale = 1.0
): THREE.Mesh {
  const crownMat = stemMaterial.clone();
  // Warm brown tint multiplied over stem texture -> organic woody rose rootstock bark
  crownMat.color = new THREE.Color('#c29f7e');
  crownMat.roughness = 0.88;
  crownMat.clearcoat = 0.0;
  materials.push(crownMat);

  const profile: THREE.Vector2[] = [
    new THREE.Vector2(0.24 * crownScale, 0.0),
    new THREE.Vector2(0.27 * crownScale, 0.16 * crownScale),
    new THREE.Vector2(0.3 * crownScale, 0.34 * crownScale),
    new THREE.Vector2(0.25 * crownScale, 0.48 * crownScale),
    new THREE.Vector2(0.16 * crownScale, 0.56 * crownScale),
    new THREE.Vector2(0.0, 0.58 * crownScale),
  ];
  const geo = new THREE.LatheGeometry(profile, 14);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const a = Math.atan2(z, x);
    const lump = 1 + Math.sin(a * 3 + y * 8) * 0.11 + Math.cos(a * 5 - y * 6) * 0.06;
    pos.setXYZ(i, x * lump, y, z * lump);
  }
  geo.computeVertexNormals();
  geometries.push(geo);

  const mesh = new THREE.Mesh(geo, crownMat);
  mesh.name = 'GraftUnionCrown';
  mesh.position.set(0, soilSurfaceY - 0.08 * crownScale, 0);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Places lush compound leaves (phyllotaxis spiral biased outward) & thorns along a shoot spline.
 */
function populateShootNodes(
  curve: THREE.CatmullRomCurve3,
  rStart: number,
  rEnd: number,
  internodeLen: number,
  startDist: number,
  endMargin: number,
  leafScale: number,
  maxLeaflets: 3 | 5 | 7 | 9,
  rng: () => number,
  leaves: CompoundLeafPlacement[],
  thorns: ThornPlacement[],
  thornDensity: number,
  phaseOffset: number,
  radialBias = 0.55,
  thornScaleMult = 1.0
): void {
  const len = curve.getLength();
  if (len <= startDist + endMargin + 0.08) return;

  const usable = len - startDist - endMargin;
  const nodeCount = Math.max(1, Math.round(usable / internodeLen));
  const goldenStep = 2.39996; // 137.5 deg botanical phyllotaxis

  for (let n = 0; n < nodeCount; n++) {
    const frac = (n + 0.42) / nodeCount;
    const dist = startDist + frac * usable;
    const t = Math.max(0.05, Math.min(0.96, dist / len));
    const pt = curve.getPoint(t);
    const localR = lerp(rStart, rEnd, t);

    const radialOut = new THREE.Vector3(pt.x, 0, pt.z);
    if (radialOut.lengthSq() < 0.05) {
      radialOut.set(Math.cos(phaseOffset + n * goldenStep), 0, Math.sin(phaseOffset + n * goldenStep));
    } else {
      radialOut.normalize();
    }

    const spiralAng = phaseOffset + n * goldenStep;
    const spiralDir = new THREE.Vector3(Math.cos(spiralAng), 0, Math.sin(spiralAng));
    const outDir = radialOut
      .clone()
      .multiplyScalar(radialBias)
      .addScaledVector(spiralDir, 1 - radialBias * 0.52);
    outDir.y = 0;
    if (outDir.lengthSq() < 1e-4) outDir.set(1, 0, 0);
    outDir.normalize();

    const isUpper = t > 0.72;
    const leaflets: 3 | 5 | 7 | 9 = isUpper
      ? maxLeaflets === 9
        ? 7
        : maxLeaflets === 7
          ? 5
          : 3
      : maxLeaflets;
    const sizeMod = lerp(1.08, 0.8, t) * (0.9 + rng() * 0.22);

    leaves.push({
      pos: pt.clone().addScaledVector(outDir, localR * 0.8),
      outDir,
      pitch: lerp(-0.34, -0.1, t) + (rng() - 0.5) * 0.2,
      roll: (rng() - 0.5) * 0.26,
      scale: leafScale * sizeMod,
      leaflets,
      variantSeed: Math.floor(rng() * 10000),
    });

    if (rng() < thornDensity) {
      const thornT = Math.max(0.06, Math.min(0.92, t - 0.04 + (rng() - 0.5) * 0.06));
      const tPt = curve.getPoint(thornT);
      const tTan = curve.getTangent(thornT).normalize();
      const tAng = spiralAng + 1.4 + (rng() - 0.5) * 1.2;
      const ref = Math.abs(tTan.y) > 0.95 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
      const o1 = new THREE.Vector3().crossVectors(tTan, ref).normalize();
      const o2 = new THREE.Vector3().crossVectors(tTan, o1).normalize();
      const tRad = o1
        .clone()
        .multiplyScalar(Math.cos(tAng))
        .addScaledVector(o2, Math.sin(tAng))
        .normalize();
      const rHere = lerp(rStart, rEnd, thornT);

      thorns.push({
        pos: tPt.clone().addScaledVector(tRad, rHere * 0.88),
        radialDir: tRad,
        upAxis: tTan.clone(),
        scale: lerp(0.85, 1.35, Math.min(1, rHere / 0.085)) * thornScaleMult,
      });
    }
  }
}

/**
 * Adds a true botanical Floribunda/Shrub corymb cluster (房咲き散房花序)
 * at the tip of a flowering shoot, with natural outward bloom display tilt.
 */
function addClusterInflorescence(
  shootCurve: THREE.CatmullRomCurve3,
  shootTipRadius: number,
  bloomCount: number,
  baseFlowerScale: number,
  nodStrength: number,
  shootColor: THREE.Color,
  pedicelColor: THREE.Color,
  rng: () => number,
  tubes: TubeSpec[],
  flowers: FlowerPlacement[],
  leaves: CompoundLeafPlacement[],
  leafScale: number,
  isHeroCluster = false
): void {
  const tipPos = shootCurve.getPoint(1);
  const tipTan = shootCurve.getTangent(1).normalize();

  const outward = new THREE.Vector3(tipPos.x, 0, tipPos.z);
  const radialDist = outward.length();
  if (radialDist > 0.08) outward.divideScalar(radialDist);
  else outward.set(0, 0, 1);

  // Outer clusters tilt gracefully outward so viewers see full sculptural rose faces from side/3/4 angles!
  const outerDisplayTilt = Math.min(1, radialDist / 2.2) * nodStrength;
  const kingDir = tipTan.clone().addScaledVector(outward, outerDisplayTilt * 0.72);
  kingDir.y = Math.max(0.24, kingDir.y);
  kingDir.normalize();

  flowers.push({
    pos: tipPos.clone(),
    dir: kingDir,
    scale: baseFlowerScale * (1.03 + rng() * 0.07),
    stage: 3,
    spin: rng() * Math.PI * 2,
    isHero: isHeroCluster,
  });

  const sideCount = Math.max(0, bloomCount - 1);
  if (sideCount === 0) return;

  const upRef = Math.abs(tipTan.y) > 0.92 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
  const basisX = new THREE.Vector3().crossVectors(tipTan, upRef).normalize();
  const basisZ = new THREE.Vector3().crossVectors(tipTan, basisX).normalize();

  const baseAngle = rng() * Math.PI * 2;
  const minClearDist = baseFlowerScale * 2.1;

  for (let i = 0; i < sideCount; i++) {
    const az = baseAngle + (i / sideCount) * Math.PI * 2 + (rng() - 0.5) * 0.32;
    const attachT = lerp(0.66, 0.85, i / Math.max(1, sideCount)) - rng() * 0.04;
    const clampedT = Math.max(0.52, Math.min(0.88, attachT));
    const startPt = shootCurve.getPoint(clampedT);

    const radialDir = basisX
      .clone()
      .multiplyScalar(Math.cos(az))
      .addScaledVector(basisZ, Math.sin(az))
      .normalize();

    const spreadDist = minClearDist * (0.9 + rng() * 0.24);
    const heightOffset = lerp(-0.22, 0.22, rng()) * baseFlowerScale * 1.4;

    const endPt = tipPos
      .clone()
      .addScaledVector(radialDir, spreadDist)
      .add(new THREE.Vector3(0, heightOffset, 0));

    const midPt = startPt
      .clone()
      .lerp(endPt, 0.52)
      .addScaledVector(radialDir, spreadDist * 0.22)
      .add(new THREE.Vector3(0, -0.04, 0));

    const pedicelCurve = new THREE.CatmullRomCurve3([startPt, midPt, endPt]);
    tubes.push({
      curve: pedicelCurve,
      rStart: shootTipRadius * 0.82,
      rEnd: shootTipRadius * 0.64,
      tubularSegs: 10,
      radialSegs: 7,
      colorStart: shootColor,
      colorEnd: pedicelColor,
    });

    // Small 3-leaflet collar leaf right beneath the cluster fork!
    if (i < 2) {
      const bractOut = radialDir.clone();
      bractOut.y = 0;
      if (bractOut.lengthSq() > 1e-4) bractOut.normalize();
      leaves.push({
        pos: startPt.clone(),
        outDir: bractOut,
        pitch: -0.28,
        roll: (rng() - 0.5) * 0.22,
        scale: leafScale * 0.72,
        leaflets: 3,
        variantSeed: Math.floor(rng() * 10000),
      });
    }

    const pedTan = pedicelCurve.getTangent(1).normalize();
    const fDir = pedTan
      .clone()
      .addScaledVector(radialDir, 0.34 + nodStrength * 0.32)
      .addScaledVector(outward, outerDisplayTilt * 0.35);
    fDir.y = Math.max(0.16, fDir.y);
    fDir.normalize();

    const stage: 0 | 1 | 2 | 3 =
      i === sideCount - 1 && sideCount >= 2 ? 0 : i === 0 ? 2 : i === 1 ? 1 : 2;
    const scaleFactor = stage === 0 ? 0.86 : stage === 1 ? 0.93 : 0.97;

    flowers.push({
      pos: endPt,
      dir: fDir,
      scale: baseFlowerScale * scaleFactor * (0.95 + rng() * 0.1),
      stage,
      spin: rng() * Math.PI * 2,
    });
  }
}

// ============================================================================
// Cultivar-Specific Architecture Generators
// NOTE: Vertex colors multiply `stemMaterial.map` (already medium-dark olive green),
// so tint values stay in luminous high-value ranges (`#bca088` woody -> `#eefad8` green)!
// ============================================================================

interface GeneratedPlantArchitecture {
  tubes: TubeSpec[];
  flowers: FlowerPlacement[];
  leaves: CompoundLeafPlacement[];
  thorns: ThornPlacement[];
  ties: TiePlacement[];
  potSize: PotSizeKey;
  crownScale: number;
  rachisRadiusScale: number;
  usesObelisk: boolean;
  totalHeight: number;
  leafBaseLen: number;
  leafBaseWidth: number;
  thornStyle?: 'hooked' | 'needle' | 'wildHooked';
  leafStyle?: 'standard' | 'rugose' | 'rounded' | 'slender';
}

/**
 * 1. アプリコットシフォン (Apricot Chiffon — Kordes)
 *    FL (フロリバンダ) · 木立半横張り · 樹高 0.8〜1.2m · 短節間 · こんもり茂る房咲きブッシュ
 */
function generateApricotChiffonArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202601);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  // Luminous multiplicative tints over stemTextures.map
  const woodyCol = new THREE.Color('#c6a488'); // warm woody rose bark
  const midCaneCol = new THREE.Color('#dceac4'); // healthy mature green cane
  const youngShootCol = new THREE.Color('#f2ffdc'); // fresh vibrant young green shoot
  const pedicelCol = new THREE.Color('#f4e2c8'); // slightly warm upper pedicel

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.96;

  // 2 inner crown canes + 5 outer semi-spreading canes -> plump, continuous lush rounded dome (~32 blooms!)
  const caneSpecs = [
    // Inner crown canes (fill the center with zero V-gap!)
    { az: 0.45, tilt: 0.16, len: 5.9, clusters: [4], hero: true },
    { az: 3.55, tilt: 0.2, len: 5.7, clusters: [4], hero: false },
    // Outer semi-spreading arching canes (signature FL 半横張り habit!)
    { az: 0.05, tilt: 0.56, len: 5.4, clusters: [4, 2], hero: false },
    { az: 1.32, tilt: 0.62, len: 5.1, clusters: [3, 2], hero: false },
    { az: 2.54, tilt: 0.54, len: 5.5, clusters: [4, 2], hero: false },
    { az: 3.82, tilt: 0.64, len: 5.0, clusters: [3, 2], hero: false },
    { az: 5.08, tilt: 0.58, len: 5.3, clusters: [4], hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dirX = Math.cos(spec.az);
    const dirZ = Math.sin(spec.az);
    const perpX = -dirZ;
    const perpZ = dirX;
    const wiggle = (rng() - 0.5) * 0.32;

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dirX * 0.13, -0.04, dirZ * 0.13));
    const p1 = p0
      .clone()
      .add(new THREE.Vector3(dirX * rOut * 0.36 + perpX * wiggle * 0.4, hUp * 0.38, dirZ * rOut * 0.36 + perpZ * wiggle * 0.4));
    const p2 = p0
      .clone()
      .add(new THREE.Vector3(dirX * rOut * 0.76 - perpX * wiggle * 0.3, hUp * 0.78, dirZ * rOut * 0.76 - perpZ * wiggle * 0.3));
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dirX * rOut * 0.96, hUp * 1.06, dirZ * rOut * 0.96));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.072 + rng() * 0.015;
    const rTop = 0.036;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 20,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    // Short Floribunda internodes (0.46 units = ~4.6 cm) -> dense lush foliage mound!
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.46,
      0.48,
      0.26,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.52,
      idx * 1.7,
      0.48
    );

    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.clusters[0],
      0.265,
      0.34,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale,
      spec.hero
    );

    // Secondary branching flowering shoot
    if (spec.clusters.length > 1) {
      const forkT = 0.42 + rng() * 0.14;
      const forkPt = caneCurve.getPoint(forkT);
      const sideAz = spec.az + (idx % 2 === 0 ? 0.62 : -0.62) + (rng() - 0.5) * 0.2;
      const sx = Math.cos(sideAz);
      const sz = Math.sin(sideAz);
      const sLen = 2.25 + rng() * 0.65;

      const s1 = forkPt.clone().add(new THREE.Vector3(sx * sLen * 0.5, sLen * 0.48, sz * sLen * 0.5));
      const s2 = forkPt.clone().add(new THREE.Vector3(sx * sLen * 0.85, sLen * 0.82, sz * sLen * 0.85));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.048,
        rEnd: 0.03,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.048,
        0.03,
        0.44,
        0.24,
        0.24,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.4,
        idx * 3.1 + 1.2,
        0.5
      );

      addClusterInflorescence(
        subCurve,
        0.03,
        spec.clusters[1],
        0.25,
        0.38,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.92,
        false
      );
    }

    // Two lush leafy vegetative shoots (lower & mid-interior) filling the bush body!
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.52;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = spec.az + (v === 0 ? -0.82 : 0.95) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 1.55 : 1.3;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.55, vLen * 0.48, vz * vLen * 0.55)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen, vLen * 0.82, vz * vLen)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.04,
        rEnd: 0.02,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.04,
        0.02,
        0.38,
        0.15,
        0.08,
        leafScale * 0.96,
        5,
        rng,
        leaves,
        thorns,
        0.25,
        idx * 2.5 + v * 3.2,
        0.45
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 1.0,
    rachisRadiusScale: 1.0,
    usesObelisk: false,
    totalHeight: 11.2,
    leafBaseLen: 0.84,
    leafBaseWidth: 0.54,
  };
}

/**
 * 2. エンチャンテッドピース (Enchanted Peace — Meilland)
 *    HT (ハイブリッドティー) · 木立直立〜普通 · 樹高 1.2〜1.5m · 太枝・長節間 · 一輪咲き（切り花状！）
 */
function generateEnchantedPeaceArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202602);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#c2a082'); // sturdy woody HT cane base
  const midCaneCol = new THREE.Color('#d8e8c0'); // robust healthy green cane
  const htStemCol = new THREE.Color('#eaf8d4'); // strong bright green HT flowering stem
  const bronzeShootCol = new THREE.Color('#f4ccc0'); // Meilland bronze-reddish upper shoot tint!

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.36, 0);
  const leafScale = 0.96; // refined Meilland HT foliage proportional to calibrated 10 cm blooms!

  // Realistic winter-pruned Y-forked HT framework:
  // 2 inner/central proud canes + 4 surrounding upright canes -> graceful tapered stems
  // tapering cleanly into slender peduncles beneath 9 proud solitary exhibition blooms!
  const primaryCanes: {
    az: number;
    baseTilt: number;
    mainHeight: number;
    stage: 0 | 1 | 2 | 3;
    hero?: boolean;
    sideStem?: { azOffset: number; forkT: number; len: number; stage: 0 | 1 | 2 | 3; leanOut: number };
  }[] = [
    // Inner hero exhibition canes (fill center crown proudly!)
    {
      az: 0.55,
      baseTilt: 0.09,
      mainHeight: 8.6,
      stage: 3,
      hero: true,
      sideStem: { azOffset: -1.15, forkT: 0.32, len: 4.8, stage: 2, leanOut: 0.38 },
    },
    {
      az: 3.65,
      baseTilt: 0.12,
      mainHeight: 8.2,
      stage: 3,
    },
    // Outer strong upright HT canes (gentle organic S-curve, never ruler-straight!)
    {
      az: 0.12,
      baseTilt: 0.25,
      mainHeight: 7.8,
      stage: 3,
      sideStem: { azOffset: -0.58, forkT: 0.34, len: 4.1, stage: 2, leanOut: 0.44 },
    },
    {
      az: 1.68,
      baseTilt: 0.28,
      mainHeight: 7.4,
      stage: 2,
      sideStem: { azOffset: 0.56, forkT: 0.36, len: 3.7, stage: 1, leanOut: 0.42 },
    },
    {
      az: 3.12,
      baseTilt: 0.24,
      mainHeight: 8.0,
      stage: 3,
    },
    {
      az: 4.78,
      baseTilt: 0.27,
      mainHeight: 7.5,
      stage: 3,
      sideStem: { azOffset: 0.52, forkT: 0.35, len: 3.5, stage: 0, leanOut: 0.45 }, // sculptural pointed HT bud!
    },
  ];

  primaryCanes.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.22 + rng() * 0.16);

    const spread = Math.sin(spec.baseTilt) * spec.mainHeight;
    const h = Math.cos(spec.baseTilt) * spec.mainHeight;

    // Realistic woody lower winter-pruned trunk -> nodal slight kink -> slender tapered flowering neck
    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.14, -0.05, dz * 0.14));
    const p1 = p0
      .clone()
      .add(new THREE.Vector3(dx * spread * 0.54 + perpX * sway * 0.4, h * 0.3, dz * spread * 0.54 + perpZ * sway * 0.4));
    const p2 = p0
      .clone()
      .add(new THREE.Vector3(dx * spread * 0.84 - perpX * sway * 0.25, h * 0.66, dz * spread * 0.84 - perpZ * sway * 0.25));
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * spread * 0.96, h * 1.0, dz * spread * 0.96));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.076 + rng() * 0.011; // sturdy woody base tapering gracefully into a slender HT neck!
    const rTop = 0.024; // slender natural peduncle matching the flower receptacle!

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 24,
      radialSegs: 10,
      colorStart: woodyCol,
      colorEnd: htStemCol,
    });

    // Natural HT internodes climbing cleanly right up to the upper neck beneath the flower!
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.66,
      0.6,
      0.24,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.64,
      idx * 1.9,
      0.46,
      0.86
    );

    // Delicate 3-leaflet collar leaf framing the flower neck gracefully
    const neckPt = caneCurve.getPoint(0.92);
    const neckOut = new THREE.Vector3(dx, 0, dz).normalize();
    leaves.push({
      pos: neckPt.clone().addScaledVector(neckOut, rTop * 0.9),
      outDir: neckOut,
      pitch: -0.22,
      roll: (rng() - 0.5) * 0.18,
      scale: leafScale * 0.72,
      leaflets: 3,
      variantSeed: Math.floor(rng() * 10000),
    });

    // STRICTLY SOLITARY GRAND EXHIBITION BLOOM (一輪咲き!)
    const tipTan = caneCurve.getTangent(1).normalize();
    const outwardTilt = spec.baseTilt > 0.15 ? 0.34 : 0.14;
    const bloomDir = tipTan
      .clone()
      .add(new THREE.Vector3(dx * outwardTilt, 0.15, dz * outwardTilt))
      .normalize();

    flowers.push({
      pos: p3.clone(),
      dir: bloomDir,
      scale: 0.34 + rng() * 0.025, // ~10 cm grand HT exhibition bloom (calibrated 10 cm = 1.12 u!)
      stage: spec.stage,
      spin: rng() * Math.PI * 2,
      isHero: spec.hero,
    });

    // Secondary upright HT single-flower cane forking from winter-pruned node
    if (spec.sideStem) {
      const forkPt = caneCurve.getPoint(spec.sideStem.forkT);
      const sAz = spec.az + spec.sideStem.azOffset;
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = spec.sideStem.len;
      const lOut = spec.sideStem.leanOut;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * lOut * 0.72, sLen * 0.46, sz * sLen * lOut * 0.72));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * lOut, sLen * 0.92, sz * sLen * lOut));
      const sideCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.046,
        rEnd: 0.021,
        tubularSegs: 16,
        radialSegs: 9,
        colorStart: midCaneCol,
        colorEnd: bronzeShootCol,
      });

      populateShootNodes(
        sideCurve,
        0.046,
        0.021,
        0.62,
        0.34,
        0.22,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.56,
        idx * 2.8 + 0.7,
        0.48,
        0.82
      );

      const sNeckPt = sideCurve.getPoint(0.9);
      const sNeckOut = new THREE.Vector3(sx, 0, sz).normalize();
      leaves.push({
        pos: sNeckPt.clone().addScaledVector(sNeckOut, 0.02),
        outDir: sNeckOut,
        pitch: -0.24,
        roll: (rng() - 0.5) * 0.18,
        scale: leafScale * 0.68,
        leaflets: 3,
        variantSeed: Math.floor(rng() * 10000),
      });

      const sTan = sideCurve.getTangent(1).normalize();
      const sDir = sTan
        .clone()
        .add(new THREE.Vector3(sx * 0.28, 0.14, sz * 0.28))
        .normalize();

      flowers.push({
        pos: s2.clone(),
        dir: sDir,
        scale: spec.sideStem.stage === 0 ? 0.29 : 0.33 + rng() * 0.02,
        stage: spec.sideStem.stage,
        spin: rng() * Math.PI * 2,
      });
    }

    // Lush lower & mid vegetative shoots clothing the woody framework with glossy Meilland leaves
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.22 : 0.48;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? 0.72 : -0.88) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.85 : 1.55;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.46, vLen * 0.56, vz * vLen * 0.46)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.72, vLen * 0.96, vz * vLen * 0.72)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.038,
        rEnd: 0.018,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: htStemCol,
      });
      populateShootNodes(
        vegCurve,
        0.038,
        0.018,
        0.54,
        0.2,
        0.1,
        leafScale * 0.88,
        5,
        rng,
        leaves,
        thorns,
        0.34,
        idx * 3.3 + v * 2.1,
        0.45,
        0.78
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.92,
    rachisRadiusScale: 0.84,
    usesObelisk: false,
    totalHeight: 12.8,
    leafBaseLen: 0.78,
    leafBaseWidth: 0.48,
  };
}

/**
 * 3. クラバート (Krabat — Rosa Orientis Progressio)
 *    FL (フロリバンダ) · 木立直立タイプ · 樹高 0.9〜1.2m · 中節間 · 房咲き（細枝は単花〜2輪）
 */
function generateKrabatArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202603);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#be9c82');
  const midCaneCol = new THREE.Color('#d8e6c2');
  const youngShootCol = new THREE.Color('#e8f2cc');
  const pedicelCol = new THREE.Color('#e8b8b2'); // dark-crimson rose reddish upper pedicel flush

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.84;

  // Compact upright Floribunda framework so the calibrated 7-8 cm dark-velvet blooms
  // read generously and prominently across the whole bush silhouette!
  const caneSpecs = [
    { az: 0.6, tilt: 0.08, len: 6.3, mainCluster: 4, sideBloom: 2, hero: true },
    { az: 3.7, tilt: 0.12, len: 6.0, mainCluster: 4, sideBloom: 0, hero: false },
    { az: 0.15, tilt: 0.24, len: 5.7, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 1.72, tilt: 0.28, len: 5.4, mainCluster: 3, sideBloom: 2, hero: false },
    { az: 3.22, tilt: 0.23, len: 5.8, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 4.82, tilt: 0.27, len: 5.5, mainCluster: 3, sideBloom: 2, hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * 0.18;

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.12, -0.04, dz * 0.12));
    const p1 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.46 + perpX * sway * 0.4, hUp * 0.36, dz * rOut * 0.46 + perpZ * sway * 0.4));
    const p2 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.78 - perpX * sway * 0.25, hUp * 0.72, dz * rOut * 0.78 - perpZ * sway * 0.25));
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.92, hUp * 1.0, dz * rOut * 0.92));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.064 + rng() * 0.01;
    const rTop = 0.025;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 22,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    // Tidy compact FL internodes proportional to the refined foliage & blooms
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.48,
      0.44,
      0.24,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.55,
      idx * 1.85,
      0.46,
      0.82
    );

    // Rich upright Floribunda clusters with enough outward face tilt to display dark velvet stars!
    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.mainCluster,
      0.29,
      0.36,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale,
      spec.hero
    );

    if (spec.sideBloom > 0) {
      const forkPt = caneCurve.getPoint(0.44 + rng() * 0.12);
      const sAz = spec.az + (idx % 2 === 0 ? 0.58 : -0.58);
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = 2.25 + rng() * 0.4;

      const s1 = forkPt.clone().add(new THREE.Vector3(sx * sLen * 0.34, sLen * 0.52, sz * sLen * 0.34));
      const s2 = forkPt.clone().add(new THREE.Vector3(sx * sLen * 0.56, sLen * 0.92, sz * sLen * 0.56));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.036,
        rEnd: 0.021,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.036,
        0.021,
        0.44,
        0.22,
        0.22,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.44,
        idx * 2.9 + 1.1,
        0.48,
        0.76
      );

      addClusterInflorescence(
        subCurve,
        0.021,
        spec.sideBloom,
        0.275,
        0.4,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.9,
        false
      );
    }

    // Lush lower & mid vegetative shoots filling the upright silhouette
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.23 : 0.5;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? -0.68 : 0.78) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.35 : 1.12;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.4, vLen * 0.56, vz * vLen * 0.4)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.65, vLen * 0.94, vz * vLen * 0.65)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.03,
        rEnd: 0.015,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.03,
        0.015,
        0.38,
        0.14,
        0.08,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.28,
        idx * 2.2 + v * 2.8,
        0.45,
        0.72
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.88,
    rachisRadiusScale: 0.78,
    usesObelisk: false,
    totalHeight: 10.2,
    leafBaseLen: 0.62,
    leafBaseWidth: 0.4,
  };
}

/**
 * 4. クリスティアーナ (Herzogin Christiana — Kordes)
 *    S (つる性シュラブ) · 伸長 2.0〜3.0m · ホワイトオベリスク螺旋誘引（段差仕立て）· 中輪房咲き
 *    Modeled closely after the user's obelisk photo: lush verdant pillar tightly clothed in
 *    deep-green Kordes foliage and blushing pearl-pink deep-cup clusters, crowned by the clean
 *    white gothic spire & finial (plus one charming arching outer spray!).
 */
function generateChristianaObeliskArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202604);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];
  const ties: TiePlacement[] = [];

  const woodyCol = new THREE.Color('#c4a488');
  const caneGreenCol = new THREE.Color('#d8e8c4');
  const shootGreenCol = new THREE.Color('#ecfad4');
  const pedicelCol = new THREE.Color('#e8f2cc');

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.84;

  // 4 refined supple climber canes spiraled smoothly around the gothic obelisk (段差誘引!)
  const climberCanes = [
    { startAngle: 0.25, topY: 9.8, turns: 0.88, rBase: 0.068, heroAtIdx: -1 },
    { startAngle: 1.82, topY: 12.1, turns: 1.16, rBase: 0.074, heroAtIdx: 2 },
    { startAngle: 3.4, topY: 13.7, turns: 1.36, rBase: 0.078, heroAtIdx: -1 },
    { startAngle: 4.96, topY: 14.55, turns: 1.5, rBase: 0.072, heroAtIdx: -1 },
  ];

  const obeliskRingYs = [3.75, 6.25, 8.75, 11.2, 13.5];

  climberCanes.forEach((cane, cIdx) => {
    const pts: THREE.Vector3[] = [];
    const steps = 26;
    const yStart = crownBase.y;
    const ySpan = cane.topY - yStart;

    for (let s = 0; s <= steps; s++) {
      const f = s / steps;
      const y = yStart + f * ySpan;
      const outEase = Math.min(1, f * 4.5);
      const smoothOut = outEase * outEase * (3 - 2 * outEase);
      const targetR = getObeliskRadiusAtY(y) + 0.056 + Math.sin(f * Math.PI * 3 + cIdx) * 0.026;
      const r = lerp(0.13, targetR, smoothOut);
      const theta = cane.startAngle + f * cane.turns * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(theta) * r, y, Math.sin(theta) * r));
    }

    const caneCurve = new THREE.CatmullRomCurve3(pts);
    const rTop = 0.026;

    tubes.push({
      curve: caneCurve,
      rStart: cane.rBase,
      rEnd: rTop,
      tubularSegs: 42,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: caneGreenCol,
    });

    for (const ry of obeliskRingYs) {
      if (ry > yStart + 0.3 && ry < cane.topY - 0.25) {
        const fRing = (ry - yStart) / ySpan;
        const pRing = caneCurve.getPoint(fRing);
        const tRing = caneCurve.getTangent(fRing).normalize();
        ties.push({
          pos: pRing,
          tangent: tRing,
          radius: lerp(cane.rBase, rTop, fRing) + 0.022,
        });
      }
    }

    // Refined small-to-medium Kordes foliage balanced to 5-6 cm porcelain-blush cups!
    populateShootNodes(
      caneCurve,
      cane.rBase,
      rTop,
      0.46,
      0.44,
      0.22,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.48,
      cIdx * 1.5,
      0.66,
      0.72
    );

    // Abundant slender lateral flowering shoots hugging the obelisk pillar closely
    // plus ONE graceful longer arching spray on cane 2 for authentic botanical asymmetry!
    const lateralFracs =
      cIdx === 0
        ? [0.22, 0.48, 0.74, 0.97]
        : cIdx === 1
          ? [0.18, 0.39, 0.6, 0.8, 0.98]
          : cIdx === 2
            ? [0.2, 0.42, 0.64, 0.84, 0.98]
            : [0.18, 0.38, 0.58, 0.78, 0.97];

    lateralFracs.forEach((lf, lIdx) => {
      const origin = caneCurve.getPoint(lf);
      const radOut = new THREE.Vector3(origin.x, 0, origin.z).normalize();
      const perp = new THREE.Vector3(-radOut.z, 0, radOut.x);

      const isGracefulArch = cIdx === 2 && lIdx === 1;
      const shootLen = isGracefulArch ? 1.8 : 0.58 + rng() * 0.36;
      const sideBias = (rng() - 0.5) * 0.52;
      const outVec = radOut.clone().addScaledVector(perp, sideBias).normalize();

      const lift = isGracefulArch ? 0.52 : 0.72 + rng() * 0.32;
      const midPt = origin
        .clone()
        .addScaledVector(outVec, shootLen * 0.54)
        .add(new THREE.Vector3(0, shootLen * lift * 0.56, 0));
      const endPt = origin
        .clone()
        .addScaledVector(outVec, shootLen)
        .add(new THREE.Vector3(0, shootLen * lift * (isGracefulArch ? 0.62 : 0.88), 0));

      const sideCurve = new THREE.CatmullRomCurve3([origin, midPt, endPt]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.026,
        rEnd: 0.015,
        tubularSegs: 12,
        radialSegs: 7,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        sideCurve,
        0.026,
        0.015,
        0.3,
        0.12,
        0.14,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.24,
        cIdx * 4 + lIdx * 1.9,
        0.62,
        0.64
      );

      const clusterSize =
        isGracefulArch
          ? 4
          : origin.y > 11.5
            ? 4 + (rng() < 0.45 ? 1 : 0)
            : 3 + (rng() < 0.65 ? 1 : 0) + (lIdx === lateralFracs.length - 1 ? 1 : 0);

      addClusterInflorescence(
        sideCurve,
        0.015,
        clusterSize,
        0.23, // authentic 5-6 cm charming globular porcelain-and-blush Christiana blooms!
        0.46, // graceful outward-facing poise so rosy inner cups & white globes shine
        shootGreenCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.84,
        cIdx === 1 && lIdx === cane.heroAtIdx
      );
    });

    // Dense fine leafy axillary shoots clothing the obelisk pillar gracefully
    for (let k = 0; k < 6; k++) {
      const f = 0.1 + k * 0.15 + rng() * 0.05;
      const pt = caneCurve.getPoint(f);
      const rad = new THREE.Vector3(pt.x, 0, pt.z).normalize();
      const perp = new THREE.Vector3(-rad.z, 0, rad.x);
      const dir = rad.clone().addScaledVector(perp, (rng() - 0.5) * 1.1).normalize();
      const vLen = 0.46 + rng() * 0.36;
      const vCurve = new THREE.CatmullRomCurve3([
        pt,
        pt.clone().addScaledVector(dir, vLen * 0.55).add(new THREE.Vector3(0, 0.24, 0)),
        pt.clone().addScaledVector(dir, vLen).add(new THREE.Vector3(0, 0.38, 0)),
      ]);
      tubes.push({
        curve: vCurve,
        rStart: 0.022,
        rEnd: 0.012,
        tubularSegs: 8,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vCurve,
        0.022,
        0.012,
        0.24,
        0.08,
        0.05,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.16,
        cIdx * 7 + k * 2.1,
        0.65,
        0.6
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties,
    potSize: 'tenGo',
    crownScale: 0.86,
    rachisRadiusScale: 0.72,
    usesObelisk: true,
    totalHeight: 17.6,
    leafBaseLen: 0.56,
    leafBaseWidth: 0.35,
  };
}

/**
 * 5. 木花姫 さくや (Konohanahime Sakuya — Rosa Orientis Mini)
 *    Min (ミニチュアローズ) · 木立樹形（普通タイプ）· 樹高 0.3〜0.6m · 小中輪房咲き · 6号角深鉢
 *    Compact, finely branched bush clothed in spotless Type-0 miniature foliage and
 *    abundant sakura-pink high-centered pointed flower clusters brimming over a 6号角深鉢!
 */
function generateSakuyaArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202605);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#c6a68a');
  const midCaneCol = new THREE.Color('#daecc2');
  const youngShootCol = new THREE.Color('#eefcd8');
  const pedicelCol = new THREE.Color('#f2dfda'); // gentle rosy-green miniature pedicel

  const sixGoSoilY = POT_DIMENSIONS.sixGo.soilSurfaceY;
  const crownBase = new THREE.Vector3(0, sixGoSoilY + 0.16, 0);
  const leafScale = 0.8;
  const thornScale = 0.48;

  // 2 inner upright canes + 5 outer balanced miniature bush canes -> tidy, delicate compact dome
  const caneSpecs = [
    // Inner crown canes
    { az: 0.52, tilt: 0.12, len: 3.35, clusters: [4, 2], hero: true },
    { az: 3.68, tilt: 0.15, len: 3.18, clusters: [4], hero: false },
    // Outer neat miniature-bush canes (compact upright-normal habit, never sprawling)
    { az: 0.1, tilt: 0.42, len: 3.0, clusters: [4, 2], hero: false },
    { az: 1.36, tilt: 0.46, len: 2.82, clusters: [3, 2], hero: false },
    { az: 2.6, tilt: 0.4, len: 3.08, clusters: [4, 2], hero: false },
    { az: 3.86, tilt: 0.48, len: 2.78, clusters: [3, 2], hero: false },
    { az: 5.14, tilt: 0.44, len: 2.94, clusters: [4, 2], hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const wiggle = (rng() - 0.5) * 0.18;

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.07, -0.02, dz * 0.07));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.38 + perpX * wiggle * 0.4,
          hUp * 0.36,
          dz * rOut * 0.38 + perpZ * wiggle * 0.4
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.78 - perpX * wiggle * 0.3,
          hUp * 0.74,
          dz * rOut * 0.78 - perpZ * wiggle * 0.3
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.96, hUp * 1.04, dz * rOut * 0.96));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.034 + rng() * 0.006; // ultra-fine miniature-rose stems!
    const rTop = 0.016;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 18,
      radialSegs: 8,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    // Short miniature-rose internodes clothed in tiny slender leaflets!
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.26,
      0.24,
      0.14,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.42,
      idx * 1.75,
      0.48,
      thornScale
    );

    // Abundant small-medium (小中輪 4.5-5.5cm) sakura-pink clusters poised lightly upward & outward
    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.clusters[0],
      0.2,
      0.28,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale,
      spec.hero
    );

    // Secondary flowering lateral shoot (prolific multi-blooming miniature habit!)
    if (spec.clusters.length > 1) {
      const forkT = 0.42 + rng() * 0.14;
      const forkPt = caneCurve.getPoint(forkT);
      const sideAz = spec.az + (idx % 2 === 0 ? 0.64 : -0.64) + (rng() - 0.5) * 0.22;
      const sx = Math.cos(sideAz);
      const sz = Math.sin(sideAz);
      const sLen = 1.28 + rng() * 0.32;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.48, sLen * 0.5, sz * sLen * 0.48));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.82, sLen * 0.86, sz * sLen * 0.82));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.022,
        rEnd: 0.014,
        tubularSegs: 12,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.022,
        0.014,
        0.24,
        0.14,
        0.12,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.32,
        idx * 3.1 + 0.9,
        0.5,
        thornScale
      );

      addClusterInflorescence(
        subCurve,
        0.014,
        spec.clusters[1],
        0.185,
        0.32,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.9,
        false
      );
    }

    // Fine lower & mid leafy vegetative shoots creating a full, well-clothed miniature dome
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.52;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = spec.az + (v === 0 ? -0.82 : 0.92) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 0.85 : 0.72;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.54, vLen * 0.48, vz * vLen * 0.54)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.95, vLen * 0.84, vz * vLen * 0.95)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.018,
        rEnd: 0.01,
        tubularSegs: 9,
        radialSegs: 6,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.018,
        0.01,
        0.22,
        0.08,
        0.05,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.2,
        idx * 2.5 + v * 3.1,
        0.46,
        thornScale
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'sixGo',
    crownScale: 0.5,
    rachisRadiusScale: 0.52,
    usesObelisk: false,
    totalHeight: 5.7,
    leafBaseLen: 0.38,
    leafBaseWidth: 0.175, // delicate, tiny, slender miniature-rose leaflets!
    leafStyle: 'slender',
  };
}

/**
 * 6. ザ セレスティアル (The Celestial — Rosa Orientis Progressio)
 *    FL (フロリバンダ) · 木立横張りタイプ · 樹高 0.7〜0.8m · 短節間 · 中輪房咲き · 10号角深鉢
 *    Compact, broad, well-behaved spreading bush with tight internodes (枝が乱れにくい)
 *    and generous silver-wisteria jewel-petal clusters forming an ethereal low dome!
 */
function generateCelestialArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202406);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#bca08a');
  const midCaneCol = new THREE.Color('#d2e4c4');
  const youngShootCol = new THREE.Color('#e4f4d4');
  const pedicelCol = new THREE.Color('#dce2e4'); // cool silvery-green upper pedicel tint

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.82;

  // Compact low spreading FL mound so the calibrated 6.5-7.5 cm silver-wisteria jewel clusters
  // shine prominently across the whole canopy!
  const caneSpecs = [
    // Inner crown canes (low, balanced dome center)
    { az: 0.48, tilt: 0.18, len: 3.9, clusters: [4], hero: true },
    { az: 3.62, tilt: 0.22, len: 3.78, clusters: [4], hero: false },
    // Outer spreading horizontal-arching canes (signature 横張りタイプ!)
    { az: 0.02, tilt: 0.66, len: 3.7, clusters: [4, 2], hero: false },
    { az: 1.08, tilt: 0.7, len: 3.52, clusters: [4, 2], hero: false },
    { az: 2.12, tilt: 0.64, len: 3.78, clusters: [4, 2], hero: false },
    { az: 3.18, tilt: 0.72, len: 3.45, clusters: [3, 2], hero: false },
    { az: 4.24, tilt: 0.65, len: 3.68, clusters: [4, 2], hero: false },
    { az: 5.28, tilt: 0.68, len: 3.5, clusters: [4], hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const wiggle = (rng() - 0.5) * 0.22;

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.12, -0.04, dz * 0.12));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.4 + perpX * wiggle * 0.35,
          hUp * 0.42,
          dz * rOut * 0.4 + perpZ * wiggle * 0.35
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.78 - perpX * wiggle * 0.25,
          hUp * 0.8,
          dz * rOut * 0.78 - perpZ * wiggle * 0.25
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.98, hUp * 1.05, dz * rOut * 0.98));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.056 + rng() * 0.01;
    const rTop = 0.023;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 20,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    // Tight compact FL internodes proportional to the refined foliage & blooms
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.34,
      0.34,
      0.18,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.48,
      idx * 1.65,
      0.48,
      0.78
    );

    // Abundant medium-sized (中輪 6.5-7.5cm) silver-wisteria clusters
    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.clusters[0],
      0.245,
      0.32,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale,
      spec.hero
    );

    if (spec.clusters.length > 1) {
      const forkT = 0.42 + rng() * 0.14;
      const forkPt = caneCurve.getPoint(forkT);
      const sideAz = spec.az + (idx % 2 === 0 ? 0.56 : -0.56) + (rng() - 0.5) * 0.18;
      const sx = Math.cos(sideAz);
      const sz = Math.sin(sideAz);
      const sLen = 1.52 + rng() * 0.36;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.52, sLen * 0.46, sz * sLen * 0.52));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.88, sLen * 0.8, sz * sLen * 0.88));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.032,
        rEnd: 0.019,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.032,
        0.019,
        0.32,
        0.18,
        0.16,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.38,
        idx * 3.0 + 1.0,
        0.5,
        0.72
      );

      addClusterInflorescence(
        subCurve,
        0.019,
        spec.clusters[1],
        0.23,
        0.36,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.9,
        false
      );
    }

    // Lush compact vegetative shoots clothing the spreading bush dome
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.5;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = spec.az + (v === 0 ? -0.78 : 0.88) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 1.08 : 0.9;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.58, vLen * 0.44, vz * vLen * 0.58)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 1.02, vLen * 0.76, vz * vLen * 1.02)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.028,
        rEnd: 0.014,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.028,
        0.014,
        0.3,
        0.12,
        0.06,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.24,
        idx * 2.4 + v * 3.1,
        0.46,
        0.7
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.86,
    rachisRadiusScale: 0.76,
    usesObelisk: false,
    totalHeight: 8.1,
    leafBaseLen: 0.56,
    leafBaseWidth: 0.36,
  };
}

/**
 * 7. リリエンタール (Lilienthal — Rosa Orientis Progressio)
 *    S (シュラブ / 半つる性) · 伸長 1.5〜2.0m · ホワイトオベリスク螺旋誘引 · 中輪房咲き · 10号角深鉢
 *    Graceful, manageable shrub climber spiraled up a white gothic obelisk with airy arching
 *    wisteria-lilac clusters showcasing both semi-pointed doubles and fully opened rosettes!
 */
function generateLilienthalObeliskArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202409);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];
  const ties: TiePlacement[] = [];

  const woodyCol = new THREE.Color('#c0a288');
  const caneGreenCol = new THREE.Color('#d6e8c2');
  const shootGreenCol = new THREE.Color('#eaf8d4');
  const pedicelCol = new THREE.Color('#e4e0e8');

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.86;

  // 4 refined slender shrub canes spiraled gracefully around the gothic obelisk (段差誘引)
  const climberCanes = [
    { startAngle: 0.4, topY: 9.2, turns: 0.82, rBase: 0.07, heroAtIdx: -1 },
    { startAngle: 1.98, topY: 11.4, turns: 1.08, rBase: 0.076, heroAtIdx: 2 },
    { startAngle: 3.55, topY: 12.9, turns: 1.26, rBase: 0.08, heroAtIdx: -1 },
    { startAngle: 5.1, topY: 13.85, turns: 1.4, rBase: 0.074, heroAtIdx: -1 },
  ];

  const obeliskRingYs = [3.75, 6.25, 8.75, 11.2, 13.5];

  climberCanes.forEach((cane, cIdx) => {
    const pts: THREE.Vector3[] = [];
    const steps = 26;
    const yStart = crownBase.y;
    const ySpan = cane.topY - yStart;

    for (let s = 0; s <= steps; s++) {
      const f = s / steps;
      const y = yStart + f * ySpan;
      const outEase = Math.min(1, f * 4.5);
      const smoothOut = outEase * outEase * (3 - 2 * outEase);
      const targetR = getObeliskRadiusAtY(y) + 0.058 + Math.sin(f * Math.PI * 3 + cIdx) * 0.028;
      const r = lerp(0.13, targetR, smoothOut);
      const theta = cane.startAngle + f * cane.turns * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(theta) * r, y, Math.sin(theta) * r));
    }

    const caneCurve = new THREE.CatmullRomCurve3(pts);
    const rTop = 0.028;

    tubes.push({
      curve: caneCurve,
      rStart: cane.rBase,
      rEnd: rTop,
      tubularSegs: 40,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: caneGreenCol,
    });

    for (const ry of obeliskRingYs) {
      if (ry > yStart + 0.3 && ry < cane.topY - 0.25) {
        const fRing = (ry - yStart) / ySpan;
        const pRing = caneCurve.getPoint(fRing);
        const tRing = caneCurve.getTangent(fRing).normalize();
        ties.push({
          pos: pRing,
          tangent: tRing,
          radius: lerp(cane.rBase, rTop, fRing) + 0.022,
        });
      }
    }

    populateShootNodes(
      caneCurve,
      cane.rBase,
      rTop,
      0.48,
      0.44,
      0.22,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.48,
      cIdx * 1.6,
      0.66,
      0.74
    );

    // Graceful, buoyant slender lateral flowering shoots (evoking Lilienthal's soaring glider-wing silhouette!)
    const lateralFracs =
      cIdx === 0
        ? [0.3, 0.64, 0.96]
        : cIdx === 1
          ? [0.24, 0.52, 0.78, 0.97]
          : cIdx === 2
            ? [0.26, 0.54, 0.8, 0.98]
            : [0.22, 0.48, 0.74, 0.96];

    lateralFracs.forEach((lf, lIdx) => {
      const origin = caneCurve.getPoint(lf);
      const radOut = new THREE.Vector3(origin.x, 0, origin.z).normalize();
      const perp = new THREE.Vector3(-radOut.z, 0, radOut.x);

      const isWingSpray = (cIdx === 2 && lIdx === 1) || (cIdx === 3 && lIdx === 2);
      const shootLen = isWingSpray ? 1.65 : 0.68 + rng() * 0.38;
      const sideBias = (rng() - 0.5) * 0.54;
      const outVec = radOut.clone().addScaledVector(perp, sideBias).normalize();

      const lift = isWingSpray ? 0.54 : 0.78 + rng() * 0.3;
      const midPt = origin
        .clone()
        .addScaledVector(outVec, shootLen * 0.54)
        .add(new THREE.Vector3(0, shootLen * lift * 0.58, 0));
      const endPt = origin
        .clone()
        .addScaledVector(outVec, shootLen)
        .add(new THREE.Vector3(0, shootLen * lift * (isWingSpray ? 0.68 : 0.94), 0));

      const sideCurve = new THREE.CatmullRomCurve3([origin, midPt, endPt]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.028,
        rEnd: 0.017,
        tubularSegs: 12,
        radialSegs: 7,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        sideCurve,
        0.028,
        0.017,
        0.32,
        0.14,
        0.14,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.26,
        cIdx * 4 + lIdx * 1.9,
        0.62,
        0.68
      );

      const isVegOnly = origin.y < 5.3 && lIdx === 0 && cIdx % 2 === 0;
      if (!isVegOnly) {
        const clusterSize =
          isWingSpray ? 4 : origin.y > 11.8 ? 4 : lIdx === lateralFracs.length - 1 ? 4 : 3 + (rng() < 0.5 ? 1 : 0);

        addClusterInflorescence(
          sideCurve,
          0.017,
          clusterSize,
          0.28, // classic medium (中輪 7-8cm) wisteria blooms
          0.38,
          shootGreenCol,
          pedicelCol,
          rng,
          tubes,
          flowers,
          leaves,
          leafScale * 0.84,
          cIdx === 1 && lIdx === cane.heroAtIdx
        );
      }
    });

    // Dense short slender vegetative shoots clothing the obelisk pillar in spotless Type-0 foliage
    for (let k = 0; k < 5; k++) {
      const f = 0.12 + k * 0.17 + rng() * 0.05;
      const pt = caneCurve.getPoint(f);
      const rad = new THREE.Vector3(pt.x, 0, pt.z).normalize();
      const perp = new THREE.Vector3(-rad.z, 0, rad.x);
      const dir = rad.clone().addScaledVector(perp, (rng() - 0.5) * 1.05).normalize();
      const vLen = 0.48 + rng() * 0.36;
      const vCurve = new THREE.CatmullRomCurve3([
        pt,
        pt.clone().addScaledVector(dir, vLen * 0.55).add(new THREE.Vector3(0, 0.25, 0)),
        pt.clone().addScaledVector(dir, vLen).add(new THREE.Vector3(0, 0.4, 0)),
      ]);
      tubes.push({
        curve: vCurve,
        rStart: 0.024,
        rEnd: 0.013,
        tubularSegs: 8,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vCurve,
        0.024,
        0.013,
        0.26,
        0.08,
        0.05,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.18,
        cIdx * 7 + k * 2.1,
        0.65,
        0.64
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties,
    potSize: 'tenGo',
    crownScale: 0.88,
    rachisRadiusScale: 0.76,
    usesObelisk: true,
    totalHeight: 17.6,
    leafBaseLen: 0.62,
    leafBaseWidth: 0.39,
  };
}

/**
 * 8. ピエール ドゥ ロンサール (Pierre de Ronsard / Eden Rose 85 — Meilland)
 *    CL (つるバラ) · 伸長 2.5〜3.5m · オベリスク螺旋誘引（段差仕立て）· 大輪 1〜3輪咲き
 *    Vigorous thick climbing canes spiraled around the gothic obelisk, draped with generous
 *    arching laterals bearing heavy, nodding large creamy-ivory & carmine-rose deep cups!
 */
function generatePierreDeRonsardObeliskArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(198508);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];
  const ties: TiePlacement[] = [];

  const woodyCol = new THREE.Color('#c2a082');
  const caneGreenCol = new THREE.Color('#d6e6c0');
  const shootGreenCol = new THREE.Color('#eaf8d2');
  const pedicelCol = new THREE.Color('#ecdcc8');

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.36, 0);
  const leafScale = 1.08;

  // 4 sturdy vigorous Meilland climbing canes spiraled around the gothic obelisk (段差誘引)
  const climberCanes = [
    { startAngle: 0.42, topY: 10.6, turns: 0.92, rBase: 0.116, heroAtIdx: -1 },
    { startAngle: 2.02, topY: 12.6, turns: 1.18, rBase: 0.126, heroAtIdx: 2 },
    { startAngle: 3.58, topY: 14.1, turns: 1.38, rBase: 0.132, heroAtIdx: -1 },
    { startAngle: 5.14, topY: 15.05, turns: 1.54, rBase: 0.122, heroAtIdx: -1 },
  ];

  const obeliskRingYs = [3.75, 6.25, 8.75, 11.2, 13.5];

  climberCanes.forEach((cane, cIdx) => {
    const pts: THREE.Vector3[] = [];
    const steps = 26;
    const yStart = crownBase.y;
    const ySpan = cane.topY - yStart;

    for (let s = 0; s <= steps; s++) {
      const f = s / steps;
      const y = yStart + f * ySpan;
      const outEase = Math.min(1, f * 4.5);
      const smoothOut = outEase * outEase * (3 - 2 * outEase);
      const targetR = getObeliskRadiusAtY(y) + 0.072 + Math.sin(f * Math.PI * 3 + cIdx) * 0.032;
      const r = lerp(0.15, targetR, smoothOut);
      const theta = cane.startAngle + f * cane.turns * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(theta) * r, y, Math.sin(theta) * r));
    }

    const caneCurve = new THREE.CatmullRomCurve3(pts);
    const rTop = 0.054;

    tubes.push({
      curve: caneCurve,
      rStart: cane.rBase,
      rEnd: rTop,
      tubularSegs: 42,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: caneGreenCol,
    });

    for (const ry of obeliskRingYs) {
      if (ry > yStart + 0.3 && ry < cane.topY - 0.25) {
        const fRing = (ry - yStart) / ySpan;
        const pRing = caneCurve.getPoint(fRing);
        const tRing = caneCurve.getTangent(fRing).normalize();
        ties.push({
          pos: pRing,
          tangent: tRing,
          radius: lerp(cane.rBase, rTop, fRing) + 0.026,
        });
      }
    }

    // Lush substantial 5-leaflet climber foliage clothing the spiraled canes
    populateShootNodes(
      caneCurve,
      cane.rBase,
      rTop,
      0.54,
      0.5,
      0.26,
      leafScale * 1.0,
      5,
      rng,
      leaves,
      thorns,
      0.55,
      cIdx * 1.55,
      0.68
    );

    // Abundant arching flowering laterals cascading lushly from lower tower to crown (Photo 1!)
    const lateralFracs =
      cIdx === 0
        ? [0.14, 0.34, 0.55, 0.76, 0.96]
        : cIdx === 1
          ? [0.14, 0.31, 0.48, 0.65, 0.82, 0.97]
          : cIdx === 2
            ? [0.16, 0.33, 0.5, 0.67, 0.84, 0.98]
            : [0.14, 0.3, 0.46, 0.63, 0.79, 0.93, 0.99];

    lateralFracs.forEach((lf, lIdx) => {
      const origin = caneCurve.getPoint(lf);
      const radOut = new THREE.Vector3(origin.x, 0, origin.z).normalize();
      const perp = new THREE.Vector3(-radOut.z, 0, radOut.x);

      const isGracefulArch = (cIdx === 2 && lIdx === 1) || (cIdx === 3 && lIdx === 2);
      const shootLen = isGracefulArch ? 1.85 : 0.72 + rng() * 0.44;
      const sideBias = (rng() - 0.5) * 0.48;
      const outVec = radOut.clone().addScaledVector(perp, sideBias).normalize();

      // Arching curve that lifts smoothly and bows gently under the opulent bloom clusters
      const lift = isGracefulArch ? 0.5 : 0.68 + rng() * 0.28;
      const midPt = origin
        .clone()
        .addScaledVector(outVec, shootLen * 0.54)
        .add(new THREE.Vector3(0, shootLen * lift * 0.66, 0));
      const endPt = origin
        .clone()
        .addScaledVector(outVec, shootLen)
        .add(new THREE.Vector3(0, shootLen * lift * (isGracefulArch ? 0.48 : 0.78), 0));

      const sideCurve = new THREE.CatmullRomCurve3([origin, midPt, endPt]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.048,
        rEnd: 0.032,
        tubularSegs: 12,
        radialSegs: 7,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        sideCurve,
        0.048,
        0.032,
        0.34,
        0.14,
        0.16,
        leafScale * 0.94,
        5,
        rng,
        leaves,
        thorns,
        0.32,
        cIdx * 4 + lIdx * 1.9,
        0.64
      );

      // Luxurious 2..4 bloom antique sprays cascading down the obelisk pillar (Photo 1!)
      const clusterSize =
        isGracefulArch
          ? 3
          : lIdx === lateralFracs.length - 1
            ? 3 + (rng() < 0.45 ? 1 : 0)
            : 2 + (rng() < 0.65 ? 1 : 0);

      addClusterInflorescence(
        sideCurve,
        0.032,
        clusterSize,
        0.41, // opulent大輪 (10-12cm) Pierre de Ronsard blooms!
        0.54, // romantic outward-facing nod showcasing the warm rose-pink chalice
        shootGreenCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.88,
        cIdx === 1 && lIdx === cane.heroAtIdx
      );
    });

    // Dense leafy axillary shoots clothing the wrought-iron tower naturally (Photo 1!)
    for (let k = 0; k < 7; k++) {
      const f = 0.08 + k * 0.13 + rng() * 0.04;
      const pt = caneCurve.getPoint(f);
      const rad = new THREE.Vector3(pt.x, 0, pt.z).normalize();
      const perp = new THREE.Vector3(-rad.z, 0, rad.x);
      const dir = rad.clone().addScaledVector(perp, (rng() - 0.5) * 1.05).normalize();
      const vLen = 0.58 + rng() * 0.48;
      const vCurve = new THREE.CatmullRomCurve3([
        pt,
        pt.clone().addScaledVector(dir, vLen * 0.55).add(new THREE.Vector3(0, 0.3, 0)),
        pt.clone().addScaledVector(dir, vLen).add(new THREE.Vector3(0, 0.46, 0)),
      ]);
      tubes.push({
        curve: vCurve,
        rStart: 0.038,
        rEnd: 0.022,
        tubularSegs: 8,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vCurve,
        0.038,
        0.022,
        0.3,
        0.1,
        0.06,
        leafScale * 0.96,
        5,
        rng,
        leaves,
        thorns,
        0.2,
        cIdx * 7 + k * 2.1,
        0.65
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties,
    potSize: 'tenGo',
    crownScale: 1.04,
    rachisRadiusScale: 1.04,
    usesObelisk: true,
    totalHeight: 17.8,
    leafBaseLen: 0.92,
    leafBaseWidth: 0.59,
  };
}

/**
 * Adds a true Rosa multiflora pyramidal panicle (円錐花序) at the tip of a flowering lateral:
 * a multi-tiered conical spray of 11..15 tiny single white flowers & pointed ovoid buds
 * fanning out on delicate branching pedicels above 5- and 7-leaflet meadow-green foliage!
 */
function addPanicleInflorescence(
  shootCurve: THREE.CatmullRomCurve3,
  shootTipRadius: number,
  bloomCount: number,
  baseFlowerScale: number,
  shootColor: THREE.Color,
  pedicelColor: THREE.Color,
  rng: () => number,
  tubes: TubeSpec[],
  flowers: FlowerPlacement[],
  leaves: CompoundLeafPlacement[],
  leafScale: number,
  isHeroPanicle = false
): void {
  const tipPos = shootCurve.getPoint(1);
  const tipTan = shootCurve.getTangent(1).normalize();

  const outward = new THREE.Vector3(tipPos.x, 0, tipPos.z);
  const radialDist = outward.length();
  if (radialDist > 0.08) outward.divideScalar(radialDist);
  else outward.set(0, 0, 1);

  const axisDir = tipTan
    .clone()
    .addScaledVector(outward, 0.28)
    .add(new THREE.Vector3(0, 0.55, 0))
    .normalize();

  const panicleHeight = lerp(0.58, 0.92, clamp01((bloomCount - 8) / 8));
  const apexPt = tipPos.clone().addScaledVector(axisDir, panicleHeight);
  const midAxisPt = tipPos
    .clone()
    .addScaledVector(axisDir, panicleHeight * 0.52)
    .addScaledVector(outward, 0.06);
  const axisCurve = new THREE.CatmullRomCurve3([tipPos.clone(), midAxisPt, apexPt]);

  tubes.push({
    curve: axisCurve,
    rStart: shootTipRadius * 0.9,
    rEnd: shootTipRadius * 0.45,
    tubularSegs: 8,
    radialSegs: 6,
    colorStart: shootColor,
    colorEnd: pedicelColor,
  });

  const collarOut = outward.clone();
  if (collarOut.lengthSq() > 1e-4) collarOut.normalize();
  leaves.push({
    pos: tipPos.clone(),
    outDir: collarOut,
    pitch: -0.34,
    roll: (rng() - 0.5) * 0.24,
    scale: leafScale * 0.82,
    leaflets: 5,
    variantSeed: Math.floor(rng() * 10000),
  });

  const apexFaceDir = axisDir.clone().addScaledVector(outward, 0.32).normalize();
  flowers.push({
    pos: apexPt.clone(),
    dir: apexFaceDir,
    scale: baseFlowerScale * (1.02 + rng() * 0.06),
    stage: 3,
    spin: rng() * Math.PI * 2,
    isHero: isHeroPanicle,
  });

  const upRef = Math.abs(axisDir.y) > 0.92 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
  const basisX = new THREE.Vector3().crossVectors(axisDir, upRef).normalize();
  const basisZ = new THREE.Vector3().crossVectors(axisDir, basisX).normalize();

  const sideTotal = Math.max(1, bloomCount - 1);
  const goldenStep = 2.39996;
  const phase0 = rng() * Math.PI * 2;

  for (let i = 0; i < sideTotal; i++) {
    const frac = (i + 0.35) / sideTotal;
    const attachT = clamp01(lerp(0.08, 0.88, frac) + (rng() - 0.5) * 0.06);
    const startPt = axisCurve.getPoint(attachT);

    const az = phase0 + i * goldenStep + (rng() - 0.5) * 0.24;
    const radDir = basisX
      .clone()
      .multiplyScalar(Math.cos(az))
      .addScaledVector(basisZ, Math.sin(az))
      .normalize();

    const coneRadius = lerp(0.56, 0.22, Math.pow(frac, 0.85)) * (0.88 + rng() * 0.24);
    const rise = lerp(0.22, 0.14, frac) + (rng() - 0.5) * 0.07;

    const endPt = startPt
      .clone()
      .addScaledVector(radDir, coneRadius)
      .addScaledVector(axisDir, rise);

    const midPt = startPt
      .clone()
      .lerp(endPt, 0.52)
      .addScaledVector(radDir, coneRadius * 0.14)
      .add(new THREE.Vector3(0, -0.03, 0));

    const pedCurve = new THREE.CatmullRomCurve3([startPt, midPt, endPt]);
    tubes.push({
      curve: pedCurve,
      rStart: shootTipRadius * 0.62,
      rEnd: shootTipRadius * 0.4,
      tubularSegs: 6,
      radialSegs: 5,
      colorStart: shootColor,
      colorEnd: pedicelColor,
    });

    const fDir = radDir
      .clone()
      .multiplyScalar(0.54)
      .addScaledVector(axisDir, 0.68)
      .addScaledVector(outward, 0.26);
    fDir.y = Math.max(0.18, fDir.y);
    fDir.normalize();

    const roll = rng();
    const stage: 0 | 1 | 2 | 3 =
      roll < 0.18 ? 0 : roll < 0.38 ? 1 : roll < 0.72 ? 2 : 3;
    const scaleFactor = stage === 0 ? 0.84 : stage === 1 ? 0.92 : 0.96 + rng() * 0.1;

    flowers.push({
      pos: endPt,
      dir: fDir,
      scale: baseFlowerScale * scaleFactor,
      stage,
      spin: rng() * Math.PI * 2,
    });
  }
}

/**
 * 9. ノイバラ (Rosa multiflora / 野茨)
 *    Sp (野生原種 · つる性シュラブ / ランブラー) · 自然樹形（弓なり枝垂れ）· 10号角深鉢
 */
function generateNoibaraArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(510009);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#bc9e80');
  const caneGreenCol = new THREE.Color('#dcecc0');
  const shootGreenCol = new THREE.Color('#eefcd2');
  const pedicelCol = new THREE.Color('#eaf4c8');

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.32, 0);
  const leafScale = 0.94;
  const flowerScale = 0.12;
  // Bold, fierce wild-rose hooked prickles scaled proportionally to branch thickness!
  const thornScale = 1.48;

  const archingCanes = [
    { az: 0.42, reach: 3.1, peakH: 8.6, tipDrop: 0.85, rBase: 0.082, hero: true, laterals: [0.46, 0.72, 0.96] },
    { az: 3.56, reach: 3.3, peakH: 8.1, tipDrop: 1.0, rBase: 0.08, hero: false, laterals: [0.44, 0.7, 0.96] },
    { az: 0.05, reach: 5.1, peakH: 6.8, tipDrop: 1.65, rBase: 0.076, hero: false, laterals: [0.38, 0.64, 0.94] },
    { az: 1.1, reach: 4.8, peakH: 6.4, tipDrop: 1.55, rBase: 0.072, hero: false, laterals: [0.4, 0.68, 0.95] },
    { az: 2.15, reach: 5.3, peakH: 7.0, tipDrop: 1.75, rBase: 0.078, hero: false, laterals: [0.36, 0.62, 0.94] },
    { az: 3.18, reach: 4.7, peakH: 6.2, tipDrop: 1.5, rBase: 0.072, hero: false, laterals: [0.42, 0.69, 0.95] },
    { az: 4.25, reach: 5.2, peakH: 6.9, tipDrop: 1.7, rBase: 0.076, hero: false, laterals: [0.38, 0.65, 0.94] },
    { az: 5.32, reach: 4.6, peakH: 6.1, tipDrop: 1.45, rBase: 0.07, hero: false, laterals: [0.42, 0.7, 0.95] },
  ];

  archingCanes.forEach((cane, cIdx) => {
    const dx = Math.cos(cane.az);
    const dz = Math.sin(cane.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (cIdx % 2 === 0 ? 1 : -1) * (0.28 + rng() * 0.24);

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.12, -0.04, dz * 0.12));
    const p1 = p0.clone().add(
      new THREE.Vector3(
        dx * cane.reach * 0.26 + perpX * sway * 0.45,
        cane.peakH * 0.54,
        dz * cane.reach * 0.26 + perpZ * sway * 0.45
      )
    );
    const p2 = p0.clone().add(
      new THREE.Vector3(
        dx * cane.reach * 0.64 - perpX * sway * 0.2,
        cane.peakH * 0.96,
        dz * cane.reach * 0.64 - perpZ * sway * 0.2
      )
    );
    const p3 = p0.clone().add(
      new THREE.Vector3(
        dx * cane.reach * 0.92 + perpX * sway * 0.3,
        cane.peakH - cane.tipDrop * 0.45,
        dz * cane.reach * 0.92 + perpZ * sway * 0.3
      )
    );
    const p4 = p0.clone().add(
      new THREE.Vector3(
        dx * cane.reach * 1.08,
        cane.peakH - cane.tipDrop,
        dz * cane.reach * 1.08
      )
    );

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3, p4]);
    const rTop = 0.026;

    tubes.push({
      curve: caneCurve,
      rStart: cane.rBase,
      rEnd: rTop,
      tubularSegs: 26,
      radialSegs: 8,
      colorStart: woodyCol,
      colorEnd: caneGreenCol,
    });

    populateShootNodes(
      caneCurve,
      cane.rBase,
      rTop,
      0.56,
      0.48,
      0.24,
      leafScale,
      7,
      rng,
      leaves,
      thorns,
      0.95,
      cIdx * 1.65,
      0.52,
      thornScale
    );

    // Extra fierce internodal wild-rose hooked thorns arming the arching canes!
    const extraThornCount = 16;
    for (let et = 0; et < extraThornCount; et++) {
      const tPos = lerp(0.06, 0.92, (et + 0.3 + rng() * 0.4) / extraThornCount);
      const tPt = caneCurve.getPoint(tPos);
      const tTan = caneCurve.getTangent(tPos).normalize();
      const ref = Math.abs(tTan.y) > 0.94 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
      const o1 = new THREE.Vector3().crossVectors(tTan, ref).normalize();
      const o2 = new THREE.Vector3().crossVectors(tTan, o1).normalize();
      const ang = cIdx * 2.1 + et * 2.4 + (rng() - 0.5) * 0.6;
      const tRad = o1
        .clone()
        .multiplyScalar(Math.cos(ang))
        .addScaledVector(o2, Math.sin(ang))
        .normalize();
      const rHere = lerp(cane.rBase, rTop, tPos);
      thorns.push({
        pos: tPt.clone().addScaledVector(tRad, rHere * 0.84),
        radialDir: tRad,
        upAxis: tTan.clone(),
        scale: lerp(1.65, 0.78, tPos) * (0.85 + rng() * 0.3),
      });
    }

    cane.laterals.forEach((lf, lIdx) => {
      const origin = caneCurve.getPoint(lf);
      const isTip = lIdx === cane.laterals.length - 1;

      if (isTip) {
        addPanicleInflorescence(
          caneCurve,
          rTop,
          12 + Math.floor(rng() * 4),
          flowerScale,
          shootGreenCol,
          pedicelCol,
          rng,
          tubes,
          flowers,
          leaves,
          leafScale * 0.9,
          false
        );
        return;
      }

      const sideBias = (lIdx % 2 === 0 ? 1 : -1) * (0.45 + rng() * 0.35);
      const outDir = new THREE.Vector3(
        dx + perpX * sideBias,
        0,
        dz + perpZ * sideBias
      ).normalize();
      const sLen = 1.15 + rng() * 0.52;

      const s1 = origin
        .clone()
        .addScaledVector(outDir, sLen * 0.45)
        .add(new THREE.Vector3(0, sLen * 0.62, 0));
      const s2 = origin
        .clone()
        .addScaledVector(outDir, sLen * 0.88)
        .add(new THREE.Vector3(0, sLen * 0.96, 0));

      const latCurve = new THREE.CatmullRomCurve3([origin, s1, s2]);
      tubes.push({
        curve: latCurve,
        rStart: 0.036,
        rEnd: 0.022,
        tubularSegs: 10,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        latCurve,
        0.036,
        0.022,
        0.4,
        0.18,
        0.16,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.65,
        cIdx * 3.7 + lIdx * 2.1,
        0.54,
        thornScale * 0.56
      );

      const isHero = cane.hero && lIdx === 1;
      addPanicleInflorescence(
        latCurve,
        0.022,
        isHero ? 15 : 11 + Math.floor(rng() * 4),
        flowerScale,
        shootGreenCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.88,
        isHero
      );
    });

    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.2 : 0.36;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = cane.az + (v === 0 ? -0.78 : 0.84) * (cIdx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 1.85 : 1.55;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.54, vLen * 0.5, vz * vLen * 0.54)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen, vLen * 0.72, vz * vLen)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.034,
        rEnd: 0.016,
        tubularSegs: 9,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vegCurve,
        0.034,
        0.016,
        0.44,
        0.16,
        0.08,
        leafScale * 0.96,
        7,
        rng,
        leaves,
        thorns,
        0.52,
        cIdx * 2.9 + v * 3.4,
        0.48,
        thornScale * 0.52
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.94,
    rachisRadiusScale: 0.78,
    usesObelisk: false,
    totalHeight: 13.4,
    leafBaseLen: 0.58,
    leafBaseWidth: 0.225, // slender wild-rose 7-leaflet silhouette!
    thornStyle: 'wildHooked',
    leafStyle: 'slender',
  };
}

/**
 * Densely populates Rosa rugosa's signature straight needle prickles & bristles
 * all around a cane spline (トゲだらけの枝).
 */
function populateDenseNeedlePrickles(
  curve: THREE.CatmullRomCurve3,
  rStart: number,
  rEnd: number,
  spacing: number,
  startDist: number,
  endMargin: number,
  rng: () => number,
  thorns: ThornPlacement[],
  scaleMult = 1.0
): void {
  const len = curve.getLength();
  if (len <= startDist + endMargin + 0.08) return;
  const usable = len - startDist - endMargin;
  const count = Math.max(4, Math.round(usable / spacing));
  const goldenStep = 2.39996;
  const phase0 = rng() * Math.PI * 2;

  for (let i = 0; i < count; i++) {
    const frac = (i + 0.25 + rng() * 0.5) / count;
    const t = Math.max(0.04, Math.min(0.95, (startDist + frac * usable) / len));
    const pt = curve.getPoint(t);
    const tan = curve.getTangent(t).normalize();
    const ref = Math.abs(tan.y) > 0.94 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
    const o1 = new THREE.Vector3().crossVectors(tan, ref).normalize();
    const o2 = new THREE.Vector3().crossVectors(tan, o1).normalize();
    const ang = phase0 + i * goldenStep * 1.45 + (rng() - 0.5) * 0.6;
    const radDir = o1
      .clone()
      .multiplyScalar(Math.cos(ang))
      .addScaledVector(o2, Math.sin(ang))
      .normalize();
    const rHere = lerp(rStart, rEnd, t);
    const isMajor = rng() < 0.3;
    const sc = (isMajor ? 0.85 + rng() * 0.48 : 0.38 + rng() * 0.42) * scaleMult;

    thorns.push({
      pos: pt.clone().addScaledVector(radDir, rHere * 0.86),
      radialDir: radDir,
      upAxis: tan.clone(),
      scale: sc,
    });
  }
}

/**
 * 10. ハマナス (Rosa rugosa / 浜茄子・玫瑰)
 *     Sp (日本原種 · 耐寒性落葉低木シュラブ) · 自然樹形（株立ちこんもりブッシュ）·
 *     大輪一重咲き（1〜3輪）· 7〜9枚ちりめんツヤ葉 · 密生する針状トゲ · 10号角深鉢
 */
function generateHamanasuArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(610010);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  // Sturdy, downy olive-tan mature stems transitioning to bright coastal green young shoots
  const woodyCol = new THREE.Color('#c2a586');
  const caneGreenCol = new THREE.Color('#d2e2b8');
  const shootGreenCol = new THREE.Color('#e4f2c8');
  const pedicelCol = new THREE.Color('#e0e6bc');

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 1.04;
  // Normalized head diameter ~2.72 units -> scale 0.33 gives authentic ~8 cm large single bloom!
  const flowerScale = 0.33;
  const needleScale = 1.12;

  // Vigorous multi-stemmed coastal suckering shrub (株立ち状の強健なブッシュ樹形):
  // 2 inner sturdy upright canes + 6 outer gently spreading canes forming a full rounded mound
  const caneSpecs: {
    az: number;
    tilt: number;
    len: number;
    mainBlooms: 1 | 2 | 3;
    sideBlooms: 0 | 1 | 2;
    hero: boolean;
  }[] = [
    // Inner crown canes filling the center naturally
    { az: 0.48, tilt: 0.14, len: 7.4, mainBlooms: 3, sideBlooms: 2, hero: true },
    { az: 3.62, tilt: 0.18, len: 7.1, mainBlooms: 2, sideBlooms: 1, hero: false },
    // Outer sturdy spreading shrub canes (balanced natural wild bush!)
    { az: 0.08, tilt: 0.44, len: 6.8, mainBlooms: 3, sideBlooms: 1, hero: false },
    { az: 1.12, tilt: 0.48, len: 6.4, mainBlooms: 2, sideBlooms: 2, hero: false },
    { az: 2.18, tilt: 0.42, len: 6.9, mainBlooms: 3, sideBlooms: 1, hero: false },
    { az: 3.2, tilt: 0.5, len: 6.3, mainBlooms: 2, sideBlooms: 1, hero: false },
    { az: 4.28, tilt: 0.45, len: 6.7, mainBlooms: 3, sideBlooms: 2, hero: false },
    { az: 5.34, tilt: 0.47, len: 6.5, mainBlooms: 2, sideBlooms: 1, hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.22 + rng() * 0.2);

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.18, -0.04, dz * 0.18));
    const p1 = p0.clone().add(
      new THREE.Vector3(
        dx * rOut * 0.36 + perpX * sway * 0.45,
        hUp * 0.36,
        dz * rOut * 0.36 + perpZ * sway * 0.45
      )
    );
    const p2 = p0.clone().add(
      new THREE.Vector3(
        dx * rOut * 0.76 - perpX * sway * 0.25,
        hUp * 0.74,
        dz * rOut * 0.76 - perpZ * sway * 0.25
      )
    );
    const p3 = p0.clone().add(
      new THREE.Vector3(dx * rOut * 0.98, hUp * 1.02, dz * rOut * 0.98)
    );

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.095 + rng() * 0.016; // stout woody Rosa rugosa canes!
    const rTop = 0.044;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 22,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: shootGreenCol,
    });

    // Dense 7- & 9-leaflet glossy rugose foliage climbing right up beneath the blooms!
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.52,
      0.52,
      0.16,
      leafScale,
      idx % 2 === 0 ? 9 : 7,
      rng,
      leaves,
      thorns,
      0.0, // handled by dense needle prickle generator below!
      idx * 1.72,
      0.5
    );

    // Signature Rosa rugosa bristling straight needle prickles along the entire cane!
    populateDenseNeedlePrickles(
      caneCurve,
      rBase,
      rTop,
      0.19,
      0.35,
      0.24,
      rng,
      thorns,
      needleScale
    );

    // Terminal 1-3 flowered cluster (ハマナスらしい枝先1〜3輪の大輪一重咲き!)
    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.mainBlooms,
      flowerScale,
      0.34,
      shootGreenCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale * 0.92,
      spec.hero
    );

    // Secondary flowering lateral shoot bearing 1..2 crimson-magenta blossoms/buds
    if (spec.sideBlooms > 0) {
      const forkT = 0.44 + rng() * 0.14;
      const forkPt = caneCurve.getPoint(forkT);
      const sideAz = spec.az + (idx % 2 === 0 ? 0.64 : -0.64) + (rng() - 0.5) * 0.22;
      const sx = Math.cos(sideAz);
      const sz = Math.sin(sideAz);
      const sLen = 2.05 + rng() * 0.55;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.48, sLen * 0.52, sz * sLen * 0.48));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.84, sLen * 0.88, sz * sLen * 0.84));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.056,
        rEnd: 0.036,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        subCurve,
        0.056,
        0.036,
        0.44,
        0.2,
        0.14,
        leafScale * 0.94,
        7,
        rng,
        leaves,
        thorns,
        0.0,
        idx * 3.1 + 0.9,
        0.52
      );

      populateDenseNeedlePrickles(
        subCurve,
        0.056,
        0.036,
        0.24,
        0.16,
        0.22,
        rng,
        thorns,
        needleScale * 0.85
      );

      addClusterInflorescence(
        subCurve,
        0.036,
        spec.sideBlooms,
        flowerScale * 0.96,
        0.38,
        shootGreenCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.88,
        false
      );
    }

    // Lush lower & mid leafy vegetative shoots creating a dense coastal thicket mound!
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.22 : 0.5;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = spec.az + (v === 0 ? -0.82 : 0.9) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 1.85 : 1.5;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.52, vLen * 0.5, vz * vLen * 0.52)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.92, vLen * 0.82, vz * vLen * 0.92)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.048,
        rEnd: 0.024,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vegCurve,
        0.048,
        0.024,
        0.44,
        0.16,
        0.08,
        leafScale * 0.96,
        7,
        rng,
        leaves,
        thorns,
        0.0,
        idx * 2.6 + v * 3.1,
        0.48
      );
      populateDenseNeedlePrickles(
        vegCurve,
        0.048,
        0.024,
        0.28,
        0.12,
        0.1,
        rng,
        thorns,
        needleScale * 0.78
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 1.06,
    rachisRadiusScale: 1.05,
    usesObelisk: false,
    totalHeight: 12.6,
    leafBaseLen: 0.62,
    leafBaseWidth: 0.42,
    thornStyle: 'needle',
    leafStyle: 'rugose',
  };
}

/**
 * 11. シルクロード (Silk Road — Rosa Orientis Progressio, 2022)
 *     S (横張りシュラブ / つる仕立て適性) · 伸長 1.5〜2.5m · オベリスク螺旋誘引 ·
 *     短ステムで構造物に沿って咲く小中輪ロゼット房咲き · 丸っこい小葉照り葉 · 10号角深鉢
 */
function generateSilkRoadObeliskArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(720011);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];
  const ties: TiePlacement[] = [];

  const woodyCol = new THREE.Color('#c0a288');
  const caneGreenCol = new THREE.Color('#d2e4be');
  const shootGreenCol = new THREE.Color('#e6f4ce');
  const pedicelCol = new THREE.Color('#f0dec8'); // subtle warm peach-green upper pedicel

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.96;

  // 4 supple climbing-shrub canes spiraled neatly around the wrought-iron gothic obelisk (段差誘引)
  const climberCanes = [
    { startAngle: 0.35, topY: 9.4, turns: 0.85, rBase: 0.094, heroAtIdx: -1 },
    { startAngle: 1.92, topY: 11.6, turns: 1.1, rBase: 0.104, heroAtIdx: 2 },
    { startAngle: 3.48, topY: 13.1, turns: 1.28, rBase: 0.108, heroAtIdx: -1 },
    { startAngle: 5.05, topY: 14.0, turns: 1.42, rBase: 0.102, heroAtIdx: -1 },
  ];

  const obeliskRingYs = [3.75, 6.25, 8.75, 11.2, 13.5];

  climberCanes.forEach((cane, cIdx) => {
    const pts: THREE.Vector3[] = [];
    const steps = 26;
    const yStart = crownBase.y;
    const ySpan = cane.topY - yStart;

    for (let s = 0; s <= steps; s++) {
      const f = s / steps;
      const y = yStart + f * ySpan;
      const outEase = Math.min(1, f * 4.5);
      const smoothOut = outEase * outEase * (3 - 2 * outEase);
      const targetR = getObeliskRadiusAtY(y) + 0.062 + Math.sin(f * Math.PI * 3 + cIdx) * 0.028;
      const r = lerp(0.14, targetR, smoothOut);
      const theta = cane.startAngle + f * cane.turns * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(theta) * r, y, Math.sin(theta) * r));
    }

    const caneCurve = new THREE.CatmullRomCurve3(pts);
    const rTop = 0.04;

    tubes.push({
      curve: caneCurve,
      rStart: cane.rBase,
      rEnd: rTop,
      tubularSegs: 40,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: caneGreenCol,
    });

    for (const ry of obeliskRingYs) {
      if (ry > yStart + 0.3 && ry < cane.topY - 0.25) {
        const fRing = (ry - yStart) / ySpan;
        const pRing = caneCurve.getPoint(fRing);
        const tRing = caneCurve.getTangent(fRing).normalize();
        ties.push({
          pos: pRing,
          tangent: tRing,
          radius: lerp(cane.rBase, rTop, fRing) + 0.024,
        });
      }
    }

    // Lush compact rounded Type-0 foliage clothing the supple spiraled canes
    populateShootNodes(
      caneCurve,
      cane.rBase,
      rTop,
      0.46,
      0.44,
      0.22,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.48,
      cIdx * 1.6,
      0.66,
      0.85
    );

    // Signature Silk Road SHORT flowering laterals (ステムが短くオベリスクに沿ってびっしり咲く!)
    const lateralFracs =
      cIdx === 0
        ? [0.18, 0.42, 0.68, 0.95]
        : cIdx === 1
          ? [0.16, 0.36, 0.56, 0.76, 0.96]
          : cIdx === 2
            ? [0.15, 0.34, 0.52, 0.72, 0.88, 0.98]
            : [0.16, 0.35, 0.54, 0.74, 0.9, 0.98];

    lateralFracs.forEach((lf, lIdx) => {
      const origin = caneCurve.getPoint(lf);
      const radOut = new THREE.Vector3(origin.x, 0, origin.z).normalize();
      const perp = new THREE.Vector3(-radOut.z, 0, radOut.x);

      // Short, tidy stems hugging the obelisk cleanly with sturdy upright flower necks!
      const shootLen = 0.52 + rng() * 0.32;
      const sideBias = (rng() - 0.5) * 0.5;
      const outVec = radOut.clone().addScaledVector(perp, sideBias).normalize();

      const lift = 0.74 + rng() * 0.28;
      const midPt = origin
        .clone()
        .addScaledVector(outVec, shootLen * 0.52)
        .add(new THREE.Vector3(0, shootLen * lift * 0.58, 0));
      const endPt = origin
        .clone()
        .addScaledVector(outVec, shootLen)
        .add(new THREE.Vector3(0, shootLen * lift * 0.94, 0));

      const sideCurve = new THREE.CatmullRomCurve3([origin, midPt, endPt]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.036,
        rEnd: 0.024,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        sideCurve,
        0.036,
        0.024,
        0.26,
        0.1,
        0.1,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.24,
        cIdx * 4 + lIdx * 1.9,
        0.62,
        0.78
      );

      // Prolific small-to-medium (小中輪) orange -> coral-pink rosette sprays (3..5 blooms per cluster!)
      const clusterSize =
        lIdx === lateralFracs.length - 1
          ? 4 + (rng() < 0.45 ? 1 : 0)
          : 3 + (rng() < 0.55 ? 1 : 0);

      addClusterInflorescence(
        sideCurve,
        0.024,
        clusterSize,
        0.225, // charming small-to-medium (小中輪 5.5-6.5cm) intricate rosette blooms!
        0.24, // sturdy upright flower neck (花首がしっかりして下垂れしにくい!)
        shootGreenCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.88,
        cIdx === 1 && lIdx === cane.heroAtIdx
      );
    });

    // Dense short rounded-leaf axillary shoots clothing the obelisk pillar healthily
    for (let k = 0; k < 7; k++) {
      const f = 0.08 + k * 0.13 + rng() * 0.04;
      const pt = caneCurve.getPoint(f);
      const rad = new THREE.Vector3(pt.x, 0, pt.z).normalize();
      const perp = new THREE.Vector3(-rad.z, 0, rad.x);
      const dir = rad.clone().addScaledVector(perp, (rng() - 0.5) * 1.05).normalize();
      const vLen = 0.48 + rng() * 0.38;
      const vCurve = new THREE.CatmullRomCurve3([
        pt,
        pt.clone().addScaledVector(dir, vLen * 0.54).add(new THREE.Vector3(0, 0.26, 0)),
        pt.clone().addScaledVector(dir, vLen).add(new THREE.Vector3(0, 0.42, 0)),
      ]);
      tubes.push({
        curve: vCurve,
        rStart: 0.032,
        rEnd: 0.018,
        tubularSegs: 8,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vCurve,
        0.032,
        0.018,
        0.24,
        0.08,
        0.05,
        leafScale * 0.96,
        5,
        rng,
        leaves,
        thorns,
        0.16,
        cIdx * 7 + k * 2.1,
        0.64,
        0.75
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties,
    potSize: 'tenGo',
    crownScale: 0.98,
    rachisRadiusScale: 0.88,
    usesObelisk: true,
    totalHeight: 17.6,
    leafBaseLen: 0.56,
    leafBaseWidth: 0.48, // width / length = 0.86 -> unmistakably cute rounded Silk Road leaflets!
    leafStyle: 'rounded',
  };
}

/**
 * 12. シャルール (Chaleur — Rosa Orientis Progressio)
 *     FL (フロリバンダ) · 木立横張りタイプ · 樹高 0.9〜1.2m · 中輪房咲き · 10号角深鉢
 *     Dramatic polychromatic spreading bush showcasing ALL 6 simultaneous transformation
 *     stages in one living plant:
 *       - Stage 0: Deep fiery crimson-red tight buds on slender raised pedicels
 *       - Stage 1: Glowing golden-yellow / tangerine-orange & fiery coral-red pointed-tip cups
 *       - Stage 2: Warm apricot-coral-pink ruffled mid-blooms
 *       - Stage 3: Deep saturated berry-magenta / crimson-rose dense ruffled pompons (centerpiece!)
 *       - Stage 4: Vibrant bright rose-pink fluffy ruffled pompons
 *       - Stage 5: Airy, frothy soft powdery blush-pink / pastel lilac-pink fully opened pompons
 */
function generateChaleurArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202612);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#c09e82');
  const midCaneCol = new THREE.Color('#d2e4be');
  const youngShootCol = new THREE.Color('#e6f4ce');
  const reddishShootCol = new THREE.Color('#e6c4b8'); // warm reddish-bronze upper shoot flush!

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.88;

  /** Adds a Chaleur polychromatic corymb cluster with explicit stage composition. */
  const addChaleurCluster = (
    shootCurve: THREE.CatmullRomCurve3,
    shootTipRadius: number,
    stageList: (0 | 1 | 2 | 3 | 4 | 5)[],
    baseFlowerScale: number,
    nodStrength: number,
    isHeroCluster: boolean
  ) => {
    const tipPos = shootCurve.getPoint(1);
    const tipTan = shootCurve.getTangent(1).normalize();

    const outward = new THREE.Vector3(tipPos.x, 0, tipPos.z);
    const radialDist = outward.length();
    if (radialDist > 0.08) outward.divideScalar(radialDist);
    else outward.set(0, 0, 1);

    const outerDisplayTilt = Math.min(1, radialDist / 2.6) * nodStrength;
    const kingDir = tipTan.clone().addScaledVector(outward, outerDisplayTilt * 0.78);
    kingDir.y = Math.max(0.2, kingDir.y);
    kingDir.normalize();

    const kingStage = stageList[0];
    const kingScaleMul = kingStage >= 3 ? 1.1 : kingStage === 1 ? 1.04 : 1.02;
    const faceForwardBias = isHeroCluster ? new THREE.Vector3(0.14, 0.12, 0.68) : new THREE.Vector3();
    const heroKingDir = kingDir.clone().add(faceForwardBias).normalize();
    flowers.push({
      pos: tipPos.clone(),
      dir: heroKingDir,
      scale: baseFlowerScale * kingScaleMul * (0.98 + rng() * 0.08),
      stage: kingStage,
      spin: rng() * Math.PI * 2,
      isHero: isHeroCluster,
    });

    const sideStages = stageList.slice(1);
    if (sideStages.length === 0) return;

    const upRef = Math.abs(tipTan.y) > 0.92 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
    const basisX = new THREE.Vector3().crossVectors(tipTan, upRef).normalize();
    const basisZ = new THREE.Vector3().crossVectors(tipTan, basisX).normalize();
    const baseAngle = rng() * Math.PI * 2;
    const minClearDist = baseFlowerScale * 2.28;

    sideStages.forEach((st, i) => {
      const az = baseAngle + (i / sideStages.length) * Math.PI * 2 + (rng() - 0.5) * 0.36;
      const attachT = Math.max(0.5, Math.min(0.86, lerp(0.62, 0.84, i / Math.max(1, sideStages.length)) - rng() * 0.05));
      const startPt = shootCurve.getPoint(attachT);

      const radialDir = basisX
        .clone()
        .multiplyScalar(Math.cos(az))
        .addScaledVector(basisZ, Math.sin(az))
        .normalize();

      // Slender raised buds poke gracefully above the cluster just like real Chaleur!
      const isRaisedBud = st === 0;
      const spreadDist = minClearDist * (isRaisedBud ? 0.72 + rng() * 0.34 : 0.92 + rng() * 0.24);
      const heightOffset = isRaisedBud
        ? (0.42 + rng() * 0.42) * baseFlowerScale * 2.2
        : lerp(-0.24, 0.2, rng()) * baseFlowerScale * 1.4;

      const endPt = tipPos
        .clone()
        .addScaledVector(radialDir, spreadDist)
        .add(new THREE.Vector3(0, heightOffset, 0));

      const midPt = startPt
        .clone()
        .lerp(endPt, 0.5)
        .addScaledVector(radialDir, spreadDist * 0.18)
        .add(new THREE.Vector3(0, isRaisedBud ? 0.12 : -0.04, 0));

      const pedicelCurve = new THREE.CatmullRomCurve3([startPt, midPt, endPt]);
      tubes.push({
        curve: pedicelCurve,
        rStart: shootTipRadius * 0.8,
        rEnd: shootTipRadius * (isRaisedBud ? 0.56 : 0.64),
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: youngShootCol,
        colorEnd: reddishShootCol,
      });

      if (i < 2) {
        const bractOut = radialDir.clone();
        bractOut.y = 0;
        if (bractOut.lengthSq() > 1e-4) bractOut.normalize();
        leaves.push({
          pos: startPt.clone(),
          outDir: bractOut,
          pitch: -0.26,
          roll: (rng() - 0.5) * 0.22,
          scale: leafScale * 0.72,
          leaflets: 3,
          variantSeed: Math.floor(rng() * 10000),
        });
      }

      const pedTan = pedicelCurve.getTangent(1).normalize();
      const fDir = pedTan
        .clone()
        .addScaledVector(radialDir, isRaisedBud ? 0.14 : 0.34 + nodStrength * 0.34)
        .addScaledVector(outward, isRaisedBud ? 0.08 : outerDisplayTilt * 0.38);
      fDir.y = Math.max(isRaisedBud ? 0.68 : 0.14, fDir.y);
      fDir.normalize();

      const scaleFactor =
        st === 0 ? 0.88 : st === 1 ? 1.03 : st === 2 ? 1.02 : st >= 4 ? 1.06 : 1.05;

      flowers.push({
        pos: endPt,
        dir: fDir,
        scale: baseFlowerScale * scaleFactor * (0.94 + rng() * 0.12),
        stage: st,
        spin: rng() * Math.PI * 2,
      });
    });
  };

  // Graceful wide horizontal-spreading FL canes (木立横張りタイプ — wider than tall, airy bouquet!)
  // Stage assignments crafted so from EVERY angle (front, 3/4, back, top) the viewer sees
  // fiery red buds, glowing orange-coral cups, warm coral-pink mid blooms, deep magenta pompons,
  // bright rose-pink pompons, AND soft powdery blush-pink late pompons!
  const caneSpecs: {
    az: number;
    tilt: number;
    len: number;
    mainStages: (0 | 1 | 2 | 3 | 4 | 5)[];
    sideStages?: (0 | 1 | 2 | 3 | 4 | 5)[];
    hero: boolean;
  }[] = [
    // Inner crown canes — top-center iconic deep vivid crimson-magenta pompon facing viewer + fiery buds!
    {
      az: 1.48,
      tilt: 0.16,
      len: 5.5,
      mainStages: [3, 0, 2, 1],
      sideStages: [1, 0],
      hero: true,
    },
    {
      az: 4.45,
      tilt: 0.22,
      len: 5.2,
      mainStages: [4, 2, 1, 0],
      sideStages: [3, 0],
      hero: false,
    },
    // Outer wide arching spreading canes (横張りタイプ: wide radiant bouquet silhouette!)
    // Front-right: glowing golden-tangerine & coral-red early cups + warm coral-pink!
    {
      az: 0.42,
      tilt: 0.72,
      len: 5.1,
      mainStages: [1, 2, 0, 1],
      sideStages: [5, 0], // soft powdery pink mature pompon arching low-right!
      hero: false,
    },
    // Front-center-left: soft powdery pastel pink pompon foreground + fiery orange cup!
    {
      az: 1.65,
      tilt: 0.68,
      len: 4.5,
      mainStages: [5, 1, 2],
      sideStages: [1, 0],
      hero: false,
    },
    // Left spreading wing: big bright rose-pink ruffled pompon + glowing orange cup & tall buds!
    {
      az: 2.72,
      tilt: 0.76,
      len: 5.3,
      mainStages: [4, 1, 0, 2],
      sideStages: [1, 0],
      hero: false,
    },
    // Back-left arching cane: deep magenta pompon + orange cup + coral mid!
    {
      az: 3.74,
      tilt: 0.7,
      len: 5.0,
      mainStages: [3, 1, 2, 0],
      sideStages: [5, 2],
      hero: false,
    },
    // Back-right wide cane: bright pink pompon + coral-pink + fiery buds!
    {
      az: 4.84,
      tilt: 0.74,
      len: 5.2,
      mainStages: [4, 2, 0, 1],
      sideStages: [3, 0],
      hero: false,
    },
    // Far-right arching sweep: fiery orange-coral cup showcase + powdery pink lower bloom!
    {
      az: 5.82,
      tilt: 0.78,
      len: 5.0,
      mainStages: [1, 3, 0],
      sideStages: [2, 5],
      hero: false,
    },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const wiggle = (rng() - 0.5) * 0.34;

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.13, -0.04, dz * 0.13));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.36 + perpX * wiggle * 0.4,
          hUp * 0.44,
          dz * rOut * 0.36 + perpZ * wiggle * 0.4
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.78 - perpX * wiggle * 0.3,
          hUp * 0.84,
          dz * rOut * 0.78 - perpZ * wiggle * 0.3
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 1.06, hUp * 1.02, dz * rOut * 1.06));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.068 + rng() * 0.014;
    const rTop = 0.028;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 20,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.42,
      0.44,
      0.22,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.48,
      idx * 1.65,
      0.48,
      0.84
    );

    addChaleurCluster(
      caneCurve,
      rTop,
      spec.mainStages,
      0.275,
      0.42,
      spec.hero
    );

    // Secondary arching flowering fork
    if (spec.sideStages) {
      const forkT = 0.4 + rng() * 0.14;
      const forkPt = caneCurve.getPoint(forkT);
      const sideAz = spec.az + (idx % 2 === 0 ? 0.56 : -0.56) + (rng() - 0.5) * 0.2;
      const sx = Math.cos(sideAz);
      const sz = Math.sin(sideAz);
      const sLen = 2.0 + rng() * 0.55;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.56, sLen * 0.44, sz * sLen * 0.56));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.98, sLen * 0.72, sz * sLen * 0.98));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.042,
        rEnd: 0.024,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.042,
        0.024,
        0.4,
        0.2,
        0.2,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.38,
        idx * 3.1 + 1.1,
        0.5,
        0.78
      );

      addChaleurCluster(
        subCurve,
        0.024,
        spec.sideStages,
        0.26,
        0.46,
        false
      );
    }

    // Lush Type-0 foliage shoots clothing the lower & inner spreading bush body
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.5;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = spec.az + (v === 0 ? -0.78 : 0.88) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 1.48 : 1.24;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.58, vLen * 0.44, vz * vLen * 0.58)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 1.02, vLen * 0.72, vz * vLen * 1.02)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.036,
        rEnd: 0.018,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: v === 1 ? reddishShootCol : youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.036,
        0.018,
        0.36,
        0.14,
        0.06,
        leafScale * 0.94,
        5,
        rng,
        leaves,
        thorns,
        0.24,
        idx * 2.4 + v * 3.1,
        0.46,
        0.74
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.94,
    rachisRadiusScale: 0.86,
    usesObelisk: false,
    totalHeight: 10.6,
    leafBaseLen: 0.72,
    leafBaseWidth: 0.46,
  };
}

/**
 * 13. シムサラビン！(Simsalabim! — Kordes, ADR / Nectargarden)
 *     FL (フロリバンダ) · コンパクト横張り木立 (樹高 0.7〜1.0m) · 中輪一重〜半八重の多花房咲き · 10号角深鉢
 *     Compact, bushy, glossy dark-emerald floribunda crowned with generous 5-7 bloom bouquets
 *     of magical irregular red-and-white striped flowers & pointed striped buds!
 */
function generateSimsalabimArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(20230519);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#b89a7e');
  const midCaneCol = new THREE.Color('#c8e0b4');
  const youngShootCol = new THREE.Color('#d8efc2');
  const pedicelCol = new THREE.Color('#cfe4b8');

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.88;

  /** Adds a lush Kordes Simsalabim! bouquet cluster showcasing all 6 striped stages. */
  const addSimsalabimCluster = (
    shootCurve: THREE.CatmullRomCurve3,
    shootTipRadius: number,
    stageList: (0 | 1 | 2 | 3 | 4 | 5)[],
    baseFlowerScale: number,
    nodStrength: number,
    isHeroCluster: boolean
  ) => {
    const tipPos = shootCurve.getPoint(1);
    const tipTan = shootCurve.getTangent(1).normalize();

    const outward = new THREE.Vector3(tipPos.x, 0, tipPos.z);
    const radialDist = outward.length();
    if (radialDist > 0.08) outward.divideScalar(radialDist);
    else outward.set(0, 0, 1);

    const outerDisplayTilt = Math.min(1, radialDist / 2.4) * nodStrength;
    const kingDir = tipTan.clone().addScaledVector(outward, outerDisplayTilt * 0.76);
    kingDir.y = Math.max(0.24, kingDir.y);
    kingDir.normalize();

    const kingStage = stageList[0];
    const faceForwardBias = isHeroCluster ? new THREE.Vector3(0.14, 0.16, 0.64) : new THREE.Vector3();
    const heroKingDir = kingDir.clone().add(faceForwardBias).normalize();
    flowers.push({
      pos: tipPos.clone(),
      dir: heroKingDir,
      scale: baseFlowerScale * (1.02 + rng() * 0.07),
      stage: kingStage,
      spin: rng() * Math.PI * 2,
      isHero: isHeroCluster,
    });

    const sideStages = stageList.slice(1);
    if (sideStages.length === 0) return;

    const upRef = Math.abs(tipTan.y) > 0.92 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
    const basisX = new THREE.Vector3().crossVectors(tipTan, upRef).normalize();
    const basisZ = new THREE.Vector3().crossVectors(tipTan, basisX).normalize();
    const baseAngle = rng() * Math.PI * 2;
    const minClearDist = baseFlowerScale * 1.88;

    sideStages.forEach((st, i) => {
      const az = baseAngle + (i / sideStages.length) * Math.PI * 2 + (rng() - 0.5) * 0.34;
      const attachT = Math.max(
        0.52,
        Math.min(0.86, lerp(0.62, 0.84, i / Math.max(1, sideStages.length)) - rng() * 0.05)
      );
      const startPt = shootCurve.getPoint(attachT);

      const radialDir = basisX
        .clone()
        .multiplyScalar(Math.cos(az))
        .addScaledVector(basisZ, Math.sin(az))
        .normalize();

      const isBud = st === 0;
      const spreadDist = minClearDist * (isBud ? 0.72 + rng() * 0.28 : 0.88 + rng() * 0.22);
      const heightOffset = isBud
        ? (0.28 + rng() * 0.32) * baseFlowerScale * 1.9
        : lerp(-0.2, 0.18, rng()) * baseFlowerScale * 1.3;

      const endPt = tipPos
        .clone()
        .addScaledVector(radialDir, spreadDist)
        .add(new THREE.Vector3(0, heightOffset, 0));

      const midPt = startPt
        .clone()
        .lerp(endPt, 0.5)
        .addScaledVector(radialDir, spreadDist * 0.16)
        .add(new THREE.Vector3(0, isBud ? 0.08 : -0.03, 0));

      const pedicelCurve = new THREE.CatmullRomCurve3([startPt, midPt, endPt]);
      tubes.push({
        curve: pedicelCurve,
        rStart: shootTipRadius * 0.78,
        rEnd: shootTipRadius * (isBud ? 0.54 : 0.62),
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: youngShootCol,
        colorEnd: pedicelCol,
      });

      if (i < 2) {
        const bractOut = radialDir.clone();
        bractOut.y = 0;
        if (bractOut.lengthSq() > 1e-4) bractOut.normalize();
        leaves.push({
          pos: startPt.clone(),
          outDir: bractOut,
          pitch: -0.24,
          roll: (rng() - 0.5) * 0.2,
          scale: leafScale * 0.7,
          leaflets: 3,
          variantSeed: Math.floor(rng() * 10000),
        });
      }

      const pedTan = pedicelCurve.getTangent(1).normalize();
      const fDir = pedTan
        .clone()
        .addScaledVector(radialDir, isBud ? 0.16 : 0.34 + nodStrength * 0.32)
        .addScaledVector(outward, isBud ? 0.08 : outerDisplayTilt * 0.38);
      fDir.y = Math.max(isBud ? 0.62 : 0.18, fDir.y);
      fDir.normalize();

      const scaleFactor = st === 0 ? 0.8 : st === 1 ? 0.94 : 1.0;

      flowers.push({
        pos: endPt,
        dir: fDir,
        scale: baseFlowerScale * scaleFactor * (0.94 + rng() * 0.12),
        stage: st,
        spin: rng() * Math.PI * 2,
      });
    });
  };

  // Compact, well-branched spreading FL bush (樹高 ~0.85m, wide dome of glossy dark leaves + joyful striped bouquets!)
  const caneSpecs: {
    az: number;
    tilt: number;
    len: number;
    mainStages: (0 | 1 | 2 | 3 | 4 | 5)[];
    sideStages?: (0 | 1 | 2 | 3 | 4 | 5)[];
    hero: boolean;
  }[] = [
    // Inner crown bouquets — showcase full red/white contrast & pink splashes right at center-front!
    {
      az: 1.44,
      tilt: 0.18,
      len: 4.85,
      mainStages: [3, 2, 5, 4, 1, 0],
      sideStages: [2, 4, 0],
      hero: true,
    },
    {
      az: 4.48,
      tilt: 0.24,
      len: 4.65,
      mainStages: [5, 3, 2, 4, 0],
      sideStages: [4, 1, 0],
      hero: false,
    },
    // Outer compact spreading FL canes forming a rich floriferous dome
    {
      az: 0.44,
      tilt: 0.66,
      len: 4.55,
      mainStages: [2, 5, 3, 1, 0],
      sideStages: [4, 2, 0],
      hero: false,
    },
    {
      az: 1.68,
      tilt: 0.62,
      len: 4.15,
      mainStages: [4, 3, 5, 1, 0],
      sideStages: [2, 5, 0],
      hero: false,
    },
    {
      az: 2.74,
      tilt: 0.68,
      len: 4.6,
      mainStages: [5, 2, 4, 3, 0],
      sideStages: [3, 1, 0],
      hero: false,
    },
    {
      az: 3.76,
      tilt: 0.64,
      len: 4.45,
      mainStages: [3, 4, 2, 5, 0],
      sideStages: [5, 1, 0],
      hero: false,
    },
    {
      az: 4.86,
      tilt: 0.68,
      len: 4.55,
      mainStages: [2, 4, 5, 1, 0],
      sideStages: [3, 4, 0],
      hero: false,
    },
    {
      az: 5.84,
      tilt: 0.7,
      len: 4.4,
      mainStages: [4, 5, 2, 3, 0],
      sideStages: [2, 1, 0],
      hero: false,
    },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const wiggle = (rng() - 0.5) * 0.3;

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.13, -0.04, dz * 0.13));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.36 + perpX * wiggle * 0.4,
          hUp * 0.44,
          dz * rOut * 0.36 + perpZ * wiggle * 0.4
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.78 - perpX * wiggle * 0.3,
          hUp * 0.84,
          dz * rOut * 0.78 - perpZ * wiggle * 0.3
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 1.04, hUp * 1.02, dz * rOut * 1.04));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.064 + rng() * 0.012;
    const rTop = 0.025;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 18,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.38,
      0.4,
      0.2,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.42,
      idx * 1.65,
      0.48,
      0.8
    );

    addSimsalabimCluster(caneCurve, rTop, spec.mainStages, 0.345, 0.38, spec.hero);

    if (spec.sideStages) {
      const forkT = 0.4 + rng() * 0.14;
      const forkPt = caneCurve.getPoint(forkT);
      const sideAz = spec.az + (idx % 2 === 0 ? 0.56 : -0.56) + (rng() - 0.5) * 0.2;
      const sx = Math.cos(sideAz);
      const sz = Math.sin(sideAz);
      const sLen = 1.82 + rng() * 0.46;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.56, sLen * 0.44, sz * sLen * 0.56));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.98, sLen * 0.74, sz * sLen * 0.98));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.038,
        rEnd: 0.022,
        tubularSegs: 12,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.038,
        0.022,
        0.36,
        0.18,
        0.18,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.32,
        idx * 3.1 + 1.1,
        0.5,
        0.74
      );

      addSimsalabimCluster(subCurve, 0.022, spec.sideStages, 0.325, 0.42, false);
    }

    // Lush glossy dark-emerald foliage shoots filling out the compact Kordes bush!
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.48;
      const lowPt = caneCurve.getPoint(fT);
      const vegAz = spec.az + (v === 0 ? -0.78 : 0.88) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vegAz);
      const vz = Math.sin(vegAz);
      const vLen = v === 0 ? 1.38 : 1.15;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.58, vLen * 0.44, vz * vLen * 0.58)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 1.0, vLen * 0.72, vz * vLen * 1.0)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.034,
        rEnd: 0.017,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.034,
        0.017,
        0.34,
        0.12,
        0.06,
        leafScale * 0.95,
        5,
        rng,
        leaves,
        thorns,
        0.22,
        idx * 2.4 + v * 3.1,
        0.46,
        0.72
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.92,
    rachisRadiusScale: 0.86,
    usesObelisk: false,
    totalHeight: 9.8,
    leafBaseLen: 0.74,
    leafBaseWidth: 0.48,
  };
}

/**
 * 14. オマージュ ア バルバラ (Hommage à Barbara — Delbard, 2004 / DELchifrou)
 *     FL (フロリバンダ) · コンパクト木立性ブッシュ · 樹高 0.8〜1.0m · 株全体を覆う多花性房咲き
 *     ・肉厚で濃い緑の半照り〜マット葉、枝・節まわりに多めの硬質なトゲ
 */
function generateHommageABarbaraArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(202614);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#bc9b80');
  const midCaneCol = new THREE.Color('#d2e2bc');
  const youngShootCol = new THREE.Color('#e4f0c8');
  const pedicelCol = new THREE.Color('#e2b0ae'); // subtle burgundy flush on pedicels

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.88;

  // Compact, well-rounded floriferous Delbard bush (~0.9m tall) covered generously
  // in wavy crimson-and-black velvet bouquets!
  const caneSpecs = [
    // Inner crown canes creating a full, lush rounded dome
    { az: 0.52, tilt: 0.14, len: 5.55, mainCluster: 4, sideBloom: 2, hero: true },
    { az: 3.68, tilt: 0.18, len: 5.35, mainCluster: 4, sideBloom: 2, hero: false },
    // Outer semi-spreading sturdy canes wrapping the whole bush in blooms
    { az: 0.04, tilt: 0.48, len: 5.15, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 1.28, tilt: 0.54, len: 4.9, mainCluster: 3, sideBloom: 2, hero: false },
    { az: 2.48, tilt: 0.46, len: 5.2, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 3.82, tilt: 0.56, len: 4.85, mainCluster: 3, sideBloom: 2, hero: false },
    { az: 5.06, tilt: 0.5, len: 5.05, mainCluster: 4, sideBloom: 2, hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.16 + rng() * 0.1);

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.13, -0.04, dz * 0.13));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.4 + perpX * sway * 0.4,
          hUp * 0.4,
          dz * rOut * 0.4 + perpZ * sway * 0.4
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.78 - perpX * sway * 0.28,
          hUp * 0.78,
          dz * rOut * 0.78 - perpZ * sway * 0.28
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.96, hUp * 1.02, dz * rOut * 0.96));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.068 + rng() * 0.011;
    const rTop = 0.028;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 20,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    // Abundant characteristic Hommage à Barbara thorns (high thornDensity = 0.90!)
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.42,
      0.42,
      0.22,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.9,
      idx * 1.75,
      0.48,
      0.92
    );

    // Extra internodal thorns along lower-mid canes reflecting Barbara's thorny stems
    for (let th = 0; th < 4; th++) {
      const tt = 0.18 + th * 0.17 + rng() * 0.06;
      const tPt = caneCurve.getPoint(tt);
      const tTan = caneCurve.getTangent(tt).normalize();
      const tAng = idx * 2.1 + th * 2.4 + rng() * 0.8;
      const ref = Math.abs(tTan.y) > 0.95 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
      const o1 = new THREE.Vector3().crossVectors(tTan, ref).normalize();
      const o2 = new THREE.Vector3().crossVectors(tTan, o1).normalize();
      const tRad = o1
        .clone()
        .multiplyScalar(Math.cos(tAng))
        .addScaledVector(o2, Math.sin(tAng))
        .normalize();
      const rHere = lerp(rBase, rTop, tt);
      thorns.push({
        pos: tPt.clone().addScaledVector(tRad, rHere * 0.86),
        radialDir: tRad,
        upAxis: tTan.clone(),
        scale: lerp(0.82, 1.2, Math.min(1, rHere / 0.08)) * 0.86,
      });
    }

    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.mainCluster,
      0.295,
      0.38,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale,
      spec.hero
    );

    if (spec.sideBloom > 0) {
      const forkPt = caneCurve.getPoint(0.42 + rng() * 0.12);
      const sAz = spec.az + (idx % 2 === 0 ? 0.6 : -0.6);
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = 2.0 + rng() * 0.42;

      const s1 = forkPt.clone().add(new THREE.Vector3(sx * sLen * 0.46, sLen * 0.48, sz * sLen * 0.46));
      const s2 = forkPt.clone().add(new THREE.Vector3(sx * sLen * 0.78, sLen * 0.84, sz * sLen * 0.78));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.04,
        rEnd: 0.023,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.04,
        0.023,
        0.4,
        0.2,
        0.2,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.78,
        idx * 2.8 + 1.0,
        0.48,
        0.84
      );

      addClusterInflorescence(
        subCurve,
        0.023,
        spec.sideBloom,
        0.278,
        0.42,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.9,
        false
      );
    }

    // Thick dark-green vegetative shoots filling the compact bush body
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.5;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? -0.76 : 0.86) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.42 : 1.18;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.52, vLen * 0.48, vz * vLen * 0.52)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.88, vLen * 0.82, vz * vLen * 0.88)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.034,
        rEnd: 0.017,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.034,
        0.017,
        0.36,
        0.13,
        0.07,
        leafScale * 0.94,
        5,
        rng,
        leaves,
        thorns,
        0.58,
        idx * 2.3 + v * 2.9,
        0.46,
        0.78
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.94,
    rachisRadiusScale: 0.88,
    usesObelisk: false,
    totalHeight: 10.2,
    leafBaseLen: 0.78,
    leafBaseWidth: 0.5,
  };
}

/**
 * 15. クリスチャン・ディオール (Christian Dior — Meilland, 1958 / MEIlie)
 *     HT (ハイブリッドティー) · 堂々たる直立性 · 樹高 1.5〜1.8m · 長い花茎・長節間
 *     ・巨大輪（12〜15cm）の重弁剣弁高芯一輪咲き · 赤紫を帯びた新梢・新葉 · 少なめのトゲ
 */
function generateChristianDiorArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(195815);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#be9d80'); // robust upright woody HT cane base
  const midCaneCol = new THREE.Color('#d2e4bc'); // sturdy dark-green HT cane
  const htStemCol = new THREE.Color('#e2f0ca'); // stately upright HT flowering stem
  const purpleShootCol = new THREE.Color('#e0a0aa'); // signature Christian Dior reddish-purple new shoots!

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.36, 0);
  const leafScale = 0.98;

  // Tall, aristocratic upright Hybrid Tea framework (1.5-1.8m class):
  // Straight, commanding canes crowned by monumental solitary exhibition crimson blooms!
  const primaryCanes: {
    az: number;
    baseTilt: number;
    mainHeight: number;
    stage: 0 | 1 | 2 | 3;
    hero?: boolean;
    sideStem?: { azOffset: number; forkT: number; len: number; stage: 0 | 1 | 2 | 3; leanOut: number };
  }[] = [
    // Inner regal exhibition canes rising tall at center
    {
      az: 0.48,
      baseTilt: 0.06,
      mainHeight: 9.8,
      stage: 2,
      hero: true,
      sideStem: { azOffset: -1.08, forkT: 0.34, len: 5.2, stage: 3, leanOut: 0.3 },
    },
    {
      az: 3.62,
      baseTilt: 0.08,
      mainHeight: 9.3,
      stage: 3,
    },
    // Surrounding strong upright HT canes (slender, aristocratic upright silhouette)
    {
      az: 0.14,
      baseTilt: 0.18,
      mainHeight: 8.8,
      stage: 2,
      sideStem: { azOffset: -0.54, forkT: 0.36, len: 4.5, stage: 1, leanOut: 0.34 },
    },
    {
      az: 1.74,
      baseTilt: 0.21,
      mainHeight: 8.5,
      stage: 3,
      sideStem: { azOffset: 0.54, forkT: 0.38, len: 4.1, stage: 2, leanOut: 0.34 },
    },
    {
      az: 3.16,
      baseTilt: 0.17,
      mainHeight: 9.0,
      stage: 2,
    },
    {
      az: 4.82,
      baseTilt: 0.2,
      mainHeight: 8.6,
      stage: 3,
      sideStem: { azOffset: 0.5, forkT: 0.37, len: 4.0, stage: 0, leanOut: 0.36 }, // tall crimson bud!
    },
  ];

  primaryCanes.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.16 + rng() * 0.12);

    const spread = Math.sin(spec.baseTilt) * spec.mainHeight;
    const h = Math.cos(spec.baseTilt) * spec.mainHeight;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.14, -0.05, dz * 0.14));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * spread * 0.52 + perpX * sway * 0.38,
          h * 0.32,
          dz * spread * 0.52 + perpZ * sway * 0.38
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * spread * 0.84 - perpX * sway * 0.22,
          h * 0.68,
          dz * spread * 0.84 - perpZ * sway * 0.22
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * spread * 0.94, h * 1.0, dz * spread * 0.94));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.08 + rng() * 0.011;
    const rTop = 0.027;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 24,
      radialSegs: 10,
      colorStart: woodyCol,
      colorEnd: purpleShootCol,
    });

    // Long aristocratic HT internodes + notably SPARSE manageable thorns (density 0.30!)
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.72,
      0.64,
      0.28,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.3,
      idx * 1.9,
      0.46,
      0.8
    );

    // Poised 3-leaflet collar beneath the long flower neck
    const neckPt = caneCurve.getPoint(0.91);
    const neckOut = new THREE.Vector3(dx, 0, dz).normalize();
    leaves.push({
      pos: neckPt.clone().addScaledVector(neckOut, rTop * 0.9),
      outDir: neckOut,
      pitch: -0.22,
      roll: (rng() - 0.5) * 0.16,
      scale: leafScale * 0.72,
      leaflets: 3,
      variantSeed: Math.floor(rng() * 10000),
    });

    // MONUMENTAL SOLITARY EXHIBITION BLOOM (12-15 cm giant HT!)
    const tipTan = caneCurve.getTangent(1).normalize();
    const outwardTilt = spec.baseTilt > 0.12 ? 0.3 : 0.12;
    const bloomDir = tipTan
      .clone()
      .add(new THREE.Vector3(dx * outwardTilt, 0.16, dz * outwardTilt))
      .normalize();

    flowers.push({
      pos: p3.clone(),
      dir: bloomDir,
      scale: 0.39 + rng() * 0.028, // ~12.5 cm monumental Christian Dior exhibition bloom!
      stage: spec.stage,
      spin: rng() * Math.PI * 2,
      isHero: spec.hero,
    });

    if (spec.sideStem) {
      const forkPt = caneCurve.getPoint(spec.sideStem.forkT);
      const sAz = spec.az + spec.sideStem.azOffset;
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = spec.sideStem.len;
      const lOut = spec.sideStem.leanOut;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * lOut * 0.7, sLen * 0.48, sz * sLen * lOut * 0.7));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * lOut, sLen * 0.94, sz * sLen * lOut));
      const sideCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.048,
        rEnd: 0.023,
        tubularSegs: 16,
        radialSegs: 9,
        colorStart: midCaneCol,
        colorEnd: purpleShootCol,
      });

      populateShootNodes(
        sideCurve,
        0.048,
        0.023,
        0.66,
        0.36,
        0.24,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.26,
        idx * 2.8 + 0.7,
        0.48,
        0.78
      );

      const sNeckPt = sideCurve.getPoint(0.9);
      const sNeckOut = new THREE.Vector3(sx, 0, sz).normalize();
      leaves.push({
        pos: sNeckPt.clone().addScaledVector(sNeckOut, 0.02),
        outDir: sNeckOut,
        pitch: -0.24,
        roll: (rng() - 0.5) * 0.16,
        scale: leafScale * 0.68,
        leaflets: 3,
        variantSeed: Math.floor(rng() * 10000),
      });

      const sTan = sideCurve.getTangent(1).normalize();
      const sDir = sTan
        .clone()
        .add(new THREE.Vector3(sx * 0.25, 0.16, sz * 0.25))
        .normalize();

      flowers.push({
        pos: s2.clone(),
        dir: sDir,
        scale: spec.sideStem.stage === 0 ? 0.33 : 0.375 + rng() * 0.024,
        stage: spec.sideStem.stage,
        spin: rng() * Math.PI * 2,
      });
    }

    // Lush upright vegetative shoots filling the tall straight bush cleanly
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.22 : 0.48;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? 0.7 : -0.84) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.95 : 1.65;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.4, vLen * 0.58, vz * vLen * 0.4)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.62, vLen * 0.98, vz * vLen * 0.62)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.038,
        rEnd: 0.018,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: htStemCol,
      });
      populateShootNodes(
        vegCurve,
        0.038,
        0.018,
        0.56,
        0.2,
        0.1,
        leafScale * 0.88,
        5,
        rng,
        leaves,
        thorns,
        0.2,
        idx * 3.1 + v * 2.1,
        0.45,
        0.74
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.96,
    rachisRadiusScale: 0.86,
    usesObelisk: false,
    totalHeight: 14.0,
    leafBaseLen: 0.8,
    leafBaseWidth: 0.5,
  };
}

/**
 * 16. クイーン オブ スウェーデン (Queen of Sweden — David Austin, 2004 / AUStiger)
 *     S (直立性イングリッシュローズ・シュラブ) · 極めてスリムで真っ直ぐな直立樹形（1.0〜1.4m級）
 *     ・すべての花が凛と上向きに咲く端正な浅カップ咲き（1〜3輪の上向き房咲き）
 *     ・青みを帯びた小ぶりなマット葉 · 非常に少ないトゲ · アプリコット桃〜澄んだソフトピンクの共演
 */
function generateQueenOfSwedenArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(200416);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#b69c84'); // refined upright woody shrub base
  const midCaneCol = new THREE.Color('#c2dca8'); // fresh crisp green upright cane
  const youngShootCol = new THREE.Color('#cfe6b2'); // crisp apple-green new stem
  const pedicelCol = new THREE.Color('#d2e8aa'); // fresh green flower neck (Photos 1 & 4)

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.84;

  // Helper placing Queen of Sweden's signature strictly UPWARD-FACING chalice clusters
  // (unlike nodding English roses, every bloom stands proudly facing the sky!)
  const addUprightChaliceCluster = (
    shootCurve: THREE.CatmullRomCurve3,
    shootTipRadius: number,
    bloomCount: number,
    baseFlowerScale: number,
    kingStage: 0 | 1 | 2 | 3,
    isHero = false
  ): void => {
    const tipPos = shootCurve.getPoint(1);
    const tipTan = shootCurve.getTangent(1).normalize();
    const outward = new THREE.Vector3(tipPos.x, 0, tipPos.z);
    if (outward.lengthSq() > 0.01) outward.normalize();
    else outward.set(0, 0, 1);

    // Strictly poised upward-facing chalice (almost vertical!)
    const kingDir = new THREE.Vector3(
      tipTan.x * 0.25 + outward.x * 0.08,
      1.0,
      tipTan.z * 0.25 + outward.z * 0.08
    ).normalize();

    flowers.push({
      pos: tipPos.clone(),
      dir: kingDir,
      scale: baseFlowerScale * (1.02 + rng() * 0.06),
      stage: kingStage,
      spin: rng() * Math.PI * 2,
      isHero,
    });

    const sideCount = Math.max(0, bloomCount - 1);
    if (sideCount === 0) return;

    const baseAng = Math.atan2(outward.z, outward.x) + (rng() - 0.5) * 0.4;
    const minClear = baseFlowerScale * 2.55;

    for (let i = 0; i < sideCount; i++) {
      // Fan side pedicels gently outward so stems never cross behind neighboring flower cups!
      const spreadSign = sideCount === 1 ? (rng() < 0.5 ? 1 : -1) : i === 0 ? -1 : 1;
      const az = baseAng + spreadSign * (0.95 + rng() * 0.25);
      const attachT = Math.max(0.62, Math.min(0.84, lerp(0.7, 0.82, i / Math.max(1, sideCount))));
      const startPt = shootCurve.getPoint(attachT);

      const radialDir = new THREE.Vector3(Math.cos(az), 0, Math.sin(az));
      const spreadDist = minClear * (0.96 + rng() * 0.16);
      // Keep side blooms gracefully tiered slightly BELOW the king bloom so stems never spear through upper cups
      const heightOffset = lerp(-0.34, -0.06, rng()) * baseFlowerScale * 1.45;

      const endPt = tipPos
        .clone()
        .addScaledVector(radialDir, spreadDist)
        .add(new THREE.Vector3(0, heightOffset, 0));
      const midPt = startPt
        .clone()
        .lerp(endPt, 0.54)
        .addScaledVector(radialDir, spreadDist * 0.28)
        .add(new THREE.Vector3(0, -0.06, 0));

      const pedCurve = new THREE.CatmullRomCurve3([startPt, midPt, endPt]);
      tubes.push({
        curve: pedCurve,
        rStart: shootTipRadius * 0.84,
        rEnd: shootTipRadius * 0.66,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: youngShootCol,
        colorEnd: pedicelCol,
      });

      // Tidy small 3-leaflet collar beneath the pedicel fork
      leaves.push({
        pos: startPt.clone(),
        outDir: radialDir.clone(),
        pitch: -0.24,
        roll: (rng() - 0.5) * 0.16,
        scale: leafScale * 0.72,
        leaflets: 3,
        variantSeed: Math.floor(rng() * 10000),
      });

      // Side blooms ALSO hold their shallow chalices proudly upward!
      const sideDir = new THREE.Vector3(
        radialDir.x * 0.14 + outward.x * 0.08,
        1.0,
        radialDir.z * 0.14 + outward.z * 0.08
      ).normalize();

      const sideStage: 0 | 1 | 2 | 3 =
        i === sideCount - 1 && sideCount >= 2 ? 0 : i === 0 ? 1 : 2;
      const scaleFactor = sideStage === 0 ? 0.86 : sideStage === 1 ? 0.94 : 0.98;

      flowers.push({
        pos: endPt,
        dir: sideDir,
        scale: baseFlowerScale * scaleFactor * (0.96 + rng() * 0.08),
        stage: sideStage,
        spin: rng() * Math.PI * 2,
      });
    }
  };

  // Exceptionally slim, columnar upright shrub framework (7 stiffly vertical canes)
  // with crisp tiered heights so stems and chalices nestle cleanly with zero stem-through-bloom clipping!
  const caneSpecs: {
    az: number;
    tilt: number;
    len: number;
    mainCluster: number;
    kingStage: 0 | 1 | 2 | 3;
    sideBloom: number;
    sideStage: 0 | 1 | 2 | 3;
    hero?: boolean;
  }[] = [
    // Inner regal upright column canes (highest tier)
    { az: 0.42, tilt: 0.04, len: 8.35, mainCluster: 2, kingStage: 2, sideBloom: 1, sideStage: 3, hero: true },
    { az: 3.55, tilt: 0.055, len: 7.95, mainCluster: 2, kingStage: 3, sideBloom: 0, sideStage: 1 },
    // Narrow surrounding upright canes (tiered cleanly around the slim column!)
    { az: 0.05, tilt: 0.135, len: 7.35, mainCluster: 3, kingStage: 3, sideBloom: 1, sideStage: 2 },
    { az: 1.32, tilt: 0.15, len: 6.75, mainCluster: 2, kingStage: 2, sideBloom: 2, sideStage: 1 },
    { az: 2.52, tilt: 0.14, len: 7.2, mainCluster: 3, kingStage: 3, sideBloom: 1, sideStage: 2 },
    { az: 3.92, tilt: 0.155, len: 6.65, mainCluster: 2, kingStage: 2, sideBloom: 1, sideStage: 3 },
    { az: 5.18, tilt: 0.145, len: 7.05, mainCluster: 2, kingStage: 2, sideBloom: 1, sideStage: 1 },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * 0.09; // Minimal sway -> stiff vertical poise!

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.11, -0.04, dz * 0.11));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.48 + perpX * sway * 0.35,
          hUp * 0.35,
          dz * rOut * 0.48 + perpZ * sway * 0.35
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.84 - perpX * sway * 0.2,
          hUp * 0.72,
          dz * rOut * 0.84 - perpZ * sway * 0.2
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.94, hUp * 1.0, dz * rOut * 0.94));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.068 + rng() * 0.009;
    const rTop = 0.024;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 22,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    // Neat, dense small blue-green foliage + noticeably SPARSE modest thorns (0.20!)
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.46,
      0.42,
      0.24,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.2,
      idx * 1.9,
      0.45,
      0.66
    );

    // Medium ~7.5 cm formal upward shallow-cupped blooms
    addUprightChaliceCluster(
      caneCurve,
      rTop,
      spec.mainCluster,
      0.305,
      spec.kingStage,
      spec.hero
    );

    if (spec.sideBloom > 0) {
      const forkPt = caneCurve.getPoint(0.38 + rng() * 0.12);
      const sAz = spec.az + (idx % 2 === 0 ? 0.34 : -0.34);
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = 2.05 + rng() * 0.42;

      // Side flowering shoots step cleanly OUTWARD first, then stand straight upward in a lower collar tier!
      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.42, sLen * 0.46, sz * sLen * 0.42));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.56, sLen * 0.94, sz * sLen * 0.56));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.038,
        rEnd: 0.02,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.038,
        0.02,
        0.42,
        0.2,
        0.2,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.16,
        idx * 2.7 + 0.9,
        0.46,
        0.62
      );

      addUprightChaliceCluster(
        subCurve,
        0.02,
        spec.sideBloom,
        0.292,
        spec.sideStage,
        false
      );
    }

    // Upright tidy vegetative shoots clothing the lower/middle bush column cleanly
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.22 : 0.48;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? 0.66 : -0.74) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.72 : 1.44;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.28, vLen * 0.56, vz * vLen * 0.28)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.42, vLen * 0.98, vz * vLen * 0.42)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.032,
        rEnd: 0.016,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.032,
        0.016,
        0.38,
        0.14,
        0.08,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.14,
        idx * 2.4 + v * 2.5,
        0.46,
        0.58
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.92,
    rachisRadiusScale: 0.82,
    usesObelisk: false,
    totalHeight: 11.8,
    leafBaseLen: 0.66,
    leafBaseWidth: 0.46,
    leafStyle: 'rounded',
  };
}

/**
 * 17. グラハム トーマス (Graham Thomas — David Austin, 1983 / AUSmas · WFRS バラの殿堂)
 *     S / CL (大型つる性イングリッシュローズ・シュラブ) · オベリスク螺旋誘引（段差仕立て）
 *     ・伸長 2.5〜3.0m級の旺盛なしなやかシュート · 明るく爽やかな浅緑の滑らか葉
 *     ・中大輪（8〜10cm）の純粋な濃山吹イエローのカップ〜ロゼット咲き · 3〜6輪の優雅なうつむき房咲き
 */
function generateGrahamThomasObeliskArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(198317);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];
  const ties: TiePlacement[] = [];

  const woodyCol = new THREE.Color('#c0a482'); // healthy shrub-climber cane base
  const caneGreenCol = new THREE.Color('#d8ecb8'); // vibrant fresh mid-green cane
  const shootGreenCol = new THREE.Color('#e8f8c4'); // luminous spring-green arching lateral
  const pedicelCol = new THREE.Color('#ecf4b8'); // bright fresh lime-green pedicel

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.36, 0);
  const leafScale = 0.96;

  // 4 vigorous flexible English Rose climbing canes spiraled around the gothic obelisk
  const climberCanes = [
    { startAngle: 0.38, topY: 10.4, turns: 0.9, rBase: 0.106, heroAtIdx: -1 },
    { startAngle: 1.96, topY: 12.3, turns: 1.16, rBase: 0.114, heroAtIdx: 2 },
    { startAngle: 3.52, topY: 13.9, turns: 1.36, rBase: 0.118, heroAtIdx: -1 },
    { startAngle: 5.08, topY: 14.95, turns: 1.52, rBase: 0.11, heroAtIdx: -1 },
  ];

  const obeliskRingYs = [3.75, 6.25, 8.75, 11.2, 13.5];

  climberCanes.forEach((cane, cIdx) => {
    const pts: THREE.Vector3[] = [];
    const steps = 26;
    const yStart = crownBase.y;
    const ySpan = cane.topY - yStart;

    for (let s = 0; s <= steps; s++) {
      const f = s / steps;
      const y = yStart + f * ySpan;
      const outEase = Math.min(1, f * 4.4);
      const smoothOut = outEase * outEase * (3 - 2 * outEase);
      const targetR = getObeliskRadiusAtY(y) + 0.068 + Math.sin(f * Math.PI * 3 + cIdx) * 0.03;
      const r = lerp(0.14, targetR, smoothOut);
      const theta = cane.startAngle + f * cane.turns * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(theta) * r, y, Math.sin(theta) * r));
    }

    const caneCurve = new THREE.CatmullRomCurve3(pts);
    const rTop = 0.048;

    tubes.push({
      curve: caneCurve,
      rStart: cane.rBase,
      rEnd: rTop,
      tubularSegs: 40,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: caneGreenCol,
    });

    for (const ry of obeliskRingYs) {
      if (ry > yStart + 0.3 && ry < cane.topY - 0.25) {
        const fRing = (ry - yStart) / ySpan;
        const pRing = caneCurve.getPoint(fRing);
        const tRing = caneCurve.getTangent(fRing).normalize();
        ties.push({
          pos: pRing,
          tangent: tRing,
          radius: lerp(cane.rBase, rTop, fRing) + 0.025,
        });
      }
    }

    // Lush fresh bright-green 5-leaflet foliage clothing the spiraled canes
    populateShootNodes(
      caneCurve,
      cane.rBase,
      rTop,
      0.56,
      0.5,
      0.32,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.44,
      cIdx * 1.8,
      0.66,
      0.86
    );

    // Gracefully arching flowering laterals bearing generous cascading golden clusters!
    const lateralFracs = [0.22, 0.42, 0.62, 0.8, 0.96];
    lateralFracs.forEach((lf, lIdx) => {
      const origin = caneCurve.getPoint(lf);
      if (origin.y < SOIL_SURFACE_Y + 1.4) return;

      const radOut = new THREE.Vector3(origin.x, 0, origin.z).normalize();
      const perp = new THREE.Vector3(-radOut.z, 0, radOut.x);
      const sideBias = ((cIdx + lIdx) % 2 === 0 ? 1 : -1) * (0.28 + rng() * 0.25);
      const outVec = radOut.clone().addScaledVector(perp, sideBias).normalize();

      const isUpper = lf > 0.75;
      const shootLen = isUpper ? 1.15 + rng() * 0.36 : 1.38 + rng() * 0.42;
      const archRise = isUpper ? 0.62 + rng() * 0.24 : 0.46 + rng() * 0.22;

      const midPt = origin
        .clone()
        .addScaledVector(outVec, shootLen * 0.56)
        .add(new THREE.Vector3(0, shootLen * archRise * 0.72, 0));
      const endPt = origin
        .clone()
        .addScaledVector(outVec, shootLen)
        .add(new THREE.Vector3(0, shootLen * (archRise * 0.55 - 0.06), 0)); // graceful English Rose arch!

      const sideCurve = new THREE.CatmullRomCurve3([origin, midPt, endPt]);

      tubes.push({
        curve: sideCurve,
        rStart: 0.032,
        rEnd: 0.019,
        tubularSegs: 12,
        radialSegs: 7,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });

      populateShootNodes(
        sideCurve,
        0.032,
        0.019,
        0.38,
        0.16,
        0.16,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.34,
        cIdx * 4.2 + lIdx * 1.9,
        0.64,
        0.74
      );

      // Lush 3-to-5 bloom golden clusters with romantic slightly nodding poise (nodStrength 0.48)
      const clusterSize = lIdx === lateralFracs.length - 1 ? 4 : 3 + (rng() < 0.55 ? 1 : 0);
      addClusterInflorescence(
        sideCurve,
        0.019,
        clusterSize,
        0.335, // Generous medium-large (~9 cm) golden Graham Thomas blooms!
        0.48,
        shootGreenCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.86,
        cIdx === 1 && lIdx === cane.heroAtIdx
      );
    });

    // Fresh vegetative shoots filling the obelisk with bright clean green foliage
    for (let k = 0; k < 4; k++) {
      const f = 0.16 + k * 0.21 + rng() * 0.05;
      const pt = caneCurve.getPoint(f);
      const rad = new THREE.Vector3(pt.x, 0, pt.z).normalize();
      const perp = new THREE.Vector3(-rad.z, 0, rad.x);
      const dir = rad.clone().addScaledVector(perp, (rng() - 0.5) * 1.0).normalize();
      const vLen = 0.56 + rng() * 0.36;
      const vCurve = new THREE.CatmullRomCurve3([
        pt,
        pt.clone().addScaledVector(dir, vLen * 0.54).add(new THREE.Vector3(0, 0.28, 0)),
        pt.clone().addScaledVector(dir, vLen).add(new THREE.Vector3(0, 0.42, 0)),
      ]);
      tubes.push({
        curve: vCurve,
        rStart: 0.025,
        rEnd: 0.014,
        tubularSegs: 8,
        radialSegs: 6,
        colorStart: caneGreenCol,
        colorEnd: shootGreenCol,
      });
      populateShootNodes(
        vCurve,
        0.025,
        0.014,
        0.3,
        0.08,
        0.06,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.24,
        cIdx * 6.5 + k * 2.2,
        0.66,
        0.68
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties,
    potSize: 'tenGo',
    crownScale: 0.96,
    rachisRadiusScale: 0.86,
    usesObelisk: true,
    totalHeight: 16.8,
    leafBaseLen: 0.82,
    leafBaseWidth: 0.52,
  };
}

/**
 * 18. エブタイド (Ebb Tide — Weeks Roses / Tom Carruth, 2006 / WEKsmopur)
 *     FL (フロリバンダ) · 半横張り・コンパクトでまとまりの良い丸い木立ブッシュ（樹高約0.8〜1.0m）
 *     ・スモーキーな濃プラム紫の波状カップ〜ロゼット咲き（花径約7〜8cm）を3〜5輪の房咲きで豊かに咲かせる
 *     ・つぼみの黒紫から濃プラム紫、咲き進みのブルーイング紫まで一株で織りなすコントラスト
 *     ・健康的で照りのある濃緑の葉が深い紫花を引き立てる
 */
function generateEbbTideArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(200618);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#b89a82');
  const midCaneCol = new THREE.Color('#cde0b8');
  const youngShootCol = new THREE.Color('#dfecc4');
  const pedicelCol = new THREE.Color('#dab4c4'); // subtle smoky plum flush on flower pedicels

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.34, 0);
  const leafScale = 0.88;

  // Compact, well-rounded, bushy upright-to-semi-spreading Floribunda (~0.9-1.0m tall)
  const caneSpecs = [
    // Inner upright crown canes building a lush rounded central dome
    { az: 0.44, tilt: 0.14, len: 5.75, mainCluster: 5, sideBloom: 3, hero: true },
    { az: 3.58, tilt: 0.17, len: 5.5, mainCluster: 4, sideBloom: 2, hero: false },
    // Outer semi-spreading canes framing the bush with abundant plum-purple clusters
    { az: 0.02, tilt: 0.44, len: 5.25, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 1.24, tilt: 0.5, len: 5.05, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 2.46, tilt: 0.45, len: 5.3, mainCluster: 4, sideBloom: 3, hero: false },
    { az: 3.74, tilt: 0.52, len: 4.95, mainCluster: 3, sideBloom: 2, hero: false },
    { az: 4.98, tilt: 0.46, len: 5.15, mainCluster: 4, sideBloom: 2, hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.15 + rng() * 0.1);

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.13, -0.04, dz * 0.13));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.4 + perpX * sway * 0.38,
          hUp * 0.4,
          dz * rOut * 0.4 + perpZ * sway * 0.38
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.78 - perpX * sway * 0.26,
          hUp * 0.78,
          dz * rOut * 0.78 - perpZ * sway * 0.26
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.96, hUp * 1.02, dz * rOut * 0.96));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.068 + rng() * 0.011;
    const rTop = 0.028;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 20,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.42,
      0.42,
      0.22,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.58,
      idx * 1.82,
      0.48,
      0.86
    );

    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.mainCluster,
      0.295,
      0.34,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale,
      spec.hero
    );

    if (spec.sideBloom > 0) {
      const forkPt = caneCurve.getPoint(0.42 + rng() * 0.12);
      const sAz = spec.az + (idx % 2 === 0 ? 0.58 : -0.58);
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = 2.05 + rng() * 0.42;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.45, sLen * 0.48, sz * sLen * 0.45));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.76, sLen * 0.85, sz * sLen * 0.76));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.04,
        rEnd: 0.023,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.04,
        0.023,
        0.4,
        0.2,
        0.2,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.48,
        idx * 2.7 + 1.1,
        0.48,
        0.8
      );

      addClusterInflorescence(
        subCurve,
        0.023,
        spec.sideBloom,
        0.275,
        0.38,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.9,
        false
      );
    }

    // Lush healthy dark-green vegetative shoots filling the rounded bush silhouette
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.24 : 0.5;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? -0.74 : 0.84) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.44 : 1.2;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.5, vLen * 0.48, vz * vLen * 0.5)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.86, vLen * 0.82, vz * vLen * 0.86)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.034,
        rEnd: 0.017,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.034,
        0.017,
        0.36,
        0.13,
        0.07,
        leafScale * 0.94,
        5,
        rng,
        leaves,
        thorns,
        0.4,
        idx * 2.4 + v * 2.8,
        0.46,
        0.74
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.94,
    rachisRadiusScale: 0.88,
    usesObelisk: false,
    totalHeight: 10.6,
    leafBaseLen: 0.78,
    leafBaseWidth: 0.5,
  };
}

/**
 * 19. グレーフィン ディアナ (Gräfin Diana — W. Kordes' Söhne Parfuma®, 2012 / KORdiagraf · ADR)
 *     HT / S (横張り性木立シュラブ · パルフュマ) · 樹高約1.2〜1.4mの堂々たる強健ブッシュ
 *     ・太く力強い枝（トゲ多め）と赤みを帯びて展開する濃緑照り葉（ADR）
 *     ・黒紫のつぼみから濃ワインレッド・紫紅の大輪（約10〜11cm）半剣弁高芯〜ノスタルジックロゼット咲き
 *     ・一輪咲き〜2〜3輪の気品ある房咲きで風格ある樹姿をつくる
 */
function generateGrafinDianaArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(201219);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#bc9b7e'); // vigorous thick Kordes cane base
  const midCaneCol = new THREE.Color('#c8dcb4'); // sturdy deep-green ADR cane
  const youngShootCol = new THREE.Color('#daecc2'); // robust upper cane
  const wineShootCol = new THREE.Color('#d896a4'); // signature Gräfin Diana reddish-wine new shoots & pedicels!

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.36, 0);
  const leafScale = 0.96;

  // Vigorous, bold, semi-spreading Kordes Parfuma® shrub-HT framework (~1.25-1.4m tall)
  const caneSpecs = [
    // Inner stately upright-spreading crown canes bearing commanding grand blooms
    { az: 0.42, tilt: 0.14, len: 7.55, mainCluster: 3, sideBloom: 2, hero: true },
    { az: 3.56, tilt: 0.18, len: 7.25, mainCluster: 2, sideBloom: 2, hero: false },
    // Broadly spreading outer canes characteristic of Gräfin Diana's horizontal vigor!
    { az: 0.04, tilt: 0.46, len: 6.85, mainCluster: 3, sideBloom: 2, hero: false },
    { az: 1.28, tilt: 0.52, len: 6.55, mainCluster: 2, sideBloom: 1, hero: false },
    { az: 2.52, tilt: 0.48, len: 6.95, mainCluster: 3, sideBloom: 2, hero: false },
    { az: 3.82, tilt: 0.54, len: 6.45, mainCluster: 2, sideBloom: 2, hero: false },
    { az: 5.04, tilt: 0.49, len: 6.7, mainCluster: 3, sideBloom: 1, hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.18 + rng() * 0.12);

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.15, -0.05, dz * 0.15));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.42 + perpX * sway * 0.4,
          hUp * 0.38,
          dz * rOut * 0.42 + perpZ * sway * 0.4
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.8 - perpX * sway * 0.25,
          hUp * 0.76,
          dz * rOut * 0.8 - perpZ * sway * 0.25
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.98, hUp * 1.02, dz * rOut * 0.98));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.08 + rng() * 0.012;
    const rTop = 0.032;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 22,
      radialSegs: 10,
      colorStart: woodyCol,
      colorEnd: wineShootCol,
    });

    // Dense glossy dark green ADR leaves + prominent thorny canes (density 0.76, scale 1.15!)
    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.5,
      0.48,
      0.24,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.76,
      idx * 1.88,
      0.5,
      1.15
    );

    // Grand ~10.8 cm wine-burgundy blooms (scale 0.355) poised proudly on thick flower necks!
    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.mainCluster,
      0.355,
      0.28,
      youngShootCol,
      wineShootCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale * 0.94,
      spec.hero
    );

    if (spec.sideBloom > 0) {
      const forkPt = caneCurve.getPoint(0.4 + rng() * 0.12);
      const sAz = spec.az + (idx % 2 === 0 ? 0.56 : -0.56);
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = 2.65 + rng() * 0.52;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.48, sLen * 0.46, sz * sLen * 0.48));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.82, sLen * 0.86, sz * sLen * 0.82));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.048,
        rEnd: 0.026,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: wineShootCol,
      });

      populateShootNodes(
        subCurve,
        0.048,
        0.026,
        0.46,
        0.24,
        0.22,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.66,
        idx * 2.75 + 1.0,
        0.5,
        1.05
      );

      addClusterInflorescence(
        subCurve,
        0.026,
        spec.sideBloom,
        0.335,
        0.32,
        youngShootCol,
        wineShootCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.9,
        false
      );
    }

    // Lush spreading vegetative shoots clothing the robust shrub canopy with glossy ADR foliage
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.22 : 0.48;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? -0.76 : 0.84) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.85 : 1.5;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.54, vLen * 0.46, vz * vLen * 0.54)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.94, vLen * 0.78, vz * vLen * 0.94)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.04,
        rEnd: 0.02,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: wineShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.04,
        0.02,
        0.4,
        0.15,
        0.08,
        leafScale * 0.94,
        5,
        rng,
        leaves,
        thorns,
        0.58,
        idx * 2.5 + v * 2.6,
        0.48,
        0.96
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.98,
    rachisRadiusScale: 0.9,
    usesObelisk: false,
    totalHeight: 12.6,
    leafBaseLen: 0.84,
    leafBaseWidth: 0.54,
  };
}

/**
 * 20. ノヴァーリス (Novalis — W. Kordes' Söhne Märchenrosen, 2010 / KORfriedhar · ADR 2013)
 *     FL / S (直立〜半直立性の木立ブッシュ) · 樹高約1.2〜1.5mの端正で力強い直立ブッシュ
 *     ・硬く真っ直ぐ伸びる丈夫なシュートと、清潔感のある半艶の濃緑ADR葉
 *     ・澄んだ青みの藤色（ラベンダー）の宝珠弁カップ〜80枚超の多弁ロゼット咲き（中大輪・約9〜10cm）
 *     ・3〜5輪のたわわな房咲きで、重厚な花弁の重みによりわずかに優雅にうつむき加減に咲く
 */
function generateNovalisArchitecture(): GeneratedPlantArchitecture {
  const rng = mulberry32(201020);
  const tubes: TubeSpec[] = [];
  const flowers: FlowerPlacement[] = [];
  const leaves: CompoundLeafPlacement[] = [];
  const thorns: ThornPlacement[] = [];

  const woodyCol = new THREE.Color('#bc9e84'); // firm upright woody cane base
  const midCaneCol = new THREE.Color('#cde2ba'); // clean vigorous emerald-green cane
  const youngShootCol = new THREE.Color('#dff0c6'); // healthy bright upright shoot
  const pedicelCol = new THREE.Color('#d8e6be'); // clean green-sage pedicel

  const crownBase = new THREE.Vector3(0, SOIL_SURFACE_Y + 0.35, 0);
  const leafScale = 0.93;

  // Firm, straight upright-to-semi-upright tall Floribunda bush (~1.25-1.45m tall)
  const caneSpecs = [
    // Tall straight central canes crowned by abundant lavender clusters
    { az: 0.46, tilt: 0.1, len: 7.7, mainCluster: 5, sideBloom: 3, hero: true },
    { az: 3.6, tilt: 0.13, len: 7.4, mainCluster: 4, sideBloom: 3, hero: false },
    // Surrounding sturdy semi-upright canes forming a tidy, commanding upright silhouette
    { az: 0.08, tilt: 0.28, len: 7.0, mainCluster: 4, sideBloom: 3, hero: false },
    { az: 1.32, tilt: 0.33, len: 6.75, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 2.54, tilt: 0.3, len: 7.1, mainCluster: 5, sideBloom: 3, hero: false },
    { az: 3.84, tilt: 0.35, len: 6.65, mainCluster: 4, sideBloom: 2, hero: false },
    { az: 5.08, tilt: 0.31, len: 6.9, mainCluster: 4, sideBloom: 3, hero: false },
  ];

  caneSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.az);
    const dz = Math.sin(spec.az);
    const perpX = -dz;
    const perpZ = dx;
    const sway = (idx % 2 === 0 ? 1 : -1) * (0.12 + rng() * 0.09);

    const rOut = Math.sin(spec.tilt) * spec.len;
    const hUp = Math.cos(spec.tilt) * spec.len;

    const p0 = crownBase.clone().add(new THREE.Vector3(dx * 0.14, -0.04, dz * 0.14));
    const p1 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.44 + perpX * sway * 0.34,
          hUp * 0.36,
          dz * rOut * 0.44 + perpZ * sway * 0.34
        )
      );
    const p2 = p0
      .clone()
      .add(
        new THREE.Vector3(
          dx * rOut * 0.8 - perpX * sway * 0.2,
          hUp * 0.72,
          dz * rOut * 0.8 - perpZ * sway * 0.2
        )
      );
    const p3 = p0
      .clone()
      .add(new THREE.Vector3(dx * rOut * 0.94, hUp * 1.0, dz * rOut * 0.94));

    const caneCurve = new THREE.CatmullRomCurve3([p0, p1, p2, p3]);
    const rBase = 0.074 + rng() * 0.011;
    const rTop = 0.03;

    tubes.push({
      curve: caneCurve,
      rStart: rBase,
      rEnd: rTop,
      tubularSegs: 22,
      radialSegs: 9,
      colorStart: woodyCol,
      colorEnd: youngShootCol,
    });

    populateShootNodes(
      caneCurve,
      rBase,
      rTop,
      0.48,
      0.48,
      0.24,
      leafScale,
      5,
      rng,
      leaves,
      thorns,
      0.52,
      idx * 1.84,
      0.46,
      0.86
    );

    // Abundant 4-5 bloom cool-lavender clusters (~9.5 cm) with graceful slight nod (nodStrength 0.44)
    addClusterInflorescence(
      caneCurve,
      rTop,
      spec.mainCluster,
      0.325,
      0.44,
      youngShootCol,
      pedicelCol,
      rng,
      tubes,
      flowers,
      leaves,
      leafScale * 0.92,
      spec.hero
    );

    if (spec.sideBloom > 0) {
      const forkPt = caneCurve.getPoint(0.4 + rng() * 0.12);
      const sAz = spec.az + (idx % 2 === 0 ? 0.56 : -0.56);
      const sx = Math.cos(sAz);
      const sz = Math.sin(sAz);
      const sLen = 2.6 + rng() * 0.48;

      const s1 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.34, sLen * 0.5, sz * sLen * 0.34));
      const s2 = forkPt
        .clone()
        .add(new THREE.Vector3(sx * sLen * 0.58, sLen * 0.92, sz * sLen * 0.58));
      const subCurve = new THREE.CatmullRomCurve3([forkPt, s1, s2]);

      tubes.push({
        curve: subCurve,
        rStart: 0.044,
        rEnd: 0.024,
        tubularSegs: 14,
        radialSegs: 8,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });

      populateShootNodes(
        subCurve,
        0.044,
        0.024,
        0.44,
        0.22,
        0.22,
        leafScale * 0.9,
        5,
        rng,
        leaves,
        thorns,
        0.44,
        idx * 2.7 + 1.0,
        0.46,
        0.8
      );

      addClusterInflorescence(
        subCurve,
        0.024,
        spec.sideBloom,
        0.302,
        0.46,
        youngShootCol,
        pedicelCol,
        rng,
        tubes,
        flowers,
        leaves,
        leafScale * 0.88,
        false
      );
    }

    // Upright tidy vegetative shoots clothing the tall bush column with vigorous ADR foliage
    for (let v = 0; v < 2; v++) {
      const fT = v === 0 ? 0.22 : 0.48;
      const lowPt = caneCurve.getPoint(fT);
      const vAz = spec.az + (v === 0 ? -0.72 : 0.8) * (idx % 2 === 0 ? 1 : -1);
      const vx = Math.cos(vAz);
      const vz = Math.sin(vAz);
      const vLen = v === 0 ? 1.78 : 1.48;
      const vegCurve = new THREE.CatmullRomCurve3([
        lowPt,
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.36, vLen * 0.54, vz * vLen * 0.36)),
        lowPt.clone().add(new THREE.Vector3(vx * vLen * 0.56, vLen * 0.94, vz * vLen * 0.56)),
      ]);
      tubes.push({
        curve: vegCurve,
        rStart: 0.036,
        rEnd: 0.018,
        tubularSegs: 10,
        radialSegs: 7,
        colorStart: midCaneCol,
        colorEnd: youngShootCol,
      });
      populateShootNodes(
        vegCurve,
        0.036,
        0.018,
        0.38,
        0.14,
        0.08,
        leafScale * 0.92,
        5,
        rng,
        leaves,
        thorns,
        0.36,
        idx * 2.4 + v * 2.6,
        0.46,
        0.72
      );
    }
  });

  return {
    tubes,
    flowers,
    leaves,
    thorns,
    ties: [],
    potSize: 'tenGo',
    crownScale: 0.96,
    rachisRadiusScale: 0.88,
    usesObelisk: false,
    totalHeight: 12.8,
    leafBaseLen: 0.8,
    leafBaseWidth: 0.5,
  };
}

/**
 * Light iterative anti-overlap separation between nearby flower heads so cluster
 * blooms nestle naturally cheek-to-cheek without petals intersecting.
 */
function resolveFlowerOverlaps(flowers: FlowerPlacement[]): void {
  const diff = new THREE.Vector3();
  for (let iter = 0; iter < 4; iter++) {
    for (let i = 0; i < flowers.length; i++) {
      for (let j = i + 1; j < flowers.length; j++) {
        const a = flowers[i];
        const b = flowers[j];
        const ca = a.pos.clone().addScaledVector(a.dir, a.scale * 0.92);
        const cb = b.pos.clone().addScaledVector(b.dir, b.scale * 0.92);
        diff.subVectors(cb, ca);
        const dist = diff.length();
        const minDist = (a.scale + b.scale) * 1.04;
        if (dist < minDist && dist > 1e-4) {
          const push = (minDist - dist) * 0.36;
          diff.divideScalar(dist);
          a.dir.addScaledVector(diff, -push * 0.85).normalize();
          b.dir.addScaledVector(diff, push * 0.85).normalize();
          a.pos.addScaledVector(diff, -push * 0.25);
          b.pos.addScaledVector(diff, push * 0.25);
        }
      }
    }
  }
}

function computeStageBlooms(
  globalBloom: number,
  cultivarKey: PottedCultivarKey
): number[] {
  const b = clamp01(globalBloom);
  if (b <= 1e-4) {
    return cultivarKey === 'chaleur' || cultivarKey === 'simsalabim'
      ? [0, 0, 0, 0, 0, 0]
      : [0, 0, 0, 0];
  }
  if (cultivarKey === 'simsalabim') {
    // 6 distinct chimerical stripe stages simultaneously on one compact bush:
    // 0: plump striped bud (0.11) -> 1: cupped opening (0.44) -> 2..4: vivid red/white saucers -> 5: blush-pink late bloom (0.98)
    return [
      clamp01(b * 0.14),
      clamp01(b * 0.56),
      clamp01(b * 0.88),
      clamp01(b * 0.98),
      clamp01(Math.pow(b, 0.74) * 1.06),
      clamp01(Math.pow(b, 0.56) * 1.14),
    ];
  }
  if (cultivarKey === 'chaleur') {
    // Showcase ALL 6 iconic transformation stages of Chaleur simultaneously on one bush:
    // 0: fiery crimson-red tight bud (~0.11 at default 0.78)
    // 1: glowing golden-orange & fiery coral-red pointed-tip cup (~0.35)
    // 2: warm apricot-coral-pink ruffled mid-bloom (~0.57)
    // 3: deep saturated berry-magenta dense ruffled pompon (~0.77)
    // 4: vibrant bright rose-pink fluffy pompon (~0.88)
    // 5: soft airy powdery blush-pink fully opened late pompon (~0.98)
    return [
      clamp01(b * 0.14),
      clamp01(b * 0.45),
      clamp01(b * 0.73),
      clamp01(b * 0.99),
      clamp01(Math.pow(b, 0.72) * 1.05),
      clamp01(Math.pow(b, 0.56) * 1.12),
    ];
  }
  if (cultivarKey === 'lilienthal') {
    // Showcase Lilienthal's full photographic cluster progression simultaneously:
    // plump green-blushed bud (0) -> star-pointed half-open double (1) -> wavy rosette-opening (2) -> plush ultra-double wavy rosette (3)!
    return [
      clamp01(b * 0.12),
      clamp01(b * 0.56),
      clamp01(b * 0.88),
      clamp01(Math.pow(b, 0.5) * 1.16),
    ];
  }
  if (cultivarKey === 'pierreDeRonsard') {
    // Showcase Pierre de Ronsard's iconic stages simultaneously across the obelisk:
    // plump ovoid bud (0) -> half-open ivory-pink cup (1) -> glowing deep cup (2) -> quartered rosette (3)
    return [
      clamp01(b * 0.32),
      clamp01(b * 0.68),
      clamp01(b * 0.98),
      clamp01(Math.pow(b, 0.72) * 1.12),
    ];
  }
  if (cultivarKey === 'noibara') {
    return [
      clamp01(b * 0.2),
      clamp01(b * 0.62),
      clamp01(Math.pow(b, 0.68) * 1.04),
      clamp01(Math.pow(b, 0.48) * 1.12),
    ];
  }
  if (cultivarKey === 'hamanasu') {
    // Showcase long-sepaled buds (0), deep magenta goblets (1), and wide golden-crowned saucers (2 & 3)
    return [
      clamp01(b * 0.18),
      clamp01(b * 0.56),
      clamp01(Math.pow(b, 0.72) * 1.02),
      clamp01(Math.pow(b, 0.54) * 1.1),
    ];
  }
  if (cultivarKey === 'silkRoad') {
    // Showcase Silk Road's progression simultaneously in each cluster:
    // plump orange bud (0) -> vibrant orange cup (1) -> orange-heart coral rosette (2 & 3)
    return [
      clamp01(b * 0.24),
      clamp01(b * 0.54),
      clamp01(Math.pow(b, 0.78) * 1.02),
      clamp01(Math.pow(b, 0.62) * 1.12),
    ];
  }
  if (cultivarKey === 'hommageABarbara') {
    // Showcase smoky blackened velvet bud (0) -> cupped wavy opening (1) -> ruffled crimson-black full bloom (2) -> open golden-stamen full bloom (3)
    return [
      clamp01(b * 0.24),
      clamp01(b * 0.62),
      clamp01(b * 0.96),
      clamp01(Math.pow(b, 0.72) * 1.12),
    ];
  }
  if (cultivarKey === 'christianDior') {
    // Showcase stately crimson HT bud (0) -> half-open spiral (1) -> classic high-centered exhibition (2) -> grand heavy double full bloom (3)
    return [
      clamp01(b * 0.22),
      clamp01(b * 0.64),
      clamp01(b * 0.94),
      clamp01(Math.pow(b, 0.78) * 1.08),
    ];
  }
  if (cultivarKey === 'queenOfSweden') {
    // Showcase Queen of Sweden's iconic color & chalice evolution on one upright shrub:
    // plump apricot-pink bud (0) -> glowing apricot-pink deep cup (1) -> formal shallow apricot-blush chalice (2) -> clear luminous soft-pink full cup (3)!
    return [
      clamp01(b * 0.16),
      clamp01(b * 0.52),
      clamp01(b * 0.96),
      clamp01(Math.pow(b, 0.64) * 1.14),
    ];
  }
  if (cultivarKey === 'grahamThomas') {
    // Showcase Graham Thomas's radiant golden cascade on one obelisk:
    // warm coral-kissed honey bud (0) -> deep rich buttercup cup (1) -> luminous pure yellow cup (2) -> soft cream-yellow open rosette (3)!
    return [
      clamp01(b * 0.2),
      clamp01(b * 0.56),
      clamp01(b * 0.94),
      clamp01(Math.pow(b, 0.68) * 1.12),
    ];
  }
  if (cultivarKey === 'ebbTide') {
    // Showcase Ebb Tide's iconic smoky-plum to bluing-violet progression simultaneously on one bush:
    // dark near-black eggplant bud (0) -> deep royal-plum cup (1) -> ruffled smoky plum full bloom (2) -> bluing dusk-violet rosette (3)!
    return [
      clamp01(b * 0.18),
      clamp01(b * 0.54),
      clamp01(b * 0.96),
      clamp01(Math.pow(b, 0.66) * 1.14),
    ];
  }
  if (cultivarKey === 'grafinDiana') {
    // Showcase Gräfin Diana's dramatic Parfuma® evolution simultaneously:
    // near-black violet bud (0) -> deep burgundy high-centered cup (1) -> royal wine-purple full bloom (2) -> deep magenta-wine rosette (3)!
    return [
      clamp01(b * 0.18),
      clamp01(b * 0.58),
      clamp01(b * 0.98),
      clamp01(Math.pow(b, 0.7) * 1.12),
    ];
  }
  if (cultivarKey === 'novalis') {
    // Showcase Novalis's fairy-tale blue-lavender progression simultaneously across every cluster:
    // dusty-lavender bud (0) -> cool lilac 宝珠カップ (1) -> dense blue-lavender rosette (2) -> reflexed pale moonlit-lilac rosette (3)!
    return [
      clamp01(b * 0.16),
      clamp01(b * 0.54),
      clamp01(b * 0.96),
      clamp01(Math.pow(b, 0.66) * 1.14),
    ];
  }
  return [
    clamp01(b * 0.42),
    clamp01(b * 0.72),
    clamp01(b * 0.96),
    clamp01(Math.pow(b, 0.84) * 1.06),
  ];
}

function createCultivarKit(key: PottedCultivarKey, maxAnisotropy: number): CultivarPottedKit {
  switch (key) {
    case 'apricotChiffon':
      return createApricotChiffonPottedKit(maxAnisotropy);
    case 'enchantedPeace':
      return createEnchantedPeacePottedKit(maxAnisotropy);
    case 'christiana':
      return createChristianaPottedKit(maxAnisotropy);
    case 'krabat':
      return createKrabatPottedKit(maxAnisotropy);
    case 'sakuya':
      return createSakuyaPottedKit(maxAnisotropy);
    case 'celestial':
      return createCelestialPottedKit(maxAnisotropy);
    case 'lilienthal':
      return createLilienthalPottedKit(maxAnisotropy);
    case 'pierreDeRonsard':
      return createPierreDeRonsardPottedKit(maxAnisotropy);
    case 'noibara':
      return createNoibaraPottedKit(maxAnisotropy);
    case 'hamanasu':
      return createHamanasuPottedKit(maxAnisotropy);
    case 'silkRoad':
      return createSilkRoadPottedKit(maxAnisotropy);
    case 'chaleur':
      return createChaleurPottedKit(maxAnisotropy);
    case 'simsalabim':
      return createSimsalabimPottedKit(maxAnisotropy);
    case 'hommageABarbara':
      return createHommageABarbaraPottedKit(maxAnisotropy);
    case 'christianDior':
      return createChristianDiorPottedKit(maxAnisotropy);
    case 'queenOfSweden':
      return createQueenOfSwedenPottedKit(maxAnisotropy);
    case 'grahamThomas':
      return createGrahamThomasPottedKit(maxAnisotropy);
    case 'ebbTide':
      return createEbbTidePottedKit(maxAnisotropy);
    case 'grafinDiana':
      return createGrafinDianaPottedKit(maxAnisotropy);
    case 'novalis':
      return createNovalisPottedKit(maxAnisotropy);
  }
}

function generateArchitecture(key: PottedCultivarKey): GeneratedPlantArchitecture {
  switch (key) {
    case 'apricotChiffon':
      return generateApricotChiffonArchitecture();
    case 'enchantedPeace':
      return generateEnchantedPeaceArchitecture();
    case 'christiana':
      return generateChristianaObeliskArchitecture();
    case 'krabat':
      return generateKrabatArchitecture();
    case 'sakuya':
      return generateSakuyaArchitecture();
    case 'celestial':
      return generateCelestialArchitecture();
    case 'lilienthal':
      return generateLilienthalObeliskArchitecture();
    case 'pierreDeRonsard':
      return generatePierreDeRonsardObeliskArchitecture();
    case 'noibara':
      return generateNoibaraArchitecture();
    case 'hamanasu':
      return generateHamanasuArchitecture();
    case 'silkRoad':
      return generateSilkRoadObeliskArchitecture();
    case 'chaleur':
      return generateChaleurArchitecture();
    case 'simsalabim':
      return generateSimsalabimArchitecture();
    case 'hommageABarbara':
      return generateHommageABarbaraArchitecture();
    case 'christianDior':
      return generateChristianDiorArchitecture();
    case 'queenOfSweden':
      return generateQueenOfSwedenArchitecture();
    case 'grahamThomas':
      return generateGrahamThomasObeliskArchitecture();
    case 'ebbTide':
      return generateEbbTideArchitecture();
    case 'grafinDiana':
      return generateGrafinDianaArchitecture();
    case 'novalis':
      return generateNovalisArchitecture();
  }
}

export function buildPottedRose(
  cultivarKey: PottedCultivarKey,
  maxAnisotropy = 8,
  initialBloom = 0.62
): PottedRoseAssembly {
  const rootGroup = new THREE.Group();
  rootGroup.name = `PottedRose_${cultivarKey}`;

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  // 1. Cultivar flower kit + botanical architecture
  const kit = createCultivarKit(cultivarKey, maxAnisotropy);
  const arch = generateArchitecture(cultivarKey);
  resolveFlowerOverlaps(arch.flowers);

  // 2. Square deep rose pot (10号角深鉢 or 6号角深鉢, stationary on ground y = 0)
  const potDims = POT_DIMENSIONS[arch.potSize];
  const pot = buildSquareDeepPot(arch.potSize, maxAnisotropy);
  rootGroup.add(pot.group);

  // 3. Optional wrought-iron gothic obelisk (for climbing shrubs Christiana & Lilienthal)
  const obelisk = arch.usesObelisk ? buildGothicIronObelisk(maxAnisotropy) : null;
  if (obelisk) {
    rootGroup.add(obelisk.group);
  }

  // 4. Plant canopy group (anchored at graft crown so subtle wind sway never tilts the pot!)
  const canopyGroup = new THREE.Group();
  canopyGroup.name = 'PlantCanopy';
  canopyGroup.position.set(0, potDims.soilSurfaceY, 0);
  rootGroup.add(canopyGroup);

  const plantWorldOffset = new THREE.Group();
  plantWorldOffset.position.set(0, -potDims.soilSurfaceY, 0);
  canopyGroup.add(plantWorldOffset);

  const graftCrown = createGraftUnionMesh(
    kit.stemMaterial,
    geometries,
    materials,
    potDims.soilSurfaceY,
    arch.crownScale
  );
  plantWorldOffset.add(graftCrown);

  // 5. Merged tapered woody-to-green canes, shoots & pedicels
  const caneMat = kit.stemMaterial.clone();
  caneMat.color = new THREE.Color('#ffffff');
  caneMat.vertexColors = true;
  materials.push(caneMat);

  const canesGeo = buildMergedTaperedTubes(arch.tubes);
  geometries.push(canesGeo);
  const canesMesh = new THREE.Mesh(canesGeo, caneMat);
  canesMesh.name = 'RoseCanesAndShoots';
  canesMesh.castShadow = true;
  canesMesh.receiveShadow = true;
  plantWorldOffset.add(canesMesh);

  // 6. Garden twist ties on obelisk
  if (arch.ties.length > 0) {
    const tieGeo = new THREE.TorusGeometry(1.0, 0.16, 6, 14);
    geometries.push(tieGeo);
    const tieMat = new THREE.MeshStandardMaterial({
      color: '#20422b',
      roughness: 0.78,
      metalness: 0.0,
    });
    materials.push(tieMat);

    const tieInst = new THREE.InstancedMesh(tieGeo, tieMat, arch.ties.length);
    tieInst.name = 'GardenTies';
    const zUp = new THREE.Vector3(0, 0, 1);
    const q = new THREE.Quaternion();
    const m = new THREE.Matrix4();
    const sVec = new THREE.Vector3();

    arch.ties.forEach((tie, i) => {
      q.setFromUnitVectors(zUp, tie.tangent);
      sVec.set(tie.radius, tie.radius, tie.radius * 0.75);
      m.compose(tie.pos, q, sVec);
      tieInst.setMatrixAt(i, m);
    });
    tieInst.instanceMatrix.needsUpdate = true;
    plantWorldOffset.add(tieInst);
  }

  // 7. Instanced Thorns
  if (arch.thorns.length > 0) {
    const thornGeo =
      arch.thornStyle === 'needle'
        ? createHamanasuNeedlePrickleGeometry()
        : arch.thornStyle === 'wildHooked'
          ? createWildHookedThornGeometry()
          : createPottedThornGeometry();
    geometries.push(thornGeo);
    const thornInst = new THREE.InstancedMesh(thornGeo, kit.thornMaterial, arch.thorns.length);
    thornInst.name = 'RoseThorns';
    thornInst.castShadow = false;
    thornInst.receiveShadow = true;

    const basis = new THREE.Matrix4();
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const sVec = new THREE.Vector3();
    const zAxis = new THREE.Vector3();

    arch.thorns.forEach((th, i) => {
      zAxis.crossVectors(th.radialDir, th.upAxis).normalize();
      basis.makeBasis(th.radialDir, th.upAxis, zAxis);
      q.setFromRotationMatrix(basis);
      sVec.setScalar(th.scale);
      m.compose(th.pos, q, sVec);
      thornInst.setMatrixAt(i, m);
    });
    thornInst.instanceMatrix.needsUpdate = true;
    plantWorldOffset.add(thornInst);
  }

  // 8. Dense Botanical Instanced Compound Foliage
  const buildLeafletGeo =
    arch.leafStyle === 'rugose'
      ? createRugosePottedLeafletGeometry
      : arch.leafStyle === 'rounded'
        ? createRoundedPottedLeafletGeometry
        : arch.leafStyle === 'slender'
          ? createSlenderPottedLeafletGeometry
          : createPottedLeafletGeometry;
  const leafletGeos = [
    buildLeafletGeo(arch.leafBaseLen, arch.leafBaseWidth, 0.24, 0.16, 0.06),
    buildLeafletGeo(arch.leafBaseLen * 0.96, arch.leafBaseWidth * 1.04, 0.32, 0.19, -0.07),
    buildLeafletGeo(arch.leafBaseLen * 1.02, arch.leafBaseWidth * 0.95, 0.18, 0.14, 0.08),
  ];
  leafletGeos.forEach((g) => geometries.push(g));

  const rachisGeo = new THREE.CylinderGeometry(
    0.013 * arch.rachisRadiusScale,
    0.022 * arch.rachisRadiusScale,
    1.0,
    5
  );
  rachisGeo.rotateX(Math.PI / 2);
  rachisGeo.translate(0, 0, 0.5);
  geometries.push(rachisGeo);

  const flowerSpheres = arch.flowers.map((f) => ({
    center: f.pos.clone().addScaledVector(f.dir, f.scale * 0.95),
    radius: f.scale * 1.12,
  }));

  const leafletMatricesByVariant: THREE.Matrix4[][] = [[], [], []];
  const leafletColorsByVariant: THREE.Color[][] = [[], [], []];
  const rachisMatrices: THREE.Matrix4[] = [];

  // Precompute canopy height range for subtle organic upper-sunlit yellow-green variation
  let minLeafY = Infinity;
  let maxLeafY = -Infinity;
  for (const cl of arch.leaves) {
    if (cl.pos.y < potDims.height + 0.08) continue;
    if (cl.pos.y < minLeafY) minLeafY = cl.pos.y;
    if (cl.pos.y > maxLeafY) maxLeafY = cl.pos.y;
  }
  const leafSpanY = Math.max(0.5, maxLeafY - minLeafY);
  const isDeepCrimsonFoliage =
    cultivarKey === 'krabat' ||
    cultivarKey === 'chaleur' ||
    cultivarKey === 'hommageABarbara' ||
    cultivarKey === 'christianDior' ||
    cultivarKey === 'ebbTide' ||
    cultivarKey === 'grafinDiana';
  const isWarmYellowGreenFoliage =
    cultivarKey === 'christiana' ||
    cultivarKey === 'pierreDeRonsard' ||
    cultivarKey === 'celestial' ||
    cultivarKey === 'noibara';
  const isBlueGreenMatteFoliage = cultivarKey === 'queenOfSweden';
  const isFreshBrightGreenFoliage = cultivarKey === 'grahamThomas';
  const lowerCanopyTint = new THREE.Color(
    isBlueGreenMatteFoliage
      ? '#a2beb0'
      : isFreshBrightGreenFoliage
        ? '#cee0a8'
        : isDeepCrimsonFoliage
          ? '#bac8b0'
          : isWarmYellowGreenFoliage
            ? '#ccd4b2'
            : '#c8d6bc'
  );
  const midCanopyTint = new THREE.Color(
    isBlueGreenMatteFoliage
      ? '#bbd6c4'
      : isFreshBrightGreenFoliage
        ? '#e2f2bc'
        : isDeepCrimsonFoliage
          ? '#d6e0ca'
          : isWarmYellowGreenFoliage
            ? '#e0e6c4'
            : '#dde7ce'
  );
  const upperYoungTint = new THREE.Color(
    cultivarKey === 'christianDior' || cultivarKey === 'grafinDiana'
      ? '#dfb4b6'
      : isBlueGreenMatteFoliage
        ? '#cfe6ce'
        : isFreshBrightGreenFoliage
          ? '#f2fac6'
          : isDeepCrimsonFoliage
            ? '#e0d6be'
            : isWarmYellowGreenFoliage
              ? '#eef0ca'
              : '#ebf2d4'
  );

  const yUp = new THREE.Vector3(0, 1, 0);
  const zFwd = new THREE.Vector3(0, 0, 1);
  const leafRootMat = new THREE.Matrix4();
  const localMat = new THREE.Matrix4();
  const worldMat = new THREE.Matrix4();
  const qRoot = new THREE.Quaternion();
  const qPitch = new THREE.Quaternion();
  const qRoll = new THREE.Quaternion();
  const qLocal = new THREE.Quaternion();
  const pLocal = new THREE.Vector3();
  const sLocal = new THREE.Vector3();
  const testTip = new THREE.Vector3();

  for (const cl of arch.leaves) {
    if (cl.pos.y < potDims.height + 0.08) continue;

    qRoot.setFromUnitVectors(zFwd, cl.outDir);
    qPitch.setFromAxisAngle(new THREE.Vector3(1, 0, 0), -cl.pitch);
    qRoll.setFromAxisAngle(zFwd, cl.roll);
    qRoot.multiply(qPitch).multiply(qRoll);

    let adjustedPitch = cl.pitch;
    testTip
      .set(0, 0, cl.scale * 0.85)
      .applyQuaternion(qRoot)
      .add(cl.pos);
    for (const fs of flowerSpheres) {
      if (testTip.distanceTo(fs.center) < fs.radius) {
        adjustedPitch -= 0.42;
        qRoot.setFromUnitVectors(zFwd, cl.outDir);
        qPitch.setFromAxisAngle(new THREE.Vector3(1, 0, 0), -adjustedPitch);
        qRoot.multiply(qPitch).multiply(qRoll);
        break;
      }
    }

    leafRootMat.compose(cl.pos, qRoot, new THREE.Vector3(cl.scale, cl.scale, cl.scale));

    const rachisLen =
      (cl.leaflets === 9 ? 1.44 : cl.leaflets === 7 ? 1.18 : cl.leaflets === 5 ? 0.82 : 0.48) *
      (arch.leafBaseLen / 0.84);
    localMat.compose(
      new THREE.Vector3(0, 0, 0),
      new THREE.Quaternion(),
      new THREE.Vector3(1, 1, rachisLen)
    );
    rachisMatrices.push(new THREE.Matrix4().multiplyMatrices(leafRootMat, localMat));

    const rScale = arch.leafBaseLen / 0.84;
    const specs: { z: number; yaw: number; pitch: number; sx: number; sy: number; sz: number }[] =
      cl.leaflets === 9
        ? [
            { z: 1.4 * rScale, yaw: 0.0, pitch: 0.14, sx: 1.0, sy: 1.0, sz: 1.05 },
            { z: 1.12 * rScale, yaw: 1.04, pitch: 0.16, sx: 0.9, sy: 0.9, sz: 0.92 },
            { z: 1.12 * rScale, yaw: -1.04, pitch: 0.16, sx: 0.9, sy: 0.9, sz: 0.92 },
            { z: 0.84 * rScale, yaw: 1.16, pitch: 0.18, sx: 0.84, sy: 0.84, sz: 0.86 },
            { z: 0.84 * rScale, yaw: -1.16, pitch: 0.18, sx: 0.84, sy: 0.84, sz: 0.86 },
            { z: 0.56 * rScale, yaw: 1.26, pitch: 0.2, sx: 0.76, sy: 0.76, sz: 0.78 },
            { z: 0.56 * rScale, yaw: -1.26, pitch: 0.2, sx: 0.76, sy: 0.76, sz: 0.78 },
            { z: 0.28 * rScale, yaw: 1.36, pitch: 0.22, sx: 0.64, sy: 0.64, sz: 0.66 },
            { z: 0.28 * rScale, yaw: -1.36, pitch: 0.22, sx: 0.64, sy: 0.64, sz: 0.66 },
          ]
        : cl.leaflets === 7
        ? [
            { z: 1.14 * rScale, yaw: 0.0, pitch: 0.14, sx: 1.0, sy: 1.0, sz: 1.06 },
            { z: 0.84 * rScale, yaw: 1.08, pitch: 0.16, sx: 0.88, sy: 0.88, sz: 0.9 },
            { z: 0.84 * rScale, yaw: -1.08, pitch: 0.16, sx: 0.88, sy: 0.88, sz: 0.9 },
            { z: 0.54 * rScale, yaw: 1.22, pitch: 0.19, sx: 0.8, sy: 0.8, sz: 0.82 },
            { z: 0.54 * rScale, yaw: -1.22, pitch: 0.19, sx: 0.8, sy: 0.8, sz: 0.82 },
            { z: 0.25 * rScale, yaw: 1.34, pitch: 0.22, sx: 0.66, sy: 0.66, sz: 0.68 },
            { z: 0.25 * rScale, yaw: -1.34, pitch: 0.22, sx: 0.66, sy: 0.66, sz: 0.68 },
          ]
        : cl.leaflets === 5
          ? [
              { z: 0.78 * rScale, yaw: 0.0, pitch: 0.12, sx: 1.0, sy: 1.0, sz: 1.05 },
              { z: 0.52 * rScale, yaw: 1.12, pitch: 0.16, sx: 0.84, sy: 0.84, sz: 0.86 },
              { z: 0.52 * rScale, yaw: -1.12, pitch: 0.16, sx: 0.84, sy: 0.84, sz: 0.86 },
              { z: 0.26 * rScale, yaw: 1.32, pitch: 0.2, sx: 0.68, sy: 0.68, sz: 0.7 },
              { z: 0.26 * rScale, yaw: -1.32, pitch: 0.2, sx: 0.68, sy: 0.68, sz: 0.7 },
            ]
          : [
              { z: 0.46 * rScale, yaw: 0.0, pitch: 0.12, sx: 0.9, sy: 0.9, sz: 0.94 },
              { z: 0.23 * rScale, yaw: 1.18, pitch: 0.18, sx: 0.72, sy: 0.72, sz: 0.74 },
              { z: 0.23 * rScale, yaw: -1.18, pitch: 0.18, sx: 0.72, sy: 0.72, sz: 0.74 },
            ];

    const heightFrac = clamp01((cl.pos.y - minLeafY) / leafSpanY);
    const leafHash = (((cl.variantSeed * 2654435761) >>> 0) % 1000) / 1000;
    const baseCanopyT = clamp01(heightFrac * 0.78 + leafHash * 0.28 - 0.06);

    specs.forEach((sp, sIdx) => {
      pLocal.set(0, 0, sp.z);
      qLocal.setFromEuler(new THREE.Euler(sp.pitch, sp.yaw, 0, 'YXZ'));
      sLocal.set(sp.sx, sp.sy, sp.sz);
      localMat.compose(pLocal, qLocal, sLocal);
      worldMat.multiplyMatrices(leafRootMat, localMat);

      testTip.set(0, 0, arch.leafBaseLen * 0.52).applyMatrix4(worldMat);
      let clipsFlower = false;
      for (const fs of flowerSpheres) {
        if (testTip.distanceTo(fs.center) < fs.radius * 0.82) {
          clipsFlower = true;
          break;
        }
      }
      if (clipsFlower) return;

      const vIdx = (cl.variantSeed + sIdx) % leafletGeos.length;
      leafletMatricesByVariant[vIdx].push(worldMat.clone());

      // Slight leaflet-to-leaflet organic freshness variation (terminal leaflet subtly brighter)
      const jitter = (((cl.variantSeed * 31 + sIdx * 17) % 19) / 19 - 0.5) * 0.12;
      const tCol = clamp01(baseCanopyT + (sIdx === 0 ? 0.06 : 0) + jitter);
      const col = new THREE.Color();
      if (tCol < 0.5) {
        col.copy(lowerCanopyTint).lerp(midCanopyTint, tCol * 2);
      } else {
        col.copy(midCanopyTint).lerp(upperYoungTint, (tCol - 0.5) * 2);
      }
      leafletColorsByVariant[vIdx].push(col);
    });
  }

  leafletMatricesByVariant.forEach((mats, vIdx) => {
    if (mats.length === 0) return;
    const inst = new THREE.InstancedMesh(leafletGeos[vIdx], kit.leafMaterial, mats.length);
    inst.name = `CompoundLeaflets_v${vIdx}`;
    inst.castShadow = true;
    inst.receiveShadow = true;
    const cols = leafletColorsByVariant[vIdx];
    for (let i = 0; i < mats.length; i++) {
      inst.setMatrixAt(i, mats[i]);
      inst.setColorAt(i, cols[i]);
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    plantWorldOffset.add(inst);
  });

  if (rachisMatrices.length > 0) {
    const rachisInst = new THREE.InstancedMesh(rachisGeo, kit.stemMaterial, rachisMatrices.length);
    rachisInst.name = 'LeafRachisStems';
    rachisInst.castShadow = false;
    rachisInst.receiveShadow = true;
    for (let i = 0; i < rachisMatrices.length; i++) {
      rachisInst.setMatrixAt(i, rachisMatrices[i]);
    }
    rachisInst.instanceMatrix.needsUpdate = true;
    plantWorldOffset.add(rachisInst);
  }

  // 9. Multi-Stage Instanced Cultivar Flower Heads (supports up to 6 stages!)
  const stageCount = cultivarKey === 'chaleur' || cultivarKey === 'simsalabim' ? 6 : 4;
  const flowersByStage: FlowerPlacement[][] = Array.from({ length: stageCount }, () => []);
  for (const fl of arch.flowers) {
    flowersByStage[fl.stage].push(fl);
  }

  let currentBloom = clamp01(initialBloom);
  const initialStageBlooms = computeStageBlooms(currentBloom, cultivarKey);
  const stages: (FlowerHeadStage | null)[] = Array.from({ length: stageCount }, () => null);

  const qAlign = new THREE.Quaternion();
  const qSpin = new THREE.Quaternion();
  const flowerMat = new THREE.Matrix4();
  const flowerScaleVec = new THREE.Vector3();

  for (let st = 0; st < stageCount; st++) {
    const list = flowersByStage[st];
    if (list.length === 0) continue;

    const stageProto = kit.createStage(initialStageBlooms[st]);
    stages[st] = stageProto;

    for (let pIdx = 0; pIdx < stageProto.parts.length; pIdx++) {
      const part = stageProto.parts[pIdx];
      const inst = new THREE.InstancedMesh(part.geometry, part.material, list.length);
      inst.name = `FlowerStage${st}_Part${pIdx}`;
      inst.castShadow = part.castShadow;
      inst.receiveShadow = part.receiveShadow;

      for (let i = 0; i < list.length; i++) {
        const fl = list[i];
        qAlign.setFromUnitVectors(yUp, fl.dir);
        qSpin.setFromAxisAngle(yUp, fl.spin);
        qAlign.multiply(qSpin);
        flowerScaleVec.setScalar(fl.scale);
        flowerMat.compose(fl.pos, qAlign, flowerScaleVec);
        inst.setMatrixAt(i, flowerMat);
      }
      inst.instanceMatrix.needsUpdate = true;
      plantWorldOffset.add(inst);
    }
  }

  const heroFlower =
    arch.flowers.find((f) => f.isHero) ??
    arch.flowers.reduce((best, cur) => (cur.pos.y > best.pos.y ? cur : best), arch.flowers[0]);
  const heroFocus = heroFlower
    ? heroFlower.pos.clone().addScaledVector(heroFlower.dir, heroFlower.scale * 0.9)
    : new THREE.Vector3(0, arch.totalHeight * 0.72, 0);

  function setBloom(bloom: number): void {
    currentBloom = clamp01(bloom);
    const stageBlooms = computeStageBlooms(currentBloom, cultivarKey);
    for (let st = 0; st < stageCount; st++) {
      stages[st]?.setBloom(stageBlooms[st]);
    }
  }

  return {
    group: rootGroup,
    canopyGroup,
    potSize: arch.potSize,
    setBloom,
    getBloom: () => currentBloom,
    getHeroBloomFocus: () => heroFocus.clone(),
    getTotalHeight: () => arch.totalHeight,
    getCollisionStats: () => ({
      petalAdjustments: 0,
      petalMaxPush: 0,
      sepalAdjustments: 0,
      sepalMaxPush: 0,
      stamenClamped: 0,
      leafAdjustments: 0,
    }),
    dispose: () => {
      stages.forEach((s) => s?.dispose());
      pot.dispose();
      obelisk?.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      kit.dispose();
    },
  };
}
