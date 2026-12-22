import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import GUI from 'lil-gui';
import { buildCrimsonRose, RoseAssembly } from './roseBuilder';
import { buildChristianaRose } from './christianaBuilder';
import { buildEnchantedPeaceRose } from './enchantedPeaceBuilder';
import { buildApricotChiffonRose } from './apricotChiffonBuilder';
import { buildSakuyaRose } from './sakuyaBuilder';
import { buildCelestialRose } from './celestialBuilder';
import { buildLilienthalRose } from './lilienthalBuilder';
import { buildPierreDeRonsardRose } from './pierreDeRonsardBuilder';
import { buildNoibaraRose } from './noibaraBuilder';
import { buildHamanasuRose } from './hamanasuBuilder';
import { buildSilkRoadRose } from './silkRoadBuilder';
import { buildPottedRose, PottedRoseAssembly } from './pottedBuilder';
import type { PotSizeKey } from './potAndObelisk';
import { kelvinToColor } from './colorTemp';

type BackgroundKey = 'darkroom' | 'warmStudio' | 'gray';
type CultivarKey =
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
  | 'silkRoad';
type DisplayMode = 'cut' | 'potted';
type CameraPresetKey = 'front' | 'threeQuarter' | 'top' | 'closeup' | 'reset';

interface CultivarMeta {
  key: CultivarKey;
  titleEn: string;
  titleJp: string;
  pottedTitleJp: string;
  docTitle: string;
  defaultBloom: number;
  /** Botanical reference bloom diameter (cm) used for true-to-scale cut-flower comparison. */
  flowerDiameterCm: number;
  /** Uniform cut-flower display scale calibrated so 1 cm = 0.290 world units at default bloom. */
  cutScale: number;
  /** Vertical offset aligning every cultivar's primary bloom center at the same screen height. */
  cutOffsetY: number;
  potSize: PotSizeKey;
  buildCut: (maxAnisotropy: number, initialBloom: number) => RoseAssembly;
}

const CULTIVARS: Record<CultivarKey, CultivarMeta> = {
  apricotChiffon: {
    key: 'apricotChiffon',
    titleEn: 'Apricot Chiffon',
    titleJp: 'コルデス — アプリコット〜桃の波状弁カップ咲き · 中輪（約6〜7cm）',
    pottedTitleJp: 'コルデス — FL（フロリバンダ）· 半横張り木立 · 中輪房咲き（約6〜7cm）· 10号角深鉢',
    docTitle: 'Apricot Chiffon — コルデス アプリコットシフォン 3D',
    defaultBloom: 0.62,
    flowerDiameterCm: 6.5,
    cutScale: 0.68,
    cutOffsetY: 0.13,
    potSize: 'tenGo',
    buildCut: buildApricotChiffonRose,
  },
  enchantedPeace: {
    key: 'enchantedPeace',
    titleEn: 'Enchanted Peace',
    titleJp: 'メイアン — 黄から桃覆輪の半剣弁高芯咲き · 大輪（約9〜11cm）',
    pottedTitleJp: 'メイアン — HT（ハイブリッドティー）· 直立木立 · 大輪一輪咲き（約9〜11cm）· 10号角深鉢',
    docTitle: 'Enchanted Peace — メイアン エンチャンテッド ピース 3D',
    defaultBloom: 0.56,
    flowerDiameterCm: 10.0,
    cutScale: 0.88,
    cutOffsetY: -0.14,
    potSize: 'tenGo',
    buildCut: buildEnchantedPeaceRose,
  },
  christiana: {
    key: 'christiana',
    titleEn: 'Herzogin Christiana',
    titleJp: 'コルデス — 白から淡桃のディープカップ咲き · 小中輪（約5〜6cm）',
    pottedTitleJp: 'コルデス — S（つる性シュラブ）· オベリスク仕立て · 小中輪房咲き（約5〜6cm）· 10号角深鉢',
    docTitle: 'Herzogin Christiana — コルデス クリスティアーナ 3D',
    defaultBloom: 0.56,
    flowerDiameterCm: 5.5,
    cutScale: 0.6,
    cutOffsetY: 0.23,
    potSize: 'tenGo',
    buildCut: buildChristianaRose,
  },
  krabat: {
    key: 'krabat',
    titleEn: 'Krabat',
    titleJp: 'ロサオリエンティス — 黒赤ビロードの剣弁咲き · 中輪（約7〜8cm）',
    pottedTitleJp: 'ロサオリエンティス — FL（フロリバンダ）· 直立木立 · 中輪房咲き（約7〜8cm）· 10号角深鉢',
    docTitle: 'Krabat — ロサオリエンティス クラバート 3D',
    defaultBloom: 0.56,
    flowerDiameterCm: 7.5,
    cutScale: 0.75,
    cutOffsetY: 0.05,
    potSize: 'tenGo',
    buildCut: buildCrimsonRose,
  },
  sakuya: {
    key: 'sakuya',
    titleEn: 'Konohanahime Sakuya',
    titleJp: 'ロサオリエンティス ミニ — 桜ピンクの剣弁高芯咲き · 小中輪（約4.5〜5.5cm）',
    pottedTitleJp: 'ロサオリエンティス ミニ — Min（ミニチュアローズ）· コンパクト木立 · 小中輪房咲き（約4.5〜5.5cm）· 6号角深鉢',
    docTitle: 'Konohanahime Sakuya — ロサオリエンティス 木花姫さくや 3D',
    defaultBloom: 0.58,
    flowerDiameterCm: 5.0,
    cutScale: 0.57,
    cutOffsetY: 0.22,
    potSize: 'sixGo',
    buildCut: buildSakuyaRose,
  },
  celestial: {
    key: 'celestial',
    titleEn: 'The Celestial',
    titleJp: 'ロサオリエンティス プログレッシオ — シルバーグレー〜淡藤色の宝珠弁咲き · 中輪（約6.5〜7.5cm）',
    pottedTitleJp: 'ロサオリエンティス プログレッシオ — FL（フロリバンダ）· 横張り木立 · 中輪房咲き（約6.5〜7.5cm）· 10号角深鉢',
    docTitle: 'The Celestial — ロサオリエンティス ザ セレスティアル 3D',
    defaultBloom: 0.62,
    flowerDiameterCm: 7.0,
    cutScale: 0.63,
    cutOffsetY: 0.2,
    potSize: 'tenGo',
    buildCut: buildCelestialRose,
  },
  lilienthal: {
    key: 'lilienthal',
    titleEn: 'Lilienthal',
    titleJp: 'ロサオリエンティス プログレッシオ — 藤色の半剣弁八重〜ロゼット咲き · 中輪（約7〜8cm）',
    pottedTitleJp: 'ロサオリエンティス プログレッシオ — S（シュラブ）· オベリスク仕立て · 中輪房咲き（約7〜8cm）· 10号角深鉢',
    docTitle: 'Lilienthal — ロサオリエンティス リリエンタール 3D',
    defaultBloom: 0.56,
    flowerDiameterCm: 7.5,
    cutScale: 0.73,
    cutOffsetY: 0.06,
    potSize: 'tenGo',
    buildCut: buildLilienthalRose,
  },
  pierreDeRonsard: {
    key: 'pierreDeRonsard',
    titleEn: 'Pierre de Ronsard',
    titleJp: 'メイアン — クリーム白〜ローズピンクのディープカップ〜ロゼット咲き · 大輪（約10〜12cm）',
    pottedTitleJp: 'メイアン — CL（つるバラ）· オベリスク仕立て · 大輪数輪咲き（約10〜12cm）· 10号角深鉢',
    docTitle: 'Pierre de Ronsard — メイアン ピエール ドゥ ロンサール 3D',
    defaultBloom: 0.62,
    flowerDiameterCm: 11.0,
    cutScale: 1.06,
    cutOffsetY: -0.14,
    potSize: 'tenGo',
    buildCut: buildPierreDeRonsardRose,
  },
  noibara: {
    key: 'noibara',
    titleEn: 'Rosa multiflora',
    titleJp: '日本原種（ノイバラ）— 純白の極小輪一重咲き · 円錐花序（約2〜2.5cm）',
    pottedTitleJp: '日本原種（ノイバラ）— Sp（つる性シュラブ）· 自然樹形（弓なり枝垂れ）· 極小輪円錐花序（約2〜2.5cm）· 10号角深鉢',
    docTitle: 'Rosa multiflora — ノイバラ（野茨）3D',
    defaultBloom: 0.72,
    flowerDiameterCm: 2.2,
    cutScale: 1.0,
    cutOffsetY: 0.04,
    potSize: 'tenGo',
    buildCut: buildNoibaraRose,
  },
  hamanasu: {
    key: 'hamanasu',
    titleEn: 'Rosa rugosa',
    titleJp: '日本原種（ハマナス）— 紅紫の大輪一重咲き · ちりめんツヤ葉と針状トゲ（約7〜9cm）',
    pottedTitleJp: '日本原種（ハマナス）— Sp（落葉低木シュラブ）· 株立ち自然樹形 · 大輪一重（約7〜9cm）· 10号角深鉢',
    docTitle: 'Rosa rugosa — ハマナス（浜茄子）3D',
    defaultBloom: 0.7,
    flowerDiameterCm: 8.0,
    cutScale: 1.0,
    cutOffsetY: 0.04,
    potSize: 'tenGo',
    buildCut: buildHamanasuRose,
  },
  silkRoad: {
    key: 'silkRoad',
    titleEn: 'Silk Road',
    titleJp: 'ロサオリエンティス プログレッシオ — オレンジ〜コーラルピンクの繊細ロゼット咲き · 丸っこい照り葉 · 小中輪（約5.5〜6.5cm）',
    pottedTitleJp: 'ロサオリエンティス プログレッシオ — S（横張りシュラブ）· オベリスク仕立て · 小中輪房咲き（約5.5〜6.5cm）· 10号角深鉢',
    docTitle: 'Silk Road — ロサオリエンティス シルクロード 3D',
    defaultBloom: 0.72,
    flowerDiameterCm: 6.0,
    cutScale: 1.0,
    cutOffsetY: 0.04,
    potSize: 'tenGo',
    buildCut: buildSilkRoadRose,
  },
};

interface CameraPreset {
  position: THREE.Vector3;
  target: THREE.Vector3;
}

const CUT_CAMERA_PRESETS: Record<CameraPresetKey, CameraPreset> = {
  // 正面：シルエットと茎・葉のバランスを美しく収める
  front: {
    position: new THREE.Vector3(0.45, 0.55, 7.6),
    target: new THREE.Vector3(0.0, -0.55, 0.0),
  },
  // 斜め上：花弁の重なりと黄金角スパイラルが一番映える鑑賞角
  threeQuarter: {
    position: new THREE.Vector3(3.4, 3.15, 4.6),
    target: new THREE.Vector3(0.0, -0.05, 0.0),
  },
  // 真上：葉序（黄金角 137.5°）の渦と花芯を鑑賞
  top: {
    position: new THREE.Vector3(0.01, 4.55, 0.35),
    target: new THREE.Vector3(0.0, 0.65, 0.0),
  },
  // 接写：花弁の質感と重なりに迫るマクロ視点
  closeup: {
    position: new THREE.Vector3(1.25, 1.8, 2.35),
    target: new THREE.Vector3(0.0, 0.85, 0.0),
  },
  // リセット：初期アングル（斜め上の美しい全体構図）
  reset: {
    position: new THREE.Vector3(3.2, 2.75, 6.2),
    target: new THREE.Vector3(-0.04, -0.35, 0.0),
  },
};

// Consistent scale-comparison framing for 10号角深鉢 so switching cultivars
// directly shows the real tree height & growth-habit differences (FL vs HT vs Shrub Obelisk)!
const POTTED_CAMERA_PRESETS: Record<CameraPresetKey, CameraPreset> = {
  front: {
    position: new THREE.Vector3(0.0, 9.5, 32.5),
    target: new THREE.Vector3(0.0, 8.8, 0.0),
  },
  threeQuarter: {
    position: new THREE.Vector3(16.2, 16.0, 23.0),
    target: new THREE.Vector3(0.0, 8.4, 0.0),
  },
  top: {
    position: new THREE.Vector3(0.1, 29.0, 2.5),
    target: new THREE.Vector3(0.0, 8.5, 0.0),
  },
  closeup: {
    // Dynamically overridden to focus the active cultivar's hero bloom/cluster
    position: new THREE.Vector3(3.8, 11.2, 5.2),
    target: new THREE.Vector3(0.0, 9.6, 0.0),
  },
  reset: {
    position: new THREE.Vector3(14.6, 13.8, 29.8),
    target: new THREE.Vector3(0.0, 8.8, 0.0),
  },
};

// Dedicated framing for compact miniature roses in a 6号角深鉢 (~62 cm total height)
const POTTED_CAMERA_PRESETS_6GO: Record<CameraPresetKey, CameraPreset> = {
  front: {
    position: new THREE.Vector3(0.0, 4.4, 15.8),
    target: new THREE.Vector3(0.0, 3.35, 0.0),
  },
  threeQuarter: {
    position: new THREE.Vector3(8.0, 7.6, 11.4),
    target: new THREE.Vector3(0.0, 3.25, 0.0),
  },
  top: {
    position: new THREE.Vector3(0.08, 13.8, 1.35),
    target: new THREE.Vector3(0.0, 3.1, 0.0),
  },
  closeup: {
    position: new THREE.Vector3(2.2, 5.2, 3.0),
    target: new THREE.Vector3(0.0, 4.6, 0.0),
  },
  reset: {
    position: new THREE.Vector3(7.2, 6.9, 14.4),
    target: new THREE.Vector3(0.0, 3.35, 0.0),
  },
};

interface BackgroundTheme {
  label: string;
  color: string;
  fogColor: string;
  fogNear: number;
  fogFar: number;
  pottedFogNear: number;
  pottedFogFar: number;
  isLight: boolean;
  envIntensity: number;
  backdropGradient: [string, string];
}

const BACKGROUNDS: Record<BackgroundKey, BackgroundTheme> = {
  darkroom: {
    label: '暗室',
    color: '#0e0b0d',
    fogColor: '#0e0b0d',
    fogNear: 12,
    fogFar: 28,
    pottedFogNear: 46,
    pottedFogFar: 115,
    isLight: false,
    envIntensity: 0.44,
    backdropGradient: ['#28191d', '#0b0809'],
  },
  warmStudio: {
    label: '暖色スタジオ',
    color: '#e8ddd0',
    fogColor: '#e8ddd0',
    fogNear: 14,
    fogFar: 32,
    pottedFogNear: 50,
    pottedFogFar: 125,
    isLight: true,
    envIntensity: 0.56,
    backdropGradient: ['#f4ece2', '#cdbca8'],
  },
  gray: {
    label: 'グレー',
    color: '#46494e',
    fogColor: '#46494e',
    fogNear: 13,
    fogFar: 30,
    pottedFogNear: 48,
    pottedFogFar: 120,
    isLight: false,
    envIntensity: 0.44,
    backdropGradient: ['#656a71', '#2d3034'],
  },
};

/** Generates a soft radial vignette background texture so studio backgrounds have depth. */
function createBackdropTexture(innerHex: string, outerHex: string): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(
    size * 0.5,
    size * 0.44,
    size * 0.06,
    size * 0.5,
    size * 0.5,
    size * 0.72
  );
  grad.addColorStop(0, innerHex);
  grad.addColorStop(1, outerHex);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function init(): void {
  const container = document.getElementById('canvas-container');
  if (!container) return;

  const titleOverlay = document.querySelector('.title-overlay');
  const titleEnEl = document.getElementById('title-en');
  const titleJpEl = document.getElementById('title-jp');
  const titleHintEl = document.querySelector('.title-hint');
  const modeSwitcherEl = document.querySelector('.mode-switcher');
  const cultivarSwitcherEl = document.querySelector('.cultivar-switcher');
  const modeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.mode-btn'));
  const cultivarButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('.cultivar-btn')
  );

  const isCompactMobile = (): boolean =>
    window.matchMedia('(max-width: 640px), (max-height: 500px)').matches;

  function updateInteractionHint(): void {
    if (!titleHintEl) return;
    const isTouch = window.matchMedia('(pointer: coarse)').matches;
    titleHintEl.textContent = isTouch
      ? '1本指で回転 · ピンチで拡大 · 2本指で移動'
      : 'ドラッグで回転 · ホイールで拡大 · 右クリックでパン';
  }
  updateInteractionHint();

  // Optional URL parameters for deep-linking or previewing specific states
  const params = new URLSearchParams(window.location.search);
  const paramMode = params.get('mode');
  const initialMode: DisplayMode =
    paramMode === 'cut' || paramMode === 'potted' ? paramMode : 'potted';
  const paramRose = params.get('rose');
  const initialCultivar: CultivarKey =
    paramRose === 'krabat' ||
    paramRose === 'christiana' ||
    paramRose === 'enchantedPeace' ||
    paramRose === 'apricotChiffon' ||
    paramRose === 'sakuya' ||
    paramRose === 'celestial' ||
    paramRose === 'lilienthal' ||
    paramRose === 'pierreDeRonsard' ||
    paramRose === 'noibara' ||
    paramRose === 'hamanasu' ||
    paramRose === 'silkRoad'
      ? paramRose
      : 'apricotChiffon';
  const paramBg = params.get('bg');
  const initialBg: BackgroundKey =
    paramBg === 'darkroom' || paramBg === 'warmStudio' || paramBg === 'gray'
      ? paramBg
      : 'warmStudio';
  const paramBloomRaw = params.get('bloom');
  const parsedBloom = paramBloomRaw !== null ? Number(paramBloomRaw) : NaN;
  const initialBloom = Number.isFinite(parsedBloom)
    ? Math.max(0, Math.min(1, parsedBloom))
    : CULTIVARS[initialCultivar].defaultBloom;
  const paramView = params.get('view') as CameraPresetKey | null;
  const paramRimRaw = params.get('rim');
  const parsedRim = paramRimRaw !== null ? Number(paramRimRaw) : NaN;
  const initialRim = Number.isFinite(parsedRim) ? Math.max(0, Math.min(5, parsedRim)) : 2.65;

  // === Renderer ===
  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

  // === Scene & Environment ===
  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
  scene.environment = envRT.texture;
  scene.environmentIntensity = BACKGROUNDS.darkroom.envIntensity;

  let currentBgTexture: THREE.CanvasTexture | null = null;

  // === Camera & OrbitControls ===
  const BASE_FOV = 36;
  const camera = new THREE.PerspectiveCamera(
    BASE_FOV,
    window.innerWidth / Math.max(1, window.innerHeight),
    0.1,
    160
  );

  function updateCameraProjection(): void {
    const w = window.innerWidth;
    const h = Math.max(1, window.innerHeight);
    const aspect = w / h;
    camera.aspect = aspect;
    if (aspect < 1.0) {
      // Preserve generous horizontal framing on portrait phones without affecting desktop
      const baseRad = THREE.MathUtils.degToRad(BASE_FOV);
      const targetHalfTan = Math.tan(baseRad * 0.5) / Math.max(aspect, 0.56);
      const portraitFov = THREE.MathUtils.radToDeg(2 * Math.atan(targetHalfTan));
      camera.fov = Math.min(58, Math.max(BASE_FOV, portraitFov));
    } else {
      camera.fov = BASE_FOV;
    }
    camera.updateProjectionMatrix();
  }
  updateCameraProjection();

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.enablePan = true;
  controls.panSpeed = 0.7;
  controls.rotateSpeed = 0.65;
  controls.zoomSpeed = 0.85;
  controls.autoRotate = false;
  controls.autoRotateSpeed = 0.9;

  // === Smooth Camera Transition State ===
  let camTransition = {
    active: false,
    startPos: new THREE.Vector3(),
    endPos: new THREE.Vector3(),
    startTarget: new THREE.Vector3(),
    endTarget: new THREE.Vector3(),
    elapsed: 0,
    duration: 0.9,
  };

  controls.addEventListener('start', () => {
    camTransition.active = false;
  });

  // === State ===
  const state = {
    mode: initialMode as DisplayMode,
    cultivar: initialCultivar as CultivarKey,
    bloom: initialBloom,
    autoRotate: false,
    kelvin: 4900,
    keyIntensity: 3.35,
    keyAzimuth: 38, // degrees
    keyElevation: 50, // degrees
    ambientIntensity: 0.44,
    rimIntensity: initialRim,
    background: initialBg as BackgroundKey,
  };

  // === Lights ===
  const keyLight = new THREE.DirectionalLight('#fff4e8', state.keyIntensity);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.025;
  scene.add(keyLight);
  scene.add(keyLight.target);

  const ambientLight = new THREE.AmbientLight('#f7eef0', state.ambientIntensity * 0.55);
  scene.add(ambientLight);

  const hemiLight = new THREE.HemisphereLight('#f2e8eb', '#2a181b', state.ambientIntensity * 0.9);
  scene.add(hemiLight);

  const rimLight = new THREE.DirectionalLight('#ffe4e8', state.rimIntensity);
  scene.add(rimLight);
  scene.add(rimLight.target);

  const fillLight = new THREE.DirectionalLight('#eedce2', 0.56);
  scene.add(fillLight);

  function updateKeyLight(): void {
    const azRad = THREE.MathUtils.degToRad(state.keyAzimuth);
    const elRad = THREE.MathUtils.degToRad(state.keyElevation);
    const isPotted = state.mode === 'potted';
    const isSixGo = isPotted && CULTIVARS[state.cultivar].potSize === 'sixGo';
    const dist = isSixGo ? 16.0 : isPotted ? 26.0 : 7.5;
    const centerY = isSixGo ? 3.2 : isPotted ? 7.8 : 0.0;

    keyLight.target.position.set(0, centerY, 0);
    keyLight.target.updateMatrixWorld();

    keyLight.position.set(
      Math.cos(elRad) * Math.sin(azRad) * dist,
      centerY + Math.sin(elRad) * dist,
      Math.cos(elRad) * Math.cos(azRad) * dist
    );
    kelvinToColor(state.kelvin, keyLight.color);
    keyLight.intensity = state.keyIntensity;

    const shadowSize = isSixGo ? 6.2 : isPotted ? 13.5 : 4.2;
    keyLight.shadow.camera.near = isSixGo ? 2.5 : isPotted ? 4.0 : 1.0;
    keyLight.shadow.camera.far = isSixGo ? 38.0 : isPotted ? 62.0 : 20.0;
    keyLight.shadow.camera.left = -shadowSize;
    keyLight.shadow.camera.right = shadowSize;
    keyLight.shadow.camera.top = shadowSize;
    keyLight.shadow.camera.bottom = -shadowSize;
    keyLight.shadow.normalBias = isSixGo ? 0.032 : isPotted ? 0.045 : 0.025;
    keyLight.shadow.camera.updateProjectionMatrix();

    if (isSixGo) {
      rimLight.target.position.set(0, 3.4, 0);
      rimLight.target.updateMatrixWorld();
      rimLight.position.set(-8.2, 10.5, -9.4);
      fillLight.position.set(-6.5, 3.5, 8.5);
    } else if (isPotted) {
      rimLight.target.position.set(0, 8.0, 0);
      rimLight.target.updateMatrixWorld();
      rimLight.position.set(-14.0, 18.0, -16.0);
      fillLight.position.set(-11.0, 6.0, 14.0);
    } else {
      rimLight.target.position.set(0, 0, 0);
      rimLight.target.updateMatrixWorld();
      rimLight.position.set(-4.2, 3.6, -4.6);
      fillLight.position.set(-3.2, -0.6, 3.8);
    }
  }

  function updateAmbientAndRim(): void {
    ambientLight.intensity = state.ambientIntensity * 0.55;
    hemiLight.intensity = state.ambientIntensity * 0.9;
    rimLight.intensity = state.rimIntensity;
  }

  function updateExposure(): void {
    const theme = BACKGROUNDS[state.background];
    if (!theme) return;
    const baseExp = theme.isLight ? 0.98 : 1.08;
    const cultivarFactor =
      state.cultivar === 'noibara'
        ? 0.9
        : state.cultivar === 'christiana' || state.cultivar === 'pierreDeRonsard'
          ? 0.92
          : state.cultivar === 'celestial'
            ? 0.93
            : state.cultivar === 'enchantedPeace' ||
                state.cultivar === 'sakuya' ||
                state.cultivar === 'lilienthal'
              ? 0.94
              : state.cultivar === 'apricotChiffon' ||
                  state.cultivar === 'hamanasu' ||
                  state.cultivar === 'silkRoad'
                ? 0.95
                : 1.0;
    renderer.toneMappingExposure = baseExp * cultivarFactor;
  }

  function applyBackground(key: BackgroundKey): void {
    const theme = BACKGROUNDS[key];
    if (!theme) return;
    if (currentBgTexture) {
      currentBgTexture.dispose();
    }
    currentBgTexture = createBackdropTexture(theme.backdropGradient[0], theme.backdropGradient[1]);
    scene.background = currentBgTexture;
    const fogNear = state.mode === 'potted' ? theme.pottedFogNear : theme.fogNear;
    const fogFar = state.mode === 'potted' ? theme.pottedFogFar : theme.fogFar;
    scene.fog = new THREE.Fog(theme.fogColor, fogNear, fogFar);
    scene.environmentIntensity = theme.envIntensity;

    hemiLight.groundColor.set(theme.isLight ? '#8a7262' : '#2a181b');
    updateExposure();

    if (titleOverlay) {
      titleOverlay.classList.toggle('light-bg', theme.isLight);
    }
    if (modeSwitcherEl) {
      modeSwitcherEl.classList.toggle('light-bg', theme.isLight);
    }
    if (cultivarSwitcherEl) {
      cultivarSwitcherEl.classList.toggle('light-bg', theme.isLight);
    }
  }

  // === Rose Registries & Caches (Cut-Flower + Potted Mode) ===
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const cutRoseCache = new Map<CultivarKey, RoseAssembly>();
  const pottedRoseCache = new Map<CultivarKey, PottedRoseAssembly>();
  let activeRose: RoseAssembly | null = null;
  let activePottedRose: PottedRoseAssembly | null = null;

  function getOrBuildCutRose(key: CultivarKey): RoseAssembly {
    let cached = cutRoseCache.get(key);
    if (!cached) {
      const meta = CULTIVARS[key];
      cached = meta.buildCut(maxAniso, state.bloom);
      cached.group.scale.setScalar(meta.cutScale);
      cached.group.position.y = meta.cutOffsetY;
      cutRoseCache.set(key, cached);
    }
    return cached;
  }

  function getOrBuildPottedRose(key: CultivarKey): PottedRoseAssembly {
    let cached = pottedRoseCache.get(key);
    if (!cached) {
      cached = buildPottedRose(key, maxAniso, state.bloom);
      pottedRoseCache.set(key, cached);
    }
    return cached;
  }

  function resolveCameraPreset(presetKey: CameraPresetKey): CameraPreset {
    if (state.mode === 'cut') {
      return CUT_CAMERA_PRESETS[presetKey];
    }
    const isSixGo = CULTIVARS[state.cultivar].potSize === 'sixGo';
    if (presetKey === 'closeup' && activePottedRose) {
      const focus = activePottedRose.getHeroBloomFocus();
      // Place closeup camera radially outward & slightly above the hero bloom/cluster
      const rad = new THREE.Vector3(focus.x, 0, focus.z);
      if (rad.lengthSq() < 0.05) rad.set(0.45, 0, 1.0);
      rad.normalize();
      const pos = isSixGo
        ? focus
            .clone()
            .addScaledVector(rad, 2.25)
            .add(new THREE.Vector3(0.38, 0.92, 0.55))
        : state.cultivar === 'noibara'
          ? focus
              .clone()
              .addScaledVector(rad, 2.55)
              .add(new THREE.Vector3(0.42, 0.98, 0.62))
          : focus
              .clone()
              .addScaledVector(rad, 3.85)
              .add(new THREE.Vector3(0.65, 1.45, 0.95));
      return { position: pos, target: focus };
    }
    return isSixGo ? POTTED_CAMERA_PRESETS_6GO[presetKey] : POTTED_CAMERA_PRESETS[presetKey];
  }

  function snapToPreset(presetKey: CameraPresetKey): void {
    const preset = resolveCameraPreset(presetKey);
    camTransition.active = false;
    camera.position.copy(preset.position);
    controls.target.copy(preset.target);
    controls.update();
  }

  function goToPreset(presetKey: CameraPresetKey): void {
    const preset = resolveCameraPreset(presetKey);
    camTransition = {
      active: true,
      startPos: camera.position.clone(),
      endPos: preset.position.clone(),
      startTarget: controls.target.clone(),
      endTarget: preset.target.clone(),
      elapsed: 0,
      duration: 0.85,
    };
  }

  function applyControlsForMode(): void {
    if (state.mode === 'potted') {
      controls.minDistance = 2.1;
      controls.maxDistance = 56.0;
    } else {
      controls.minDistance = 1.15;
      controls.maxDistance = 14.0;
    }
  }

  let modeController: ReturnType<GUI['add']> | null = null;
  let cultivarController: ReturnType<GUI['add']> | null = null;

  function syncActiveAssembly(): void {
    const meta = CULTIVARS[state.cultivar];
    if (!meta) return;

    if (activeRose) {
      scene.remove(activeRose.group);
    }

    if (state.mode === 'potted') {
      const potted = getOrBuildPottedRose(state.cultivar);
      if (Math.abs(potted.getBloom() - state.bloom) > 1e-4) {
        potted.setBloom(state.bloom);
      }
      scene.add(potted.group);
      activeRose = potted;
      activePottedRose = potted;
    } else {
      const cut = getOrBuildCutRose(state.cultivar);
      if (Math.abs(cut.getBloom() - state.bloom) > 1e-4) {
        cut.setBloom(state.bloom);
      }
      scene.add(cut.group);
      activeRose = cut;
      activePottedRose = null;
    }

    if (titleEnEl) titleEnEl.textContent = meta.titleEn;
    if (titleJpEl) {
      titleJpEl.textContent = state.mode === 'potted' ? meta.pottedTitleJp : meta.titleJp;
    }
    document.title =
      state.mode === 'potted' ? `${meta.docTitle}（鉢植えモード）` : meta.docTitle;

    modeButtons.forEach((btn) => {
      const isMatch = btn.dataset.mode === state.mode;
      btn.classList.toggle('active', isMatch);
      btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
      if (btn.dataset.mode === 'potted') {
        btn.textContent = meta.potSize === 'sixGo' ? '鉢植え (6号鉢)' : '鉢植え (10号鉢)';
      }
    });

    cultivarButtons.forEach((btn) => {
      const isMatch = btn.dataset.cultivar === state.cultivar;
      btn.classList.toggle('active', isMatch);
      btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
      if (isMatch && isCompactMobile()) {
        btn.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
      }
    });

    updateExposure();
  }

  function selectCultivar(key: CultivarKey, syncGui = true, animateCameraOnPotChange = true): void {
    if (!(key in CULTIVARS)) return;
    const prevPotSize = CULTIVARS[state.cultivar].potSize;
    state.cultivar = key;
    const nextPotSize = CULTIVARS[state.cultivar].potSize;
    syncActiveAssembly();
    if (state.mode === 'potted' && prevPotSize !== nextPotSize) {
      updateKeyLight();
      if (animateCameraOnPotChange) {
        goToPreset('reset');
      } else {
        snapToPreset('reset');
      }
    }
    if (syncGui && cultivarController) {
      cultivarController.updateDisplay();
    }
  }

  function selectMode(mode: DisplayMode, syncGui = true, animateCamera = true): void {
    if (mode !== 'cut' && mode !== 'potted') return;
    const changed = state.mode !== mode;
    state.mode = mode;

    applyControlsForMode();
    updateKeyLight();
    applyBackground(state.background);
    syncActiveAssembly();

    if (changed) {
      if (animateCamera) {
        goToPreset('reset');
      } else {
        snapToPreset('reset');
      }
    }

    if (syncGui && modeController) {
      modeController.updateDisplay();
    }
  }

  modeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = btn.dataset.mode as DisplayMode | undefined;
      if (m === 'cut' || m === 'potted') {
        selectMode(m, true, true);
      }
    });
  });

  cultivarButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.cultivar as CultivarKey | undefined;
      if (key && key in CULTIVARS) {
        selectCultivar(key, true);
      }
    });
  });

  // Initial setup
  applyControlsForMode();
  updateKeyLight();
  updateAmbientAndRim();
  applyBackground(state.background);
  syncActiveAssembly();
  snapToPreset(
    paramView && paramView in CUT_CAMERA_PRESETS ? paramView : 'reset'
  );

  // === lil-gui Control Panel (top-right, collapsible) ===
  const gui = new GUI({ title: '鑑賞コントロール' });

  modeController = gui
    .add(state, 'mode', {
      '鉢植え (角深鉢)': 'potted',
      切り花: 'cut',
    })
    .name('表示モード')
    .onChange((val: DisplayMode) => {
      selectMode(val, false, true);
    });

  cultivarController = gui
    .add(state, 'cultivar', {
      アプリコットシフォン: 'apricotChiffon',
      エンチャンテッドピース: 'enchantedPeace',
      クリスティアーナ: 'christiana',
      クラバート: 'krabat',
      '木花姫 さくや': 'sakuya',
      'ザ セレスティアル': 'celestial',
      リリエンタール: 'lilienthal',
      ピエールドゥロンサール: 'pierreDeRonsard',
      ノイバラ: 'noibara',
      ハマナス: 'hamanasu',
      シルクロード: 'silkRoad',
    })
    .name('品種')
    .onChange((val: CultivarKey) => {
      selectCultivar(val, false);
    });

  const bloomController = gui
    .add(state, 'bloom', 0, 1, 0.01)
    .name('開き具合 (つぼみ〜満開)')
    .onChange((val: number) => {
      activeRose?.setBloom(val);
    });

  const camFolder = gui.addFolder('カメラ');
  const camActions = {
    front: () => goToPreset('front'),
    threeQuarter: () => goToPreset('threeQuarter'),
    top: () => goToPreset('top'),
    closeup: () => goToPreset('closeup'),
    reset: () => goToPreset('reset'),
  };
  camFolder.add(camActions, 'front').name('正面');
  camFolder.add(camActions, 'threeQuarter').name('斜め上');
  camFolder.add(camActions, 'top').name('真上');
  camFolder.add(camActions, 'closeup').name('接写');
  camFolder.add(camActions, 'reset').name('リセット');
  camFolder
    .add(state, 'autoRotate')
    .name('自動回転')
    .onChange((v: boolean) => {
      controls.autoRotate = v;
    });

  const lightFolder = gui.addFolder('メインライト');
  lightFolder
    .add(state, 'kelvin', 2200, 8000, 50)
    .name('色温度 (K)')
    .onChange(updateKeyLight);
  lightFolder
    .add(state, 'keyIntensity', 0, 6.0, 0.05)
    .name('強度')
    .onChange(updateKeyLight);
  lightFolder
    .add(state, 'keyAzimuth', -180, 180, 1)
    .name('水平角 (°)')
    .onChange(updateKeyLight);
  lightFolder
    .add(state, 'keyElevation', -15, 88, 1)
    .name('仰角 (°)')
    .onChange(updateKeyLight);

  const fillFolder = gui.addFolder('環境光・リムライト');
  fillFolder
    .add(state, 'ambientIntensity', 0, 2.0, 0.02)
    .name('環境光 強度')
    .onChange(updateAmbientAndRim);
  fillFolder
    .add(state, 'rimIntensity', 0, 5.0, 0.05)
    .name('リムライト 強度')
    .onChange(updateAmbientAndRim);

  const bgFolder = gui.addFolder('背景');
  const bgController = bgFolder
    .add(state, 'background', {
      暗室: 'darkroom',
      暖色スタジオ: 'warmStudio',
      グレー: 'gray',
    })
    .name('背景色')
    .onChange((key: BackgroundKey) => {
      applyBackground(key);
    });

  // On mobile viewports, start with lil-gui & sub-folders collapsed so the rose stays center-stage
  const paramGui = params.get('gui');
  if (isCompactMobile() && paramGui !== 'open') {
    camFolder.close();
    lightFolder.close();
    fillFolder.close();
    bgFolder.close();
    gui.close();
  } else if (isCompactMobile() && paramGui === 'open') {
    camFolder.close();
    lightFolder.close();
    fillFolder.close();
    bgFolder.close();
    gui.open();
  }

  // Expose lightweight viewer controls for interactive verification
  (window as unknown as Record<string, unknown>).__roseViewer = {
    setState: (opts: {
      mode?: DisplayMode;
      cultivar?: CultivarKey;
      bloom?: number;
      background?: BackgroundKey;
      view?: CameraPresetKey;
      guiOpen?: boolean;
    }) => {
      if (opts.background && opts.background in BACKGROUNDS) {
        state.background = opts.background;
        applyBackground(opts.background);
        bgController.updateDisplay();
      }
      if (opts.mode && (opts.mode === 'cut' || opts.mode === 'potted')) {
        selectMode(opts.mode, true, false);
      }
      if (typeof opts.bloom === 'number') {
        state.bloom = Math.max(0, Math.min(1, opts.bloom));
        activeRose?.setBloom(state.bloom);
        bloomController.updateDisplay();
      }
      if (opts.cultivar && opts.cultivar in CULTIVARS) {
        selectCultivar(opts.cultivar, true, false);
      }
      if (opts.view && opts.view in CUT_CAMERA_PRESETS) {
        snapToPreset(opts.view);
      }
      if (typeof opts.guiOpen === 'boolean') {
        if (opts.guiOpen) gui.open();
        else gui.close();
      }
      renderer.render(scene, camera);
    },
    getLayoutReport: () => {
      const rectOf = (el: Element | null) => {
        if (!el) return null;
        const r = el.getBoundingClientRect();
        return {
          left: Math.round(r.left),
          top: Math.round(r.top),
          right: Math.round(r.right),
          bottom: Math.round(r.bottom),
          width: Math.round(r.width),
          height: Math.round(r.height),
        };
      };
      return {
        viewport: { width: window.innerWidth, height: window.innerHeight, fov: Math.round(camera.fov * 10) / 10 },
        guiClosed: gui._closed,
        modeSwitcher: rectOf(modeSwitcherEl),
        cultivarSwitcher: rectOf(cultivarSwitcherEl),
        lilGui: rectOf(gui.domElement),
        titleOverlay: rectOf(titleOverlay),
      };
    },
    measureCutHeads: () => {
      const results: Record<string, { rawDiam: number; bloom: number; centerY: number }> = {};
      const box = new THREE.Box3();
      const meshBox = new THREE.Box3();
      for (const key of Object.keys(CULTIVARS) as CultivarKey[]) {
        const meta = CULTIVARS[key];
        const rose = getOrBuildCutRose(key);
        rose.setBloom(meta.defaultBloom);
        rose.group.updateMatrixWorld(true);
        // Measure the primary flower head (first FlowerHead group) petals only
        let primaryHead: THREE.Object3D | null = null;
        rose.group.traverse((obj) => {
          if (!primaryHead && obj.name.endsWith('FlowerHead')) {
            primaryHead = obj;
          }
        });
        box.makeEmpty();
        const target = primaryHead ?? rose.group;
        target.traverse((obj) => {
          if (obj instanceof THREE.Mesh && obj.name.includes('Petal')) {
            obj.geometry.computeBoundingBox();
            if (obj.geometry.boundingBox) {
              meshBox.copy(obj.geometry.boundingBox).applyMatrix4(obj.matrixWorld);
              box.union(meshBox);
            }
          }
        });
        const size = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(size);
        box.getCenter(center);
        results[key] = {
          rawDiam: Math.round(Math.max(size.x, size.z) * 1000) / 1000,
          bloom: meta.defaultBloom,
          centerY: Math.round(center.y * 1000) / 1000,
        };
      }
      return results;
    },
  };

  // === Resize Handler ===
  function onResize(): void {
    const w = window.innerWidth;
    const h = Math.max(1, window.innerHeight);
    updateCameraProjection();
    updateInteractionHint();
    renderer.setSize(w, h);
  }
  window.addEventListener('resize', onResize);

  // === Animation Loop ===
  const clock = new THREE.Clock();
  let animFrameId = 0;

  function animate(): void {
    animFrameId = requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.05);
    const elapsed = clock.elapsedTime;

    if (state.mode === 'potted' && activePottedRose) {
      // Pot & obelisk stay 100% grounded; only the plant canopy sways gently in the breeze!
      const swayAmp =
        state.cultivar === 'christiana' ||
        state.cultivar === 'lilienthal' ||
        state.cultivar === 'pierreDeRonsard' ||
        state.cultivar === 'silkRoad'
          ? 0.0012
          : 0.0042;
      activePottedRose.canopyGroup.rotation.z = Math.sin(elapsed * 0.48) * swayAmp;
      activePottedRose.canopyGroup.rotation.x = Math.cos(elapsed * 0.35) * swayAmp * 0.65;
    } else if (activeRose) {
      activeRose.group.rotation.z = Math.sin(elapsed * 0.42) * 0.008;
      activeRose.group.rotation.x = Math.cos(elapsed * 0.31) * 0.005;
    }

    if (camTransition.active) {
      camTransition.elapsed += dt;
      const rawT = Math.min(1, camTransition.elapsed / camTransition.duration);
      const eased = rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;
      camera.position.lerpVectors(camTransition.startPos, camTransition.endPos, eased);
      controls.target.lerpVectors(camTransition.startTarget, camTransition.endTarget, eased);
      if (rawT >= 1) {
        camTransition.active = false;
      }
    }

    controls.update();
    renderer.render(scene, camera);
  }

  animate();

  // Clean up on page unload
  window.addEventListener('beforeunload', () => {
    cancelAnimationFrame(animFrameId);
    window.removeEventListener('resize', onResize);
    gui.destroy();
    controls.dispose();
    cutRoseCache.forEach((rose) => rose.dispose());
    cutRoseCache.clear();
    pottedRoseCache.forEach((rose) => rose.dispose());
    pottedRoseCache.clear();
    if (currentBgTexture) currentBgTexture.dispose();
    envRT.dispose();
    pmrem.dispose();
    renderer.dispose();
  });
}

init();
