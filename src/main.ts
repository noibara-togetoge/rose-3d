import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import GUI from 'lil-gui';
import { buildCrimsonRose, RoseAssembly } from './roseBuilder';
import { buildChristianaRose } from './christianaBuilder';
import { buildEnchantedPeaceRose } from './enchantedPeaceBuilder';
import { buildApricotChiffonRose } from './apricotChiffonBuilder';
import { kelvinToColor } from './colorTemp';

type BackgroundKey = 'darkroom' | 'warmStudio' | 'gray';
type CultivarKey = 'apricotChiffon' | 'enchantedPeace' | 'christiana' | 'krabat';

interface CultivarMeta {
  key: CultivarKey;
  titleEn: string;
  titleJp: string;
  docTitle: string;
  defaultBloom: number;
  build: (maxAnisotropy: number, initialBloom: number) => RoseAssembly;
}

const CULTIVARS: Record<CultivarKey, CultivarMeta> = {
  apricotChiffon: {
    key: 'apricotChiffon',
    titleEn: 'Apricot Chiffon',
    titleJp: 'コルデス — アプリコット〜桃の波状弁カップ咲き',
    docTitle: 'Apricot Chiffon — コルデス アプリコットシフォン 3D',
    defaultBloom: 0.62,
    build: buildApricotChiffonRose,
  },
  enchantedPeace: {
    key: 'enchantedPeace',
    titleEn: 'Enchanted Peace',
    titleJp: 'メイアン — 黄から桃覆輪の半剣弁高芯咲き',
    docTitle: 'Enchanted Peace — メイアン エンチャンテッド ピース 3D',
    defaultBloom: 0.56,
    build: buildEnchantedPeaceRose,
  },
  christiana: {
    key: 'christiana',
    titleEn: 'Herzogin Christiana',
    titleJp: 'コルデス — 白から淡桃のディープカップ咲き',
    docTitle: 'Herzogin Christiana — コルデス クリスティアーナ 3D',
    defaultBloom: 0.56,
    build: buildChristianaRose,
  },
  krabat: {
    key: 'krabat',
    titleEn: 'Krabat',
    titleJp: 'ロサオリエンティス — 黒赤ビロードの剣弁咲き',
    docTitle: 'Krabat — ロサオリエンティス クラバート 3D',
    defaultBloom: 0.56,
    build: buildCrimsonRose,
  },
};

interface CameraPreset {
  position: THREE.Vector3;
  target: THREE.Vector3;
}

const CAMERA_PRESETS: Record<string, CameraPreset> = {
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

interface BackgroundTheme {
  label: string;
  color: string;
  fogColor: string;
  fogNear: number;
  fogFar: number;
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
  const cultivarSwitcherEl = document.querySelector('.cultivar-switcher');
  const cultivarButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('.cultivar-btn')
  );

  // Optional URL parameters for deep-linking or previewing specific states
  const params = new URLSearchParams(window.location.search);
  const paramRose = params.get('rose');
  const initialCultivar: CultivarKey =
    paramRose === 'krabat' ||
    paramRose === 'christiana' ||
    paramRose === 'enchantedPeace' ||
    paramRose === 'apricotChiffon'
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
  const paramView = params.get('view');
  const initialPreset =
    paramView && paramView in CAMERA_PRESETS ? CAMERA_PRESETS[paramView] : CAMERA_PRESETS.reset;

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
  const camera = new THREE.PerspectiveCamera(36, window.innerWidth / window.innerHeight, 0.08, 60);
  camera.position.copy(initialPreset.position);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(initialPreset.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.enablePan = true;
  controls.panSpeed = 0.7;
  controls.rotateSpeed = 0.65;
  controls.zoomSpeed = 0.85;
  controls.minDistance = 1.15;
  controls.maxDistance = 14.0;
  controls.autoRotate = false;
  controls.autoRotateSpeed = 0.9;
  controls.update();

  // === Smooth Camera Transition State ===
  let camTransition: {
    active: boolean;
    startPos: THREE.Vector3;
    endPos: THREE.Vector3;
    startTarget: THREE.Vector3;
    endTarget: THREE.Vector3;
    elapsed: number;
    duration: number;
  } = {
    active: false,
    startPos: new THREE.Vector3(),
    endPos: new THREE.Vector3(),
    startTarget: new THREE.Vector3(),
    endTarget: new THREE.Vector3(),
    elapsed: 0,
    duration: 0.9,
  };

  function goToPreset(presetKey: keyof typeof CAMERA_PRESETS): void {
    const preset = CAMERA_PRESETS[presetKey];
    if (!preset) return;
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

  controls.addEventListener('start', () => {
    camTransition.active = false;
  });

  // === Lights ===
  const state = {
    cultivar: initialCultivar as CultivarKey,
    bloom: initialBloom,
    autoRotate: false,
    kelvin: 4900,
    keyIntensity: 3.35,
    keyAzimuth: 38, // degrees
    keyElevation: 50, // degrees
    ambientIntensity: 0.4,
    rimIntensity: 2.65,
    background: initialBg as BackgroundKey,
  };

  const keyLight = new THREE.DirectionalLight('#fff4e8', state.keyIntensity);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 1.0;
  keyLight.shadow.camera.far = 20.0;
  const shadowSize = 4.2;
  keyLight.shadow.camera.left = -shadowSize;
  keyLight.shadow.camera.right = shadowSize;
  keyLight.shadow.camera.top = shadowSize;
  keyLight.shadow.camera.bottom = -shadowSize;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.025;
  scene.add(keyLight);

  const ambientLight = new THREE.AmbientLight('#f7eef0', state.ambientIntensity * 0.55);
  scene.add(ambientLight);

  const hemiLight = new THREE.HemisphereLight('#f2e8eb', '#2a181b', state.ambientIntensity * 0.9);
  scene.add(hemiLight);

  const rimLight = new THREE.DirectionalLight('#ffe4e8', state.rimIntensity);
  rimLight.position.set(-4.2, 3.6, -4.6);
  scene.add(rimLight);

  const fillLight = new THREE.DirectionalLight('#eedce2', 0.56);
  fillLight.position.set(-3.2, -0.6, 3.8);
  scene.add(fillLight);

  function updateKeyLight(): void {
    const azRad = THREE.MathUtils.degToRad(state.keyAzimuth);
    const elRad = THREE.MathUtils.degToRad(state.keyElevation);
    const dist = 7.5;
    keyLight.position.set(
      Math.cos(elRad) * Math.sin(azRad) * dist,
      Math.sin(elRad) * dist,
      Math.cos(elRad) * Math.cos(azRad) * dist
    );
    kelvinToColor(state.kelvin, keyLight.color);
    keyLight.intensity = state.keyIntensity;
  }

  function updateAmbientAndRim(): void {
    ambientLight.intensity = state.ambientIntensity * 0.55;
    hemiLight.intensity = state.ambientIntensity * 0.9;
    rimLight.intensity = state.rimIntensity;
  }

  function updateExposure(): void {
    const theme = BACKGROUNDS[state.background];
    if (!theme) return;
    // Preserve highlight headroom on bright petals (white Christiana, yellow-coral Enchanted Peace & Apricot Chiffon)
    const baseExp = theme.isLight ? 0.98 : 1.08;
    const cultivarFactor =
      state.cultivar === 'christiana'
        ? 0.92
        : state.cultivar === 'enchantedPeace'
          ? 0.94
          : state.cultivar === 'apricotChiffon'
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
    scene.fog = new THREE.Fog(theme.fogColor, theme.fogNear, theme.fogFar);
    scene.environmentIntensity = theme.envIntensity;

    hemiLight.groundColor.set(theme.isLight ? '#8a7262' : '#2a181b');
    updateExposure();

    if (titleOverlay) {
      titleOverlay.classList.toggle('light-bg', theme.isLight);
    }
    if (cultivarSwitcherEl) {
      cultivarSwitcherEl.classList.toggle('light-bg', theme.isLight);
    }
  }

  // === Cultivar Rose Registry & Switching (Krabat + Christiana both preserved) ===
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const roseCache = new Map<CultivarKey, RoseAssembly>();
  let activeRose: RoseAssembly | null = null;

  function getOrBuildRose(key: CultivarKey): RoseAssembly {
    let cached = roseCache.get(key);
    if (!cached) {
      cached = CULTIVARS[key].build(maxAniso, state.bloom);
      roseCache.set(key, cached);
    }
    return cached;
  }

  let cultivarController: ReturnType<GUI['add']> | null = null;

  function selectCultivar(key: CultivarKey, syncGui = true): void {
    const meta = CULTIVARS[key];
    if (!meta) return;

    state.cultivar = key;

    if (activeRose) {
      scene.remove(activeRose.group);
    }

    const nextRose = getOrBuildRose(key);
    if (Math.abs(nextRose.getBloom() - state.bloom) > 1e-4) {
      nextRose.setBloom(state.bloom);
    }
    scene.add(nextRose.group);
    activeRose = nextRose;

    if (titleEnEl) titleEnEl.textContent = meta.titleEn;
    if (titleJpEl) titleJpEl.textContent = meta.titleJp;
    document.title = meta.docTitle;

    cultivarButtons.forEach((btn) => {
      const isMatch = btn.dataset.cultivar === key;
      btn.classList.toggle('active', isMatch);
      btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    });

    updateExposure();

    if (syncGui && cultivarController) {
      cultivarController.updateDisplay();
    }
  }

  cultivarButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.cultivar as CultivarKey | undefined;
      if (key && key in CULTIVARS) {
        selectCultivar(key, true);
      }
    });
  });

  updateKeyLight();
  updateAmbientAndRim();
  applyBackground(state.background);
  selectCultivar(state.cultivar, false);

  // === lil-gui Control Panel (top-right, collapsible) ===
  const gui = new GUI({ title: '鑑賞コントロール' });

  // Cultivar selector right at the top of the panel
  cultivarController = gui
    .add(state, 'cultivar', {
      アプリコットシフォン: 'apricotChiffon',
      エンチャンテッドピース: 'enchantedPeace',
      クリスティアーナ: 'christiana',
      クラバート: 'krabat',
    })
    .name('品種')
    .onChange((val: CultivarKey) => {
      selectCultivar(val, false);
    });

  // Bloom slider placed prominently near top
  const bloomController = gui
    .add(state, 'bloom', 0, 1, 0.01)
    .name('開き具合 (つぼみ〜満開)')
    .onChange((val: number) => {
      activeRose?.setBloom(val);
    });

  // Camera presets & auto-rotate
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

  // Main light controls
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

  // Ambient & rim light
  const fillFolder = gui.addFolder('環境光・リムライト');
  fillFolder
    .add(state, 'ambientIntensity', 0, 2.0, 0.02)
    .name('環境光 強度')
    .onChange(updateAmbientAndRim);
  fillFolder
    .add(state, 'rimIntensity', 0, 5.0, 0.05)
    .name('リムライト 強度')
    .onChange(updateAmbientAndRim);

  // Background switcher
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

  // Expose lightweight viewer controls for interactive verification
  (window as unknown as Record<string, unknown>).__roseViewer = {
    setState: (opts: {
      cultivar?: CultivarKey;
      bloom?: number;
      background?: BackgroundKey;
      view?: keyof typeof CAMERA_PRESETS;
    }) => {
      if (opts.background && opts.background in BACKGROUNDS) {
        state.background = opts.background;
        applyBackground(opts.background);
        bgController.updateDisplay();
      }
      if (typeof opts.bloom === 'number') {
        state.bloom = Math.max(0, Math.min(1, opts.bloom));
        activeRose?.setBloom(state.bloom);
        bloomController.updateDisplay();
      }
      if (opts.cultivar && opts.cultivar in CULTIVARS) {
        selectCultivar(opts.cultivar, true);
      }
      if (opts.view && opts.view in CAMERA_PRESETS) {
        const preset = CAMERA_PRESETS[opts.view];
        camTransition.active = false;
        camera.position.copy(preset.position);
        controls.target.copy(preset.target);
        controls.update();
      }
      renderer.render(scene, camera);
    },
  };

  // === Resize Handler ===
  function onResize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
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

    if (activeRose) {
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
    roseCache.forEach((rose) => rose.dispose());
    roseCache.clear();
    if (currentBgTexture) currentBgTexture.dispose();
    envRT.dispose();
    pmrem.dispose();
    renderer.dispose();
  });
}

init();
