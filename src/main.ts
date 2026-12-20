import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import GUI from 'lil-gui';
import { buildCrimsonRose } from './roseBuilder';
import { kelvinToColor } from './colorTemp';

type BackgroundKey = 'darkroom' | 'warmStudio' | 'gray';

interface CameraPreset {
  position: THREE.Vector3;
  target: THREE.Vector3;
}

const CAMERA_PRESETS: Record<string, CameraPreset> = {
  // 正面：高芯シルエットと茎・葉のバランスを美しく収める
  front: {
    position: new THREE.Vector3(0.45, 0.55, 7.6),
    target: new THREE.Vector3(0.0, -0.55, 0.0),
  },
  // 斜め上：剣弁の反りと黄金角スパイラルが一番映える鑑賞角
  threeQuarter: {
    position: new THREE.Vector3(3.4, 3.15, 4.6),
    target: new THREE.Vector3(0.0, -0.05, 0.0),
  },
  // 真上：葉序（黄金角 137.5°）の渦を鑑賞
  top: {
    position: new THREE.Vector3(0.01, 4.55, 0.35),
    target: new THREE.Vector3(0.0, 0.65, 0.0),
  },
  // 接写：ベルベット感と葉脈・剣弁の先端に迫るマクロ視点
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
  camera.position.copy(CAMERA_PRESETS.reset.position);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(CAMERA_PRESETS.reset.target);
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

  // Cancel preset transition if user interacts manually
  controls.addEventListener('start', () => {
    camTransition.active = false;
  });

  // === Lights ===
  const state = {
    bloom: 0.56,
    autoRotate: false,
    kelvin: 4900,
    keyIntensity: 3.35,
    keyAzimuth: 38, // degrees
    keyElevation: 50, // degrees
    ambientIntensity: 0.4,
    rimIntensity: 2.65,
    background: 'warmStudio' as BackgroundKey,
  };

  // Main key directional light (controlled by Kelvin, Intensity, Azimuth, Elevation)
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

  // Subtle ambient + hemisphere fill light for velvety shadow detail
  const ambientLight = new THREE.AmbientLight('#f7eef0', state.ambientIntensity * 0.55);
  scene.add(ambientLight);

  const hemiLight = new THREE.HemisphereLight('#f2e8eb', '#2a181b', state.ambientIntensity * 0.9);
  scene.add(hemiLight);

  // Rim / backlight to sculpt pointed star petal edges and bring out black-crimson velvet sheen
  const rimLight = new THREE.DirectionalLight('#ffe4e8', state.rimIntensity);
  rimLight.position.set(-4.2, 3.6, -4.6);
  scene.add(rimLight);

  // Gentle rose bounce light from front-low so deep black-burgundy inner petals stay legible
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

    // Slightly modulate rim/fill on bright studio background so the crimson stays dramatic
    hemiLight.groundColor.set(theme.isLight ? '#8a7262' : '#2a181b');
    renderer.toneMappingExposure = theme.isLight ? 0.98 : 1.08;

    if (titleOverlay) {
      titleOverlay.classList.toggle('light-bg', theme.isLight);
    }
  }

  updateKeyLight();
  updateAmbientAndRim();
  applyBackground(state.background);

  // === Build Procedural Crimson Rose ===
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const rose = buildCrimsonRose(maxAniso, state.bloom);
  scene.add(rose.group);

  // === lil-gui Control Panel (top-right, collapsible) ===
  const gui = new GUI({ title: '鑑賞コントロール' });

  // 6. Bloom slider placed prominently near top
  gui
    .add(state, 'bloom', 0, 1, 0.01)
    .name('開き具合 (つぼみ〜満開)')
    .onChange((val: number) => {
      rose.setBloom(val);
    });

  // 1. Camera presets & auto-rotate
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

  // 2 & 3. Main light controls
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

  // 4. Ambient & rim light
  const fillFolder = gui.addFolder('環境光・リムライト');
  fillFolder
    .add(state, 'ambientIntensity', 0, 2.0, 0.02)
    .name('環境光 強度')
    .onChange(updateAmbientAndRim);
  fillFolder
    .add(state, 'rimIntensity', 0, 5.0, 0.05)
    .name('リムライト 強度')
    .onChange(updateAmbientAndRim);

  // 5. Background switcher
  const bgFolder = gui.addFolder('背景');
  bgFolder
    .add(state, 'background', {
      暗室: 'darkroom',
      暖色スタジオ: 'warmStudio',
      グレー: 'gray',
    })
    .name('背景色')
    .onChange((key: BackgroundKey) => {
      applyBackground(key);
    });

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

    // Gentle living micro-sway (barely perceptible, adds botanical grace)
    rose.group.rotation.z = Math.sin(elapsed * 0.42) * 0.008;
    rose.group.rotation.x = Math.cos(elapsed * 0.31) * 0.005;

    // Smooth camera preset easing (cubic ease-in-out)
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
    rose.dispose();
    if (currentBgTexture) currentBgTexture.dispose();
    envRT.dispose();
    pmrem.dispose();
    renderer.dispose();
  });
}

init();
