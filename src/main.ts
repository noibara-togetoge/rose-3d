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
import { buildChaleurRose } from './chaleurBuilder';
import { buildSimsalabimRose } from './simsalabimBuilder';
import { buildHommageABarbaraRose } from './hommageABarbaraBuilder';
import { buildChristianDiorRose } from './christianDiorBuilder';
import { buildQueenOfSwedenRose } from './queenOfSwedenBuilder';
import { buildGrahamThomasRose } from './grahamThomasBuilder';
import { buildEbbTideRose } from './ebbTideBuilder';
import { buildGrafinDianaRose } from './grafinDianaBuilder';
import { buildNovalisRose } from './novalisBuilder';
import { buildPottedRose, PottedRoseAssembly } from './pottedBuilder';
import type { PotSizeKey } from './potAndObelisk';
import { kelvinToColor } from './colorTemp';

type BackgroundKey = 'darkroom' | 'warmStudio' | 'gray';
type LightingSceneKey = 'studio' | 'morning' | 'goldenHour' | 'darkGallery' | 'neutralGray';
type CultivarKey =
  | 'chaleur'
  | 'silkRoad'
  | 'celestial'
  | 'lilienthal'
  | 'krabat'
  | 'sakuya'
  | 'apricotChiffon'
  | 'simsalabim'
  | 'christianDior'
  | 'enchantedPeace'
  | 'christiana'
  | 'pierreDeRonsard'
  | 'hommageABarbara'
  | 'queenOfSweden'
  | 'grahamThomas'
  | 'ebbTide'
  | 'grafinDiana'
  | 'novalis'
  | 'noibara'
  | 'hamanasu';
type DisplayMode = 'cut' | 'potted';
type CameraPresetKey = 'front' | 'threeQuarter' | 'top' | 'closeup' | 'reset';

interface CultivarMeta {
  key: CultivarKey;
  labelJp: string;
  dotClass: string;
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

const CULTIVAR_ORDER: CultivarKey[] = [
  'chaleur',
  'silkRoad',
  'celestial',
  'lilienthal',
  'krabat',
  'sakuya',
  'christianDior',
  'enchantedPeace',
  'pierreDeRonsard',
  'hommageABarbara',
  'simsalabim',
  'apricotChiffon',
  'christiana',
  'grafinDiana',
  'novalis',
  'queenOfSweden',
  'grahamThomas',
  'ebbTide',
  'noibara',
  'hamanasu',
];

interface LightingScenePreset {
  background: BackgroundKey;
  kelvin: number;
  keyIntensity: number;
  keyAzimuth: number;
  keyElevation: number;
  ambientIntensity: number;
  rimIntensity: number;
}

const LIGHTING_SCENES: Record<LightingSceneKey, LightingScenePreset> = {
  studio: {
    background: 'warmStudio',
    kelvin: 4900,
    keyIntensity: 3.35,
    keyAzimuth: 38,
    keyElevation: 50,
    ambientIntensity: 0.44,
    rimIntensity: 2.65,
  },
  morning: {
    background: 'warmStudio',
    kelvin: 5850,
    keyIntensity: 3.05,
    keyAzimuth: -42,
    keyElevation: 56,
    ambientIntensity: 0.58,
    rimIntensity: 2.15,
  },
  goldenHour: {
    background: 'warmStudio',
    kelvin: 3250,
    keyIntensity: 3.65,
    keyAzimuth: 64,
    keyElevation: 28,
    ambientIntensity: 0.42,
    rimIntensity: 3.2,
  },
  darkGallery: {
    background: 'darkroom',
    kelvin: 4400,
    keyIntensity: 3.6,
    keyAzimuth: 34,
    keyElevation: 48,
    ambientIntensity: 0.34,
    rimIntensity: 3.55,
  },
  neutralGray: {
    background: 'gray',
    kelvin: 5300,
    keyIntensity: 3.25,
    keyAzimuth: 36,
    keyElevation: 52,
    ambientIntensity: 0.48,
    rimIntensity: 2.6,
  },
};

function formatBloomStageBadge(cultivar: CultivarKey, bloom: number): string {
  const pct = Math.round(bloom * 100);
  if (cultivar === 'chaleur') {
    if (bloom < 0.18) return `開花 ${pct}% · 朱赤のつぼみ`;
    if (bloom < 0.46) return `開花 ${pct}% · 黄橙 宝珠弁カップ`;
    if (bloom < 0.68) return `開花 ${pct}% · コーラル八重`;
    if (bloom < 0.84) return `開花 ${pct}% · 濃紅紫ポンポン`;
    if (bloom < 0.93) return `開花 ${pct}% · 鮮桃ポンポン`;
    return `開花 ${pct}% · 淡桃ふんわり満開`;
  }
  if (cultivar === 'queenOfSweden') {
    if (bloom < 0.16) return `開花 ${pct}% · アプリコット桃のつぼみ`;
    if (bloom < 0.45) return `開花 ${pct}% · アプリコット桃カップ`;
    if (bloom < 0.78) return `開花 ${pct}% · 端正な浅カップ咲き`;
    return `開花 ${pct}% · 澄んだソフトピンク満開`;
  }
  if (cultivar === 'grahamThomas') {
    if (bloom < 0.16) return `開花 ${pct}% · 濃山吹のつぼみ`;
    if (bloom < 0.45) return `開花 ${pct}% · 山吹色ディープカップ`;
    if (bloom < 0.78) return `開花 ${pct}% · 純黄金カップ咲き`;
    return `開花 ${pct}% · クリーム黄金ロゼット満開`;
  }
  if (cultivar === 'ebbTide') {
    if (bloom < 0.16) return `開花 ${pct}% · 黒紫のつぼみ`;
    if (bloom < 0.45) return `開花 ${pct}% · 濃プラム紫カップ`;
    if (bloom < 0.78) return `開花 ${pct}% · スモーキープラム八重`;
    return `開花 ${pct}% · ブルーイング紫ロゼット満開`;
  }
  if (cultivar === 'grafinDiana') {
    if (bloom < 0.16) return `開花 ${pct}% · 黒紫のつぼみ`;
    if (bloom < 0.45) return `開花 ${pct}% · 濃ワイン紫カップ`;
    if (bloom < 0.78) return `開花 ${pct}% · 紫紅・半剣弁高芯`;
    return `開花 ${pct}% · 濃紫紅ロゼット満開`;
  }
  if (cultivar === 'novalis') {
    if (bloom < 0.16) return `開花 ${pct}% · 淡紫のつぼみ`;
    if (bloom < 0.45) return `開花 ${pct}% · 藤色・宝珠弁カップ`;
    if (bloom < 0.78) return `開花 ${pct}% · 澄んだ藤色ロゼット`;
    return `開花 ${pct}% · 反り返り藤色満開`;
  }
  if (bloom < 0.14) return `開花 ${pct}% · つぼみ`;
  if (bloom < 0.38) return `開花 ${pct}% · 咲き始め`;
  if (bloom < 0.64) return `開花 ${pct}% · 五〜七分咲き`;
  if (bloom < 0.88) return `開花 ${pct}% · 満開`;
  return `開花 ${pct}% · 開き切り`;
}

const CULTIVARS: Record<CultivarKey, CultivarMeta> = {
  apricotChiffon: {
    key: 'apricotChiffon',
    labelJp: 'アプリコットシフォン',
    dotClass: 'dot-apricot-chiffon',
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
  simsalabim: {
    key: 'simsalabim',
    labelJp: 'シムサラビン！',
    dotClass: 'dot-simsalabim',
    titleEn: 'Simsalabim!',
    titleJp: 'コルデス — 赤と白の不規則な絞り模様・一重〜半八重房咲き · 中輪（約6〜7cm）',
    pottedTitleJp: 'コルデス — FL（フロリバンダ / ADR）· コンパクト横張り木立 · 赤白絞りの一重〜半八重房咲き（約6〜7cm）· 10号角深鉢',
    docTitle: 'Simsalabim! — コルデス シムサラビン！ 3D',
    defaultBloom: 0.76,
    flowerDiameterCm: 6.5,
    cutScale: 1.0,
    cutOffsetY: 0.04,
    potSize: 'tenGo',
    buildCut: buildSimsalabimRose,
  },
  enchantedPeace: {
    key: 'enchantedPeace',
    labelJp: 'エンチャンテッドピース',
    dotClass: 'dot-enchanted-peace',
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
    labelJp: 'クリスティアーナ',
    dotClass: 'dot-christiana',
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
    labelJp: 'クラバート',
    dotClass: 'dot-krabat',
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
    labelJp: '木花姫 さくや',
    dotClass: 'dot-sakuya',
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
    labelJp: 'ザ セレスティアル',
    dotClass: 'dot-celestial',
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
    labelJp: 'リリエンタール',
    dotClass: 'dot-lilienthal',
    titleEn: 'Lilienthal',
    titleJp: 'ロサオリエンティス プログレッシオ — 藤色の半剣弁八重〜ロゼット咲き · 中輪（約7〜8cm）',
    pottedTitleJp: 'ロサオリエンティス プログレッシオ — S（シュラブ）· オベリスク仕立て · 中輪房咲き（約7〜8cm）· 10号角深鉢',
    docTitle: 'Lilienthal — ロサオリエンティス リリエンタール 3D',
    defaultBloom: 0.56,
    flowerDiameterCm: 7.5,
    cutScale: 0.7,
    cutOffsetY: 0.14,
    potSize: 'tenGo',
    buildCut: buildLilienthalRose,
  },
  pierreDeRonsard: {
    key: 'pierreDeRonsard',
    labelJp: 'ピエールドゥロンサール',
    dotClass: 'dot-pierre-de-ronsard',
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
  hommageABarbara: {
    key: 'hommageABarbara',
    labelJp: 'オマージュ ア バルバラ',
    dotClass: 'dot-hommage-a-barbara',
    titleEn: 'Hommage à Barbara',
    titleJp: 'デルバール — 深紅×黒赤ビロードの波状弁咲き · 中輪房咲き（約7〜8cm）',
    pottedTitleJp: 'デルバール — FL（フロリバンダ）· コンパクト木立ブッシュ · 深紅×黒赤ビロードの波状弁房咲き（約7〜8cm）· 10号角深鉢',
    docTitle: 'Hommage à Barbara — デルバール オマージュ ア バルバラ 3D',
    defaultBloom: 0.68,
    flowerDiameterCm: 7.5,
    cutScale: 0.78,
    cutOffsetY: -0.06,
    potSize: 'tenGo',
    buildCut: buildHommageABarbaraRose,
  },
  christianDior: {
    key: 'christianDior',
    labelJp: 'クリスチャンディオール',
    dotClass: 'dot-christian-dior',
    titleEn: 'Christian Dior',
    titleJp: 'メイアン — 深紅ビロードの重弁・剣弁高芯咲き · 巨大輪一輪咲き（約12〜15cm）',
    pottedTitleJp: 'メイアン — HT（ハイブリッドティー）· 堂々たる直立木立（1.5〜1.8m級）· 深紅巨大輪の一輪咲き（約12〜15cm）· 10号角深鉢',
    docTitle: 'Christian Dior — メイアン クリスチャン・ディオール 3D',
    defaultBloom: 0.58,
    flowerDiameterCm: 12.5,
    cutScale: 0.98,
    cutOffsetY: -0.25,
    potSize: 'tenGo',
    buildCut: buildChristianDiorRose,
  },
  noibara: {
    key: 'noibara',
    labelJp: 'ノイバラ',
    dotClass: 'dot-noibara',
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
    labelJp: 'ハマナス',
    dotClass: 'dot-hamanasu',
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
    labelJp: 'シルクロード',
    dotClass: 'dot-silk-road',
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
  chaleur: {
    key: 'chaleur',
    labelJp: 'シャルール',
    dotClass: 'dot-chaleur',
    titleEn: 'Chaleur',
    titleJp: 'ロサオリエンティス プログレッシオ — 朱赤の蕾から黄橙の宝珠弁カップ〜紅紫・淡桃の波状ポンポン八重へ移ろう · 中輪房咲き（約7〜8cm）',
    pottedTitleJp: 'ロサオリエンティス プログレッシオ — FL（フロリバンダ）· 横張り木立 · 咲き始めから満開で劇的に色と姿が変わる中輪房咲き · 10号角深鉢',
    docTitle: 'Chaleur — ロサオリエンティス シャルール 3D',
    defaultBloom: 0.78,
    flowerDiameterCm: 7.5,
    cutScale: 1.0,
    cutOffsetY: 0.04,
    potSize: 'tenGo',
    buildCut: buildChaleurRose,
  },
  queenOfSweden: {
    key: 'queenOfSweden',
    labelJp: 'クイーン オブ スウェーデン',
    dotClass: 'dot-queen-of-sweden',
    titleEn: 'Queen of Sweden',
    titleJp: 'デビッド・オースチン — 柔らかなアプリコット桃から澄んだソフトピンクへ移ろう端正な浅カップ咲き · 青緑マット葉 · 中輪（約7〜8cm）',
    pottedTitleJp: 'デビッド・オースチン — S（直立性イングリッシュローズ）· 凛と上向きに咲くスリム直立樹形 · 浅カップ中輪房咲き（約7〜8cm）· 10号角深鉢',
    docTitle: 'Queen of Sweden — デビッド・オースチン クイーン・オブ・スウェーデン 3D',
    defaultBloom: 0.66,
    flowerDiameterCm: 7.5,
    cutScale: 0.82,
    cutOffsetY: 0.04,
    potSize: 'tenGo',
    buildCut: buildQueenOfSwedenRose,
  },
  grahamThomas: {
    key: 'grahamThomas',
    labelJp: 'グラハム トーマス',
    dotClass: 'dot-graham-thomas',
    titleEn: 'Graham Thomas',
    titleJp: 'デビッド・オースチン（バラの殿堂）— 深みのある純山吹イエローのカップ〜ロゼット咲き · 明るい浅緑葉 · 中大輪（約8〜10cm）',
    pottedTitleJp: 'デビッド・オースチン（バラの殿堂）— S / CL（つる性イングリッシュローズ）· オベリスク仕立て · 濃山吹カップ房咲き（約8〜10cm）· 10号角深鉢',
    docTitle: 'Graham Thomas — デビッド・オースチン グラハム・トーマス 3D',
    defaultBloom: 0.64,
    flowerDiameterCm: 9.0,
    cutScale: 0.9,
    cutOffsetY: -0.06,
    potSize: 'tenGo',
    buildCut: buildGrahamThomasRose,
  },
  ebbTide: {
    key: 'ebbTide',
    labelJp: 'エブタイド',
    dotClass: 'dot-ebb-tide',
    titleEn: 'Ebb Tide',
    titleJp: 'ウィークスローズ — 深いスモーキープラム紫の波状カップ〜ロゼット咲き · 中輪房咲き（約7〜8cm）',
    pottedTitleJp: 'ウィークスローズ — FL（フロリバンダ）· コンパクト半横張り木立 · 濃プラム紫の波状弁房咲き（約7〜8cm）· 10号角深鉢',
    docTitle: 'Ebb Tide — ウィークスローズ エブタイド 3D',
    defaultBloom: 0.68,
    flowerDiameterCm: 7.5,
    cutScale: 0.8,
    cutOffsetY: -0.05,
    potSize: 'tenGo',
    buildCut: buildEbbTideRose,
  },
  grafinDiana: {
    key: 'grafinDiana',
    labelJp: 'グレーフィン ディアナ',
    dotClass: 'dot-grafin-diana',
    titleEn: 'Gräfin Diana',
    titleJp: 'コルデス（パルフュマ / ADR）— 黒紫の蕾から濃ワイン紫紅の半剣弁高芯〜ロゼット咲き · 濃緑照り葉 · 大輪（約10〜11cm）',
    pottedTitleJp: 'コルデス（パルフュマ / ADR）— HT / S（横張り木立シュラブ）· 強健濃緑照り葉 · 濃ワイン紫紅の大輪咲き（約10〜11cm）· 10号角深鉢',
    docTitle: 'Gräfin Diana — コルデス グレーフィン・ディアナ 3D',
    defaultBloom: 0.62,
    flowerDiameterCm: 10.8,
    cutScale: 0.94,
    cutOffsetY: -0.14,
    potSize: 'tenGo',
    buildCut: buildGrafinDianaRose,
  },
  novalis: {
    key: 'novalis',
    labelJp: 'ノヴァーリス',
    dotClass: 'dot-novalis',
    titleEn: 'Novalis',
    titleJp: 'コルデス（メルヘンローゼン / ADR）— 澄んだ青みの藤色・宝珠弁カップ〜80枚超の多弁ロゼット咲き · 中大輪房咲き（約9〜10cm）',
    pottedTitleJp: 'コルデス（メルヘンローゼン / ADR）— FL / S（直立木立ブッシュ）· 澄んだ藤色の宝珠弁多弁ロゼット房咲き（約9〜10cm）· 10号角深鉢',
    docTitle: 'Novalis — コルデス ノヴァーリス 3D',
    defaultBloom: 0.66,
    flowerDiameterCm: 9.5,
    cutScale: 0.9,
    cutOffsetY: -0.08,
    potSize: 'tenGo',
    buildCut: buildNovalisRose,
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
  const bloomStageBadgeEl = document.getElementById('bloom-stage-badge');
  const titleHintEl = document.querySelector('.title-hint');
  const modeSwitcherEl = document.querySelector('.mode-switcher');
  const cultivarPickerEl = document.getElementById('cultivar-picker');
  const cultivarBarEl = document.querySelector('.cultivar-bar');
  const cultivarTriggerEl = document.getElementById('cultivar-trigger') as HTMLButtonElement | null;
  const cultivarCatalogEl = document.getElementById('cultivar-catalog');
  const cultivarPrevBtn = document.getElementById('cultivar-prev') as HTMLButtonElement | null;
  const cultivarNextBtn = document.getElementById('cultivar-next') as HTMLButtonElement | null;
  const activeCultivarDotEl = document.getElementById('active-cultivar-dot');
  const activeCultivarNameEl = document.getElementById('active-cultivar-name');
  const activeCultivarCountEl = document.getElementById('active-cultivar-count');
  const uiRestoreBtn = document.getElementById('ui-restore-btn') as HTMLButtonElement | null;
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
      : 'ドラッグで回転 · ホイールで拡大 · ←/→ 品種切替 · H UI表示';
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
    paramRose === 'silkRoad' ||
    paramRose === 'chaleur' ||
    paramRose === 'simsalabim' ||
    paramRose === 'hommageABarbara' ||
    paramRose === 'christianDior' ||
    paramRose === 'queenOfSweden' ||
    paramRose === 'grahamThomas' ||
    paramRose === 'ebbTide' ||
    paramRose === 'grafinDiana' ||
    paramRose === 'novalis'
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
    bloomTimelapse: false,
    autoRotate: false,
    lightingScene: (initialBg === 'darkroom'
      ? 'darkGallery'
      : initialBg === 'gray'
        ? 'neutralGray'
        : 'studio') as LightingSceneKey,
    kelvin: 4900,
    keyIntensity: 3.35,
    keyAzimuth: 38, // degrees
    keyElevation: 50, // degrees
    ambientIntensity: 0.44,
    rimIntensity: initialRim,
    background: initialBg as BackgroundKey,
  };
  let uiHidden = false;
  let timelapseDir = 1;
  let timelapseHold = 0;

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
        : state.cultivar === 'grahamThomas'
          ? 0.91
          : state.cultivar === 'christiana' || state.cultivar === 'pierreDeRonsard'
            ? 0.92
            : state.cultivar === 'celestial' || state.cultivar === 'queenOfSweden'
              ? 0.93
              : state.cultivar === 'enchantedPeace' ||
                  state.cultivar === 'sakuya' ||
                  state.cultivar === 'lilienthal' ||
                  state.cultivar === 'simsalabim' ||
                  state.cultivar === 'novalis'
                ? 0.94
              : state.cultivar === 'apricotChiffon' ||
                  state.cultivar === 'hamanasu' ||
                  state.cultivar === 'silkRoad' ||
                  state.cultivar === 'chaleur'
                ? 0.95
                : state.cultivar === 'christianDior'
                  ? 0.97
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
    if (cultivarBarEl) {
      cultivarBarEl.classList.toggle('light-bg', theme.isLight);
    }
    if (cultivarCatalogEl) {
      cultivarCatalogEl.classList.toggle('light-bg', theme.isLight);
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

  let bloomController: ReturnType<GUI['add']> | null = null;
  let timelapseController: ReturnType<GUI['add']> | null = null;

  function updateBloomBadge(): void {
    if (bloomStageBadgeEl) {
      bloomStageBadgeEl.textContent = formatBloomStageBadge(state.cultivar, state.bloom);
    }
  }

  function setCatalogOpen(open: boolean): void {
    if (!cultivarCatalogEl || !cultivarTriggerEl) return;
    cultivarCatalogEl.hidden = !open;
    cultivarTriggerEl.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function setUiHidden(hidden: boolean): void {
    uiHidden = hidden;
    document.body.classList.toggle('ui-hidden', hidden);
    if (uiRestoreBtn) uiRestoreBtn.hidden = !hidden;
    if (hidden) setCatalogOpen(false);
  }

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
    updateBloomBadge();
    document.title =
      state.mode === 'potted' ? `${meta.docTitle}（鉢植えモード）` : meta.docTitle;

    if (activeCultivarDotEl) {
      activeCultivarDotEl.className = `cultivar-dot ${meta.dotClass}`;
    }
    if (activeCultivarNameEl) {
      activeCultivarNameEl.textContent = meta.labelJp;
    }
    if (activeCultivarCountEl) {
      const idx = CULTIVAR_ORDER.indexOf(state.cultivar);
      activeCultivarCountEl.textContent = `${idx + 1} / ${CULTIVAR_ORDER.length}`;
    }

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
    });

    updateExposure();
  }

  function selectCultivar(
    key: CultivarKey,
    useDefaultBloom = false,
    animateCameraOnPotChange = true
  ): void {
    if (!(key in CULTIVARS)) return;
    const prevPotSize = CULTIVARS[state.cultivar].potSize;
    state.cultivar = key;
    if (useDefaultBloom) {
      state.bloom = CULTIVARS[key].defaultBloom;
      state.bloomTimelapse = false;
      timelapseController?.updateDisplay();
      bloomController?.updateDisplay();
    }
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
  }

  function selectMode(mode: DisplayMode, animateCamera = true): void {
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
  }

  function stepCultivar(delta: number): void {
    const curIdx = CULTIVAR_ORDER.indexOf(state.cultivar);
    const nextIdx = (curIdx + delta + CULTIVAR_ORDER.length) % CULTIVAR_ORDER.length;
    selectCultivar(CULTIVAR_ORDER[nextIdx], true, true);
  }

  modeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = btn.dataset.mode as DisplayMode | undefined;
      if (m === 'cut' || m === 'potted') {
        selectMode(m, true);
      }
    });
  });

  cultivarTriggerEl?.addEventListener('click', () => {
    const isOpen = cultivarCatalogEl ? !cultivarCatalogEl.hidden : false;
    setCatalogOpen(!isOpen);
  });

  cultivarPrevBtn?.addEventListener('click', () => stepCultivar(-1));
  cultivarNextBtn?.addEventListener('click', () => stepCultivar(1));

  cultivarButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.cultivar as CultivarKey | undefined;
      if (key && key in CULTIVARS) {
        selectCultivar(key, true, true);
        setCatalogOpen(false);
      }
    });
  });

  document.addEventListener('click', (e) => {
    if (
      cultivarCatalogEl &&
      !cultivarCatalogEl.hidden &&
      cultivarPickerEl &&
      !cultivarPickerEl.contains(e.target as Node)
    ) {
      setCatalogOpen(false);
    }
  });

  uiRestoreBtn?.addEventListener('click', () => setUiHidden(false));

  window.addEventListener('keydown', (e) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.key === 'Escape') {
      setCatalogOpen(false);
      if (uiHidden) setUiHidden(false);
    } else if (e.key === 'ArrowLeft') {
      stepCultivar(-1);
    } else if (e.key === 'ArrowRight') {
      stepCultivar(1);
    } else if (e.key === 'h' || e.key === 'H') {
      setUiHidden(!uiHidden);
    } else if (e.key === ' ') {
      e.preventDefault();
      state.bloomTimelapse = !state.bloomTimelapse;
      timelapseController?.updateDisplay();
    }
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

  // === lil-gui Control Panel (top-right, focused & uncluttered) ===
  const gui = new GUI({ title: '鑑賞コントロール' });

  bloomController = gui
    .add(state, 'bloom', 0, 1, 0.01)
    .name('開き具合 (つぼみ〜満開)')
    .onChange((val: number) => {
      if (state.bloomTimelapse) {
        state.bloomTimelapse = false;
        timelapseController?.updateDisplay();
      }
      activeRose?.setBloom(val);
      updateBloomBadge();
    });

  timelapseController = gui
    .add(state, 'bloomTimelapse')
    .name('開花タイムラプス再生')
    .onChange((playing: boolean) => {
      if (playing && state.bloom > 0.96) {
        state.bloom = 0.0;
        timelapseDir = 1;
        timelapseHold = 0.4;
        activeRose?.setBloom(0.0);
        bloomController?.updateDisplay();
        updateBloomBadge();
      } else if (playing) {
        timelapseDir = 1;
        timelapseHold = 0;
      }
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

  const sceneFolder = gui.addFolder('照明・背景');
  let kelvinCtrl: ReturnType<GUI['add']>;
  let keyIntCtrl: ReturnType<GUI['add']>;
  let keyAzCtrl: ReturnType<GUI['add']>;
  let keyElCtrl: ReturnType<GUI['add']>;
  let ambCtrl: ReturnType<GUI['add']>;
  let rimCtrl: ReturnType<GUI['add']>;
  let bgController: ReturnType<GUI['add']>;

  sceneFolder
    .add(state, 'lightingScene', {
      '暖色スタジオ（標準）': 'studio',
      朝のやわらか光: 'morning',
      夕暮れゴールデン: 'goldenHour',
      暗室スポットライト: 'darkGallery',
      ニュートラルグレー: 'neutralGray',
    })
    .name('照明シーン')
    .onChange((sceneKey: LightingSceneKey) => {
      const p = LIGHTING_SCENES[sceneKey];
      if (!p) return;
      state.background = p.background;
      state.kelvin = p.kelvin;
      state.keyIntensity = p.keyIntensity;
      state.keyAzimuth = p.keyAzimuth;
      state.keyElevation = p.keyElevation;
      state.ambientIntensity = p.ambientIntensity;
      state.rimIntensity = p.rimIntensity;
      updateKeyLight();
      updateAmbientAndRim();
      applyBackground(state.background);
      kelvinCtrl.updateDisplay();
      keyIntCtrl.updateDisplay();
      keyAzCtrl.updateDisplay();
      keyElCtrl.updateDisplay();
      ambCtrl.updateDisplay();
      rimCtrl.updateDisplay();
      bgController.updateDisplay();
    });

  bgController = sceneFolder
    .add(state, 'background', {
      暖色スタジオ: 'warmStudio',
      暗室: 'darkroom',
      グレー: 'gray',
    })
    .name('背景色')
    .onChange((key: BackgroundKey) => {
      applyBackground(key);
    });

  // Advanced manual lighting tucked into a collapsed sub-folder to keep default panel compact!
  const advLightFolder = gui.addFolder('詳細ライティング');
  kelvinCtrl = advLightFolder
    .add(state, 'kelvin', 2200, 8000, 50)
    .name('色温度 (K)')
    .onChange(updateKeyLight);
  keyIntCtrl = advLightFolder
    .add(state, 'keyIntensity', 0, 6.0, 0.05)
    .name('メイン光 強度')
    .onChange(updateKeyLight);
  keyAzCtrl = advLightFolder
    .add(state, 'keyAzimuth', -180, 180, 1)
    .name('水平角 (°)')
    .onChange(updateKeyLight);
  keyElCtrl = advLightFolder
    .add(state, 'keyElevation', -15, 88, 1)
    .name('仰角 (°)')
    .onChange(updateKeyLight);
  ambCtrl = advLightFolder
    .add(state, 'ambientIntensity', 0, 2.0, 0.02)
    .name('環境光 強度')
    .onChange(updateAmbientAndRim);
  rimCtrl = advLightFolder
    .add(state, 'rimIntensity', 0, 5.0, 0.05)
    .name('リムライト 強度')
    .onChange(updateAmbientAndRim);
  advLightFolder.close();

  const viewActions = {
    capturePng: () => {
      renderer.render(scene, camera);
      const link = document.createElement('a');
      link.download = `${state.cultivar}-${state.mode}-${Math.round(state.bloom * 100)}.png`;
      link.href = renderer.domElement.toDataURL('image/png');
      link.click();
    },
    toggleUi: () => setUiHidden(true),
  };
  gui.add(viewActions, 'capturePng').name('画像を保存 (PNG)');
  gui.add(viewActions, 'toggleUi').name('UIを隠す (H)');

  // On mobile viewports, start with lil-gui & sub-folders collapsed so the rose stays center-stage
  const paramGui = params.get('gui');
  if (isCompactMobile() && paramGui !== 'open') {
    camFolder.close();
    sceneFolder.close();
    advLightFolder.close();
    gui.close();
  } else if (isCompactMobile() && paramGui === 'open') {
    camFolder.close();
    sceneFolder.close();
    advLightFolder.close();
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
        selectMode(opts.mode, false);
      }
      if (typeof opts.bloom === 'number') {
        state.bloom = Math.max(0, Math.min(1, opts.bloom));
        activeRose?.setBloom(state.bloom);
        bloomController?.updateDisplay();
        updateBloomBadge();
      }
      if (opts.cultivar && opts.cultivar in CULTIVARS) {
        selectCultivar(opts.cultivar, false, false);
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
        cultivarBar: rectOf(cultivarBarEl),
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

    if (state.bloomTimelapse && activeRose) {
      if (timelapseHold > 0) {
        timelapseHold -= dt;
      } else {
        // Gentle bloom timelapse (~11s bud -> full bloom, ~6s return) so Chaleur's color & form morph shines!
        const speed = timelapseDir > 0 ? 0.092 : 0.16;
        state.bloom = Math.max(0, Math.min(1, state.bloom + timelapseDir * speed * dt));
        activeRose.setBloom(state.bloom);
        bloomController?.updateDisplay();
        updateBloomBadge();
        if (state.bloom >= 1) {
          timelapseDir = -1;
          timelapseHold = 1.6;
        } else if (state.bloom <= 0) {
          timelapseDir = 1;
          timelapseHold = 0.9;
        }
      }
    }

    if (state.mode === 'potted' && activePottedRose) {
      // Pot & obelisk stay 100% grounded; only the plant canopy sways gently in the breeze!
      const swayAmp =
        state.cultivar === 'christiana' ||
        state.cultivar === 'lilienthal' ||
        state.cultivar === 'pierreDeRonsard' ||
        state.cultivar === 'silkRoad' ||
        state.cultivar === 'grahamThomas'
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
