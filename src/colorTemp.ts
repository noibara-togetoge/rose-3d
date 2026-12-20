import * as THREE from 'three';

/**
 * Converts a correlated color temperature in Kelvin (1000K..40000K, tuned for 2200K..8000K)
 * into a linear Three.js Color using Tanner Helland's approximation.
 */
export function kelvinToColor(kelvin: number, target = new THREE.Color()): THREE.Color {
  const temp = Math.max(1000, Math.min(40000, kelvin)) / 100;
  let r: number;
  let g: number;
  let b: number;

  if (temp <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(temp) - 161.1195681661;
    b = temp <= 19 ? 0 : 138.5177312231 * Math.log(temp - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(temp - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(temp - 60, -0.0755148492);
    b = 255;
  }

  r = Math.max(0, Math.min(255, r)) / 255;
  g = Math.max(0, Math.min(255, g)) / 255;
  b = Math.max(0, Math.min(255, b)) / 255;

  // Set as sRGB so Three.js converts cleanly to linear working color space
  return target.setRGB(r, g, b, THREE.SRGBColorSpace);
}
