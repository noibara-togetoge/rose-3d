import * as THREE from 'three';

export interface MergedMaterialPart {
  material: THREE.Material;
  geometry: THREE.BufferGeometry;
  castShadow: boolean;
  receiveShadow: boolean;
}

export interface FlowerHeadStage {
  parts: MergedMaterialPart[];
  setBloom: (bloom: number) => void;
  dispose: () => void;
}

export interface CultivarPottedKit {
  leafMaterial: THREE.MeshPhysicalMaterial;
  stemMaterial: THREE.MeshPhysicalMaterial;
  thornMaterial: THREE.MeshPhysicalMaterial;
  /** Creates an independent FlowerHeadStage (sharing this kit's textures & materials). */
  createStage: (initialBloom: number) => FlowerHeadStage;
  dispose: () => void;
}

interface MeshEntry {
  mesh: THREE.Mesh;
  vertOffset: number;
  vertCount: number;
  isDynamic: boolean;
}

interface DynamicMeshBucket {
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  entries: MeshEntry[];
  castShadow: boolean;
  receiveShadow: boolean;
  hasDynamic: boolean;
}

interface InstancedBakeBucket {
  inst: THREE.InstancedMesh;
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  clonedMaterial: boolean;
  basePos: Float32Array;
  baseNorm: Float32Array;
  baseVertCount: number;
  castShadow: boolean;
  receiveShadow: boolean;
  wasVisible: boolean;
}

const _mat4 = new THREE.Matrix4();
const _normMat3 = new THREE.Matrix3();
const _v = new THREE.Vector3();
const _n = new THREE.Vector3();

/**
 * Compiles a cultivar's `flowerHead` Group into a small set of merged `BufferGeometry`
 * parts (grouped by material) with fast in-place vertex updates on `setBloom()`.
 *
 * Shifts all vertices upward by `-receptacleJoinY` (e.g. +0.72) so that local `(0, 0, 0)`
 * sits precisely at the receptacle/pedicel attachment point!
 */
export function compileFlowerHeadStage(
  flowerHead: THREE.Group,
  setHeadBloom: (bloom: number) => void,
  disposeSource: () => void,
  receptacleJoinY = -0.72,
  syncDynamicColors = false
): FlowerHeadStage {
  const yShift = -receptacleJoinY;

  const meshByMaterial = new Map<THREE.Material, THREE.Mesh[]>();
  const instancedMeshes: THREE.InstancedMesh[] = [];

  flowerHead.traverse((obj) => {
    if (obj instanceof THREE.InstancedMesh) {
      instancedMeshes.push(obj);
    } else if (obj instanceof THREE.Mesh) {
      const mat = obj.material as THREE.Material;
      let list = meshByMaterial.get(mat);
      if (!list) {
        list = [];
        meshByMaterial.set(mat, list);
      }
      list.push(obj);
    }
  });

  const buckets: DynamicMeshBucket[] = [];
  const mergedGeometries: THREE.BufferGeometry[] = [];
  const clonedMaterials: THREE.Material[] = [];

  for (const [material, meshes] of meshByMaterial.entries()) {
    let totalVerts = 0;
    let totalIndices = 0;
    let anyColor = false;
    let castShadow = false;
    let receiveShadow = false;

    for (const m of meshes) {
      const geo = m.geometry;
      const posAttr = geo.getAttribute('position');
      if (!posAttr) continue;
      totalVerts += posAttr.count;
      const idx = geo.getIndex();
      totalIndices += idx ? idx.count : posAttr.count;
      if (geo.getAttribute('color')) anyColor = true;
      if (m.castShadow) castShadow = true;
      if (m.receiveShadow) receiveShadow = true;
    }

    if (totalVerts === 0) continue;

    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const colors = anyColor ? new Float32Array(totalVerts * 3) : null;
    const indices =
      totalVerts > 65535 ? new Uint32Array(totalIndices) : new Uint16Array(totalIndices);

    const entries: MeshEntry[] = [];
    let vOff = 0;
    let iOff = 0;
    let hasDynamic = false;

    for (const m of meshes) {
      const geo = m.geometry;
      const posAttr = geo.getAttribute('position');
      if (!posAttr) continue;
      const vCount = posAttr.count;

      const uvAttr = geo.getAttribute('uv');
      if (uvAttr) {
        const uvArr = uvAttr.array as Float32Array;
        uvs.set(uvArr.subarray(0, vCount * 2), vOff * 2);
      }

      if (colors) {
        const colAttr = geo.getAttribute('color');
        if (colAttr) {
          const colArr = colAttr.array as Float32Array;
          colors.set(colArr.subarray(0, vCount * 3), vOff * 3);
        } else {
          colors.fill(1, vOff * 3, (vOff + vCount) * 3);
        }
      }

      const idx = geo.getIndex();
      if (idx) {
        const srcIdx = idx.array;
        for (let k = 0; k < srcIdx.length; k++) {
          indices[iOff + k] = srcIdx[k] + vOff;
        }
        iOff += srcIdx.length;
      } else {
        for (let k = 0; k < vCount; k++) {
          indices[iOff + k] = vOff + k;
        }
        iOff += vCount;
      }

      const isDynamic = m.name.includes('Petal_') || m.name.includes('Sepal_');
      if (isDynamic) hasDynamic = true;

      entries.push({
        mesh: m,
        vertOffset: vOff,
        vertCount: vCount,
        isDynamic,
      });
      vOff += vCount;
    }

    const mergedGeo = new THREE.BufferGeometry();
    mergedGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    mergedGeo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    mergedGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    if (colors) {
      mergedGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    }
    mergedGeo.setIndex(new THREE.BufferAttribute(indices, 1));
    mergedGeometries.push(mergedGeo);

    buckets.push({
      geometry: mergedGeo,
      material,
      entries,
      castShadow,
      receiveShadow,
      hasDynamic,
    });
  }

  // Bake InstancedMeshes (stamens & pistils) into compact dynamic BufferGeometries
  const instBuckets: InstancedBakeBucket[] = [];
  for (const inst of instancedMeshes) {
    const baseGeo = inst.geometry;
    const basePosAttr = baseGeo.getAttribute('position');
    if (!basePosAttr) continue;
    if (!baseGeo.getAttribute('normal')) baseGeo.computeVertexNormals();
    const baseNormAttr = baseGeo.getAttribute('normal');
    const baseUvAttr = baseGeo.getAttribute('uv');
    const baseIdx = baseGeo.getIndex();

    const baseVertCount = basePosAttr.count;
    const count = inst.count;
    const totalVerts = baseVertCount * count;
    const baseIdxCount = baseIdx ? baseIdx.count : baseVertCount;
    const totalIndices = baseIdxCount * count;

    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const hasInstColor = Boolean(inst.instanceColor);
    const colors = hasInstColor ? new Float32Array(totalVerts * 3) : null;
    const indices =
      totalVerts > 65535 ? new Uint32Array(totalIndices) : new Uint16Array(totalIndices);

    const tmpColor = new THREE.Color();
    for (let c = 0; c < count; c++) {
      const vOff = c * baseVertCount;
      const iOff = c * baseIdxCount;

      if (baseUvAttr) {
        const srcUv = baseUvAttr.array as Float32Array;
        uvs.set(srcUv.subarray(0, baseVertCount * 2), vOff * 2);
      }

      if (colors && inst.instanceColor) {
        inst.getColorAt(c, tmpColor);
        for (let k = 0; k < baseVertCount; k++) {
          const ci = (vOff + k) * 3;
          colors[ci] = tmpColor.r;
          colors[ci + 1] = tmpColor.g;
          colors[ci + 2] = tmpColor.b;
        }
      }

      if (baseIdx) {
        const srcIdx = baseIdx.array;
        for (let k = 0; k < baseIdxCount; k++) {
          indices[iOff + k] = srcIdx[k] + vOff;
        }
      } else {
        for (let k = 0; k < baseVertCount; k++) {
          indices[iOff + k] = vOff + k;
        }
      }
    }

    const mergedGeo = new THREE.BufferGeometry();
    mergedGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    mergedGeo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    mergedGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    if (colors) {
      mergedGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    }
    mergedGeo.setIndex(new THREE.BufferAttribute(indices, 1));
    mergedGeometries.push(mergedGeo);

    let mat = inst.material as THREE.Material;
    let clonedMaterial = false;
    if (hasInstColor && !(mat as THREE.MeshPhysicalMaterial).vertexColors) {
      mat = mat.clone();
      (mat as THREE.MeshPhysicalMaterial).vertexColors = true;
      clonedMaterials.push(mat);
      clonedMaterial = true;
    }

    instBuckets.push({
      inst,
      geometry: mergedGeo,
      material: mat,
      clonedMaterial,
      basePos: new Float32Array(basePosAttr.array as Float32Array),
      baseNorm: new Float32Array(baseNormAttr.array as Float32Array),
      baseVertCount,
      castShadow: false,
      receiveShadow: inst.receiveShadow,
      wasVisible: true,
    });
  }

  function syncMeshBuckets(syncStatic: boolean): void {
    for (const bucket of buckets) {
      if (!syncStatic && !bucket.hasDynamic) continue;
      const dstPosAttr = bucket.geometry.getAttribute('position') as THREE.BufferAttribute;
      const dstNormAttr = bucket.geometry.getAttribute('normal') as THREE.BufferAttribute;
      const dstColAttr = syncDynamicColors
        ? (bucket.geometry.getAttribute('color') as THREE.BufferAttribute | undefined)
        : undefined;
      const dstPos = dstPosAttr.array as Float32Array;
      const dstNorm = dstNormAttr.array as Float32Array;
      const dstCol = dstColAttr ? (dstColAttr.array as Float32Array) : null;
      let colorsUpdated = false;

      for (const entry of bucket.entries) {
        if (!syncStatic && !entry.isDynamic) continue;
        const m = entry.mesh;
        const srcPosAttr = m.geometry.getAttribute('position') as THREE.BufferAttribute;
        let srcNormAttr = m.geometry.getAttribute('normal') as THREE.BufferAttribute | undefined;
        if (!srcNormAttr) {
          m.geometry.computeVertexNormals();
          srcNormAttr = m.geometry.getAttribute('normal') as THREE.BufferAttribute;
        }
        const srcPos = srcPosAttr.array as Float32Array;
        const srcNorm = srcNormAttr.array as Float32Array;

        const ry = m.rotation.y;
        const cosY = Math.cos(ry);
        const sinY = Math.sin(ry);
        const px = m.position.x;
        const py = m.position.y + yShift;
        const pz = m.position.z;

        const vCount = entry.vertCount;
        const base = entry.vertOffset * 3;
        for (let k = 0; k < vCount; k++) {
          const si = k * 3;
          const di = base + si;
          const sx = srcPos[si];
          const sy = srcPos[si + 1];
          const sz = srcPos[si + 2];

          dstPos[di] = sx * cosY + sz * sinY + px;
          dstPos[di + 1] = sy + py;
          dstPos[di + 2] = -sx * sinY + sz * cosY + pz;

          const nx = srcNorm[si];
          const ny = srcNorm[si + 1];
          const nz = srcNorm[si + 2];
          dstNorm[di] = nx * cosY + nz * sinY;
          dstNorm[di + 1] = ny;
          dstNorm[di + 2] = -nx * sinY + nz * cosY;
        }

        if (dstCol && entry.isDynamic) {
          const srcColAttr = m.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
          if (srcColAttr) {
            const srcCol = srcColAttr.array as Float32Array;
            dstCol.set(srcCol.subarray(0, vCount * 3), base);
            colorsUpdated = true;
          }
        }
      }

      dstPosAttr.needsUpdate = true;
      dstNormAttr.needsUpdate = true;
      if (dstColAttr && colorsUpdated) {
        dstColAttr.needsUpdate = true;
      }
      if (syncStatic) {
        bucket.geometry.computeBoundingSphere();
      }
    }
  }

  function syncInstancedBuckets(): void {
    for (const ib of instBuckets) {
      const visible =
        ib.inst.visible && (ib.inst.parent ? ib.inst.parent.visible : true);
      const dstPosAttr = ib.geometry.getAttribute('position') as THREE.BufferAttribute;
      const dstNormAttr = ib.geometry.getAttribute('normal') as THREE.BufferAttribute;
      const dstPos = dstPosAttr.array as Float32Array;
      const dstNorm = dstNormAttr.array as Float32Array;

      if (!visible) {
        if (ib.wasVisible) {
          dstPos.fill(0);
          dstPosAttr.needsUpdate = true;
          ib.wasVisible = false;
        }
        continue;
      }

      ib.wasVisible = true;
      const count = ib.inst.count;
      const bCount = ib.baseVertCount;
      const bPos = ib.basePos;
      const bNorm = ib.baseNorm;

      for (let c = 0; c < count; c++) {
        ib.inst.getMatrixAt(c, _mat4);
        _normMat3.getNormalMatrix(_mat4);
        const vOff = c * bCount * 3;

        for (let k = 0; k < bCount; k++) {
          const si = k * 3;
          const di = vOff + si;

          _v.set(bPos[si], bPos[si + 1], bPos[si + 2]).applyMatrix4(_mat4);
          dstPos[di] = _v.x;
          dstPos[di + 1] = _v.y + yShift;
          dstPos[di + 2] = _v.z;

          _n.set(bNorm[si], bNorm[si + 1], bNorm[si + 2])
            .applyMatrix3(_normMat3)
            .normalize();
          dstNorm[di] = _n.x;
          dstNorm[di + 1] = _n.y;
          dstNorm[di + 2] = _n.z;
        }
      }

      dstPosAttr.needsUpdate = true;
      dstNormAttr.needsUpdate = true;
    }
  }

  // Initial sync of both static & dynamic geometries
  syncMeshBuckets(true);
  syncInstancedBuckets();

  const parts: MergedMaterialPart[] = [
    ...buckets.map((b) => ({
      material: b.material,
      geometry: b.geometry,
      castShadow: b.castShadow,
      receiveShadow: b.receiveShadow,
    })),
    ...instBuckets.map((ib) => ({
      material: ib.material,
      geometry: ib.geometry,
      castShadow: ib.castShadow,
      receiveShadow: ib.receiveShadow,
    })),
  ];

  return {
    parts,
    setBloom: (bloom: number) => {
      setHeadBloom(bloom);
      syncMeshBuckets(false);
      syncInstancedBuckets();
    },
    dispose: () => {
      mergedGeometries.forEach((g) => g.dispose());
      clonedMaterials.forEach((m) => m.dispose());
      disposeSource();
    },
  };
}
