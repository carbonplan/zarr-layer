import type { RegionState } from './region-state'
import { bandTextureKey } from './render-helpers'
import type { BandFormat } from './band-format'

/**
 * Pixel bytes the cache holds across its regions, CPU arrays and GPU
 * textures alike, the limit that governs it: region cost varies from
 * kilobytes (one small band) to tens of megabytes (many bands of a large
 * chunk), so no region count fits both.
 */
export const MAX_CACHED_REGION_BYTES = 512 * 1024 * 1024

/**
 * Regions the cache may keep however small they are: a bound on the count
 * of GL objects (a texture and three buffers each).
 */
export const MAX_CACHED_REGIONS = 1024

/**
 * Share of the cache one update may want; the rest is headroom for the
 * fallbacks shown while the wanted regions load.
 */
export const WANTED_CACHE_SHARE = 1 / 2
export const MAX_WANTED_REGION_BYTES =
  MAX_CACHED_REGION_BYTES * WANTED_CACHE_SHARE
export const MAX_WANTED_REGIONS = MAX_CACHED_REGIONS * WANTED_CACHE_SHARE

export interface RegionCacheLimits {
  maxBytes: number
  maxRegions: number
}

export const DEFAULT_REGION_CACHE_LIMITS: RegionCacheLimits = {
  maxBytes: MAX_CACHED_REGION_BYTES,
  maxRegions: MAX_CACHED_REGIONS,
}

/**
 * Bytes a region's pixel data occupies, on the CPU and on the GPU: its
 * textures, and the arrays a fetch left that no texture has taken yet. A
 * single band doubling as the interleaved data is counted once.
 */
export function regionByteLength(region: RegionState): number {
  let bytes =
    (region.data?.byteLength ?? 0) +
    region.textureBytes +
    region.bandTextureBytes
  for (const band of region.bandData.values()) {
    if (band !== region.data) bytes += band.byteLength
  }
  return bytes
}

/**
 * Bytes `regionByteLength` will count for a region once fetched and
 * uploaded, before it is: its texture alone, since uploading releases the
 * arrays. A band texture holds each band at its stored size; the main
 * texture holds up to four channels as float32.
 */
export function estimateRegionBytes({
  pixels,
  bands,
  bytesPerValue,
  interleaved,
}: {
  pixels: number
  bands: number
  bytesPerValue: number
  interleaved: boolean
}): number {
  if (interleaved) return pixels * Math.min(bands, 4) * 4
  return pixels * bands * bytesPerValue
}

export function makeRegionKey(
  levelIndex: number,
  regionX: number,
  regionY: number
): string {
  return `${levelIndex}:${regionX},${regionY}`
}

export function createRegionState(
  levelIndex: number,
  regionX: number,
  regionY: number,
  latIsAscending: boolean,
  selectorVersion: number
): RegionState {
  return {
    key: makeRegionKey(levelIndex, regionX, regionY),
    levelIndex,
    regionX,
    regionY,
    data: null,
    width: 0,
    height: 0,
    loading: false,
    requestId: null,
    failedSelectorVersion: null,
    retry: null,
    channels: 1,
    texture: null,
    textureUploaded: false,
    textureBytes: 0,
    vertexBuffer: null,
    pixCoordBuffer: null,
    indexBuffer: null,
    geometryUploaded: false,
    vertexArr: null,
    pixCoordArr: null,
    indexArr: null,
    indexCount: 0,
    mercatorBounds: null,
    meshBounds: null,
    texLatEdges: null,
    latIsAscending,
    selectorVersion,
    bandData: new Map(),
    bandTransform: null,
    bandTexture: null,
    bandTextureKey: null,
    bandTextureBytes: 0,
    levelMeta: null, // Set from snapshot in fetchRegion
  }
}

/**
 * The region's pixels have arrived, as arrays or as an uploaded texture.
 * Uploading releases the arrays, so `data` alone is not the test for whether
 * a region still needs fetching.
 */
export function hasRegionData(region: RegionState): boolean {
  return (
    !!region.data ||
    region.bandData.size > 0 ||
    region.textureUploaded ||
    region.bandTextureKey !== null
  )
}

/**
 * The region's fetch failed under this selector. It is left alone until the
 * selector changes, the level is reloaded, or the entry leaves the cache.
 */
export function isRegionFailed(
  region: RegionState,
  selectorVersion: number
): boolean {
  return region.failedSelectorVersion === selectorVersion
}

/** The region failed under this selector and its next attempt is not due. */
export function isRegionRetryPending(
  region: RegionState,
  selectorVersion: number,
  now: number
): boolean {
  return (
    region.retry !== null &&
    region.retry.selectorVersion === selectorVersion &&
    region.retry.at > now
  )
}

/**
 * The region has all CPU-side data required to upload and later draw its mesh.
 * Gates whether `ensureRegionGpuResources` is worth attempting — not whether
 * the region can be drawn, which also requires that upload to have succeeded.
 */
export function isRegionCpuReady(region: RegionState): boolean {
  return !!(
    hasRegionData(region) &&
    region.vertexArr &&
    region.pixCoordArr &&
    region.indexArr &&
    region.mercatorBounds &&
    region.meshBounds &&
    region.levelMeta
  )
}

/**
 * The region is drawable right now. Use this, never `isRegionCpuReady`, to
 * decide that a level covers the viewport: a level that displaces its
 * lower-resolution fallbacks on CPU state alone leaves nothing on screen if
 * its uploads then fail.
 *
 * `requiredBands` names the textures a custom shader samples. Pass the same
 * list the draw call uses, or a region whose main texture is resident but
 * whose bands are not would count towards coverage and then fail to draw.
 * Likewise `bandFormat` must be the format the shader's band sampler reads.
 */
export function isRegionGpuReady(
  region: RegionState,
  requiredBands?: readonly string[],
  bandFormat: BandFormat = 'float'
): boolean {
  if (!isRegionCpuReady(region) || !region.geometryUploaded) return false
  if (requiredBands && requiredBands.length > 0) {
    return region.bandTextureKey === bandTextureKey(requiredBands, bandFormat)
  }
  return region.textureUploaded
}

/**
 * Free the region's textures and stop counting their bytes. Geometry buffers
 * stay: the mesh does not depend on the data that was dropped.
 */
export function releaseRegionTextures(
  gl: WebGL2RenderingContext | WebGLRenderingContext,
  region: RegionState
): void {
  if (region.texture) gl.deleteTexture(region.texture)
  if (region.bandTexture) gl.deleteTexture(region.bandTexture)
  region.texture = null
  region.textureUploaded = false
  region.textureBytes = 0
  region.bandTexture = null
  region.bandTextureKey = null
  region.bandTextureBytes = 0
}

export function disposeRegion(
  gl: WebGL2RenderingContext | WebGLRenderingContext,
  region: RegionState
): void {
  if (region.texture) gl.deleteTexture(region.texture)
  if (region.vertexBuffer) gl.deleteBuffer(region.vertexBuffer)
  if (region.pixCoordBuffer) gl.deleteBuffer(region.pixCoordBuffer)
  if (region.indexBuffer) gl.deleteBuffer(region.indexBuffer)
  if (region.bandTexture) gl.deleteTexture(region.bandTexture)
}

export class RegionCache {
  private regions = new Map<string, RegionState>()
  private protectedKeys = new Set<string>()
  readonly limits: RegionCacheLimits

  constructor(limits: Partial<RegionCacheLimits> = {}) {
    this.limits = { ...DEFAULT_REGION_CACHE_LIMITS, ...limits }
  }

  get size(): number {
    return this.regions.size
  }
  get(key: string): RegionState | undefined {
    return this.regions.get(key)
  }
  set(key: string, region: RegionState): void {
    this.regions.set(key, region)
  }
  delete(key: string): boolean {
    return this.regions.delete(key)
  }
  values(): MapIterator<RegionState> {
    return this.regions.values()
  }
  entries(): MapIterator<[string, RegionState]> {
    return this.regions.entries()
  }
  [Symbol.iterator](): MapIterator<[string, RegionState]> {
    return this.regions[Symbol.iterator]()
  }
  isProtected(key: string): boolean {
    return this.protectedKeys.has(key)
  }

  /** Let every failed region be requested again. */
  clearFailures(): void {
    for (const region of this.regions.values()) {
      region.failedSelectorVersion = null
      region.retry = null
    }
  }

  /**
   * Protect `keys`, plus previously protected keys that `retain` keeps.
   */
  rebuildProtection(
    keys: Iterable<string>,
    retain?: (key: string) => boolean
  ): void {
    const nextProtected = new Set(keys)
    if (retain) {
      for (const key of this.protectedKeys) {
        if (retain(key)) nextProtected.add(key)
      }
    }
    this.protectedKeys = nextProtected
  }

  /**
   * Drop the pixels of unprotected regions fetched under an earlier
   * selector version, so they refetch when next wanted. Protected regions
   * keep theirs to show until their refetch lands. The geometry stays: it
   * does not depend on the selector.
   */
  releaseStale(gl: WebGL2RenderingContext, selectorVersion: number): void {
    for (const [key, region] of this.regions) {
      if (region.selectorVersion === selectorVersion) continue
      if (this.protectedKeys.has(key)) continue
      if (!hasRegionData(region)) continue
      releaseRegionTextures(gl, region)
      region.data = null
      region.bandData.clear()
      region.bandTransform = null
    }
  }

  /** Mark cached regions as just used, so eviction reaches them last. */
  touch(keys: Iterable<string>): void {
    for (const key of keys) {
      const region = this.regions.get(key)
      if (!region) continue
      this.regions.delete(key)
      this.regions.set(key, region)
    }
  }

  /**
   * Drop the least recently used unprotected regions until the cache is
   * within its byte and region limits. Protected regions stay even past
   * both.
   */
  evict(gl: WebGL2RenderingContext): void {
    const { maxBytes, maxRegions } = this.limits
    let totalBytes = 0
    for (const region of this.regions.values()) {
      totalBytes += regionByteLength(region)
    }
    let count = this.regions.size
    if (count <= maxRegions && totalBytes <= maxBytes) return
    const victims: string[] = []
    for (const [key, region] of this.regions) {
      if (count <= maxRegions && totalBytes <= maxBytes) break
      if (this.protectedKeys.has(key)) continue
      victims.push(key)
      totalBytes -= regionByteLength(region)
      count--
    }
    for (const key of victims) {
      disposeRegion(gl, this.regions.get(key)!)
      this.regions.delete(key)
    }
  }

  clear(gl: WebGL2RenderingContext | WebGLRenderingContext): void {
    for (const region of this.regions.values()) disposeRegion(gl, region)
    this.regions.clear()
    this.protectedKeys.clear()
  }
}
