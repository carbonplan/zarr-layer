import { describe, it, expect, vi } from 'vitest'
import {
  MAX_CACHED_REGIONS,
  RegionCache,
  estimateRegionBytes,
  regionByteLength,
  createRegionState,
  disposeRegion,
  hasRegionData,
  isRegionCpuReady,
  isRegionGpuReady,
  makeRegionKey,
  releaseRegionTextures,
} from './region-cache'
import type { RegionState } from './region-state'
import { bandTextureKey } from './render-helpers'

/**
 * Contract tests for the region cache: LRU eviction under a hard cap,
 * viewport-driven protection, and GL resource disposal. Protection semantics
 * pin the eviction fix (PR #75 review): the protected set is rebuilt from the
 * current viewport each update, never accumulated, so panning at a fixed zoom
 * can't grow the cache without bound.
 */

function fakeGl() {
  return {
    deleteTexture: vi.fn(),
    deleteBuffer: vi.fn(),
  } as unknown as WebGL2RenderingContext
}

function region(levelIndex: number, x: number, y: number): RegionState {
  return createRegionState(levelIndex, x, y, false, 0)
}

function fill(cache: RegionCache, count: number, levelIndex = 0): string[] {
  const keys: string[] = []
  for (let i = 0; i < count; i++) {
    const r = region(levelIndex, i, 0)
    cache.set(r.key, r)
    keys.push(r.key)
  }
  return keys
}

describe('makeRegionKey', () => {
  it('encodes level and coordinates', () => {
    expect(makeRegionKey(3, 7, 2)).toBe('3:7,2')
  })
})

describe('createRegionState', () => {
  it('stamps orientation and selector version with empty resources', () => {
    const r = createRegionState(2, 1, 4, true, 7)
    expect(r.key).toBe('2:1,4')
    expect(r.latIsAscending).toBe(true)
    expect(r.selectorVersion).toBe(7)
    expect(r.data).toBeNull()
    expect(r.texture).toBeNull()
    expect(r.vertexBuffer).toBeNull()
    expect(r.loading).toBe(false)
  })
})

function cpuReadyRegion() {
  const r = region(0, 0, 0)
  r.data = new Float32Array(4)
  r.vertexArr = new Float32Array(8)
  r.pixCoordArr = new Float32Array(8)
  r.indexArr = new Uint32Array([0, 1, 2])
  r.indexCount = 3
  r.mercatorBounds = { x0: 0, y0: 0, x1: 1, y1: 1 }
  r.meshBounds = { x0: 0, y0: 0, x1: 1, y1: 1 }
  r.levelMeta = { width: 2, height: 2, regionSize: [2, 2] }
  return r
}

describe('isRegionCpuReady', () => {
  it('requires CPU-side data, geometry arrays, bounds, and level meta', () => {
    expect(isRegionCpuReady(region(0, 0, 0))).toBe(false)
    expect(isRegionCpuReady(cpuReadyRegion())).toBe(true)
  })

  it('requires triangle indices', () => {
    const r = cpuReadyRegion()
    r.indexArr = null
    expect(isRegionCpuReady(r)).toBe(false)
  })

  it('requires the local mesh bounds', () => {
    const r = cpuReadyRegion()
    r.meshBounds = null
    expect(isRegionCpuReady(r)).toBe(false)
  })

  it('does not require GPU resources (uploads happen lazily at render)', () => {
    const r = cpuReadyRegion()
    expect(r.texture).toBeNull()
    expect(r.vertexBuffer).toBeNull()
    expect(isRegionCpuReady(r)).toBe(true)
  })
})

describe('isRegionGpuReady', () => {
  it('requires both uploads on top of CPU readiness', () => {
    const r = cpuReadyRegion()
    expect(isRegionGpuReady(r)).toBe(false)

    r.textureUploaded = true
    expect(isRegionGpuReady(r)).toBe(false)

    r.geometryUploaded = true
    expect(isRegionGpuReady(r)).toBe(true)
  })

  it('stays drawable once the upload has released the data', () => {
    const r = cpuReadyRegion()
    r.textureUploaded = true
    r.geometryUploaded = true
    r.data = null
    expect(isRegionGpuReady(r)).toBe(true)
  })

  it('is false once a failed refetch releases the texture too', () => {
    const r = cpuReadyRegion()
    r.texture = {} as WebGLTexture
    r.textureUploaded = true
    r.geometryUploaded = true
    r.data = null
    releaseRegionTextures(fakeGl(), r)
    expect(isRegionGpuReady(r)).toBe(false)
    expect(hasRegionData(r)).toBe(false)
  })

  it('requires the band textures a custom shader will sample', () => {
    const r = cpuReadyRegion()
    r.textureUploaded = true
    r.geometryUploaded = true
    // The main texture is resident, but a band-sampling shader draws from
    // textures that do not exist yet, so the region is not drawable.
    expect(isRegionGpuReady(r, ['red', 'green'])).toBe(false)

    r.bandTexture = {} as WebGLTexture
    r.bandTextureKey = bandTextureKey(['red'])
    expect(isRegionGpuReady(r, ['red', 'green'])).toBe(false)

    r.bandTextureKey = bandTextureKey(['red', 'green'])
    expect(isRegionGpuReady(r, ['red', 'green'])).toBe(true)
  })

  it('ignores the main texture when bands are required', () => {
    const r = cpuReadyRegion()
    r.geometryUploaded = true
    r.bandTexture = {} as WebGLTexture
    r.bandTextureKey = bandTextureKey(['red'])
    // Band rendering never creates a main texture.
    expect(r.textureUploaded).toBe(false)
    expect(isRegionGpuReady(r, ['red'])).toBe(true)
  })

  it('goes stale again when a refetch marks the uploads dirty', () => {
    const r = cpuReadyRegion()
    r.textureUploaded = true
    r.geometryUploaded = true

    // A refetch clears the texture flag; a regenerated mesh clears the other.
    r.textureUploaded = false
    expect(isRegionGpuReady(r)).toBe(false)
    expect(isRegionCpuReady(r)).toBe(true)
  })
})

describe('hasRegionData', () => {
  it('treats a resident band texture as the region data', () => {
    const r = region(0, 0, 0)
    expect(hasRegionData(r)).toBe(false)

    // Upload released the band arrays; refetching would be wasted work.
    r.bandTexture = {} as WebGLTexture
    r.bandTextureKey = bandTextureKey(['a'])
    expect(hasRegionData(r)).toBe(true)
  })

  it('treats an uploaded main texture as the region data', () => {
    const r = region(0, 0, 0)
    r.texture = {} as WebGLTexture
    r.textureUploaded = true
    expect(hasRegionData(r)).toBe(true)
  })
})

describe('disposeRegion', () => {
  it('deletes the texture, geometry buffers, and band texture', () => {
    const gl = fakeGl()
    const r = region(0, 0, 0)
    r.texture = {} as WebGLTexture
    r.vertexBuffer = {} as WebGLBuffer
    r.pixCoordBuffer = {} as WebGLBuffer
    r.indexBuffer = {} as WebGLBuffer
    r.bandTexture = {} as WebGLTexture

    disposeRegion(gl, r)
    expect(gl.deleteTexture).toHaveBeenCalledTimes(2) // main + band array
    expect(gl.deleteBuffer).toHaveBeenCalledTimes(3)
  })
})

describe('RegionCache.evict', () => {
  it('prunes oldest-first down to the cap', () => {
    const cache = new RegionCache({ maxRegions: 20 })
    const keys = fill(cache, 30)
    cache.evict(fakeGl())

    expect(cache.size).toBe(20)
    // The 10 oldest (insertion order) are gone; the newest all survive.
    for (const key of keys.slice(0, 10)) expect(cache.get(key)).toBeUndefined()
    for (const key of keys.slice(10)) expect(cache.get(key)).toBeDefined()
  })

  it('skips protected regions and evicts the oldest unprotected instead', () => {
    const cache = new RegionCache({ maxRegions: 20 })
    const keys = fill(cache, 25)
    cache.rebuildProtection(keys.slice(0, 5))
    cache.evict(fakeGl())

    expect(cache.size).toBe(20)
    for (const key of keys.slice(0, 5)) expect(cache.get(key)).toBeDefined()
    for (const key of keys.slice(5, 10)) expect(cache.get(key)).toBeUndefined()
  })

  it('stops when every region is protected (low-zoom safety valve)', () => {
    const cache = new RegionCache({ maxRegions: 20 })
    const keys = fill(cache, 40)
    cache.rebuildProtection(keys)
    cache.evict(fakeGl())
    expect(cache.size).toBe(40)
  })

  it('prunes oldest-first down to the byte budget', () => {
    const cache = new RegionCache()
    const keys = fill(cache, 10)
    for (const key of keys) {
      cache.get(key)!.bandData.set('a', new Float32Array(256))
    }
    // 10 regions of 1 KB each against a 4 KB budget.
    cache.limits.maxBytes = 4 * 1024
    cache.evict(fakeGl())

    expect(cache.size).toBe(4)
    for (const key of keys.slice(0, 6)) expect(cache.get(key)).toBeUndefined()
    for (const key of keys.slice(6)) expect(cache.get(key)).toBeDefined()
  })

  it('counts band textures once their arrays are released', () => {
    const cache = new RegionCache()
    const keys = fill(cache, 10)
    for (const key of keys) cache.get(key)!.bandTextureBytes = 1024
    cache.limits.maxBytes = 4 * 1024
    cache.evict(fakeGl())
    expect(cache.size).toBe(4)
  })

  it('keeps visible regions even when they alone exceed the byte budget', () => {
    const cache = new RegionCache()
    const keys = fill(cache, 4)
    for (const key of keys) {
      cache.get(key)!.bandData.set('a', new Float32Array(256))
    }
    cache.rebuildProtection(keys)
    cache.limits.maxBytes = 1024
    cache.evict(fakeGl())
    expect(cache.size).toBe(4)
  })

  it('keeps every region within the byte budget, up to the hard bound', () => {
    const cache = new RegionCache()
    const keys = fill(cache, 700)
    cache.evict(fakeGl())
    expect(cache.size).toBe(700)

    fill(cache, MAX_CACHED_REGIONS, 1)
    cache.evict(fakeGl())
    expect(cache.size).toBe(MAX_CACHED_REGIONS)
    for (const key of keys) expect(cache.get(key)).toBeUndefined()
  })

  it('keeps protected regions past the region bound and the byte limit', () => {
    const cache = new RegionCache({ maxBytes: 4 * 1024, maxRegions: 200 })
    const keys = fill(cache, 300)
    for (const key of keys) {
      cache.get(key)!.bandData.set('a', new Float32Array(256))
    }
    // Wanted and retained fallbacks, oldest first, well past both limits.
    const kept = keys.slice(0, 250)
    cache.rebuildProtection(kept)
    cache.evict(fakeGl())

    expect(cache.size).toBe(250)
    for (const key of kept) expect(cache.get(key)).toBeDefined()
  })

  it('evicts the least recently used first, not the first created', () => {
    const cache = new RegionCache({ maxRegions: 4 })
    const keys = fill(cache, 5)
    // The first region is used again after every later one was created.
    cache.touch([keys[0]])
    cache.evict(fakeGl())

    expect(cache.get(keys[0])).toBeDefined()
    expect(cache.get(keys[1])).toBeUndefined()
  })

  it('ignores touched keys the cache does not hold', () => {
    const cache = new RegionCache()
    const keys = fill(cache, 2)
    cache.touch(['9:9,9', keys[0]])
    expect([...cache.entries()].map(([key]) => key)).toEqual([keys[1], keys[0]])
  })

  it('disposes GL resources on eviction', () => {
    const gl = fakeGl()
    const cache = new RegionCache({ maxRegions: 4 })
    const keys = fill(cache, 5)
    const oldest = cache.get(keys[0])!
    oldest.texture = {} as WebGLTexture
    cache.evict(gl)
    expect(gl.deleteTexture).toHaveBeenCalledTimes(1)
  })
})

describe('region bytes', () => {
  it('counts a single band doubling as the interleaved data once', () => {
    const r = region(0, 0, 0)
    const band = new Float32Array(256)
    r.bandData.set('a', band)
    r.data = band
    expect(regionByteLength(r)).toBe(1024)
  })

  it('estimates the main texture alone, as the upload leaves it', () => {
    const r = region(0, 0, 0)
    r.textureBytes = 256 * 4
    const estimate = (bands: number) =>
      estimateRegionBytes({
        pixels: 256,
        bands,
        bytesPerValue: 4,
        interleaved: true,
      })
    expect(estimate(1)).toBe(regionByteLength(r))
    r.textureBytes = 256 * 2 * 4
    expect(estimate(2)).toBe(regionByteLength(r))
  })

  it('estimates a band texture at its stored size alone', () => {
    const r = region(0, 0, 0)
    r.bandTextureBytes = 2 * 256 * 2
    expect(
      estimateRegionBytes({
        pixels: 256,
        bands: 2,
        bytesPerValue: 2,
        interleaved: false,
      })
    ).toBe(regionByteLength(r))
  })
})

describe('RegionCache.rebuildProtection', () => {
  it('replaces protection with the visible set when the level covers the viewport', () => {
    const cache = new RegionCache()
    cache.rebuildProtection(['0:0,0', '1:5,5'])
    // Without `retain`, nothing from before is kept.
    cache.rebuildProtection(['1:1,1', '1:2,1'])

    expect(cache.isProtected('1:1,1')).toBe(true)
    expect(cache.isProtected('1:2,1')).toBe(true)
    expect(cache.isProtected('0:0,0')).toBe(false)
    expect(cache.isProtected('1:5,5')).toBe(false)
  })

  it('retains cross-level fallback keys while the level is not covered', () => {
    const cache = new RegionCache()
    cache.rebuildProtection(['0:0,0', '1:5,5'])
    // Now level 1 is current but not yet covering: keep other levels' keys,
    // drop level-1 keys that are no longer visible.
    cache.rebuildProtection(['1:1,1'], (key) => !key.startsWith('1:'))

    expect(cache.isProtected('1:1,1')).toBe(true)
    expect(cache.isProtected('0:0,0')).toBe(true) // other-level fallback kept
    expect(cache.isProtected('1:5,5')).toBe(false) // same-level, not visible
  })
})

describe('RegionCache.releaseStale', () => {
  function withData(cache: RegionCache, x: number, selectorVersion: number) {
    const r = createRegionState(0, x, 0, false, selectorVersion)
    r.data = new Float32Array([1])
    r.bandData.set('band', new Float32Array([1]))
    r.texture = {} as WebGLTexture
    r.textureUploaded = true
    r.vertexArr = new Float32Array(8)
    cache.set(r.key, r)
    return r
  }

  it('drops the pixels of unprotected regions from an earlier selector', () => {
    const gl = fakeGl()
    const cache = new RegionCache()
    const stale = withData(cache, 0, 0)
    const shown = withData(cache, 1, 0)
    const current = withData(cache, 2, 1)
    cache.rebuildProtection([shown.key])

    cache.releaseStale(gl, 1)

    expect(hasRegionData(stale)).toBe(false)
    expect(stale.vertexArr).not.toBeNull()
    expect(gl.deleteTexture).toHaveBeenCalledTimes(1)
    expect(hasRegionData(shown)).toBe(true)
    expect(hasRegionData(current)).toBe(true)
  })
})

describe('RegionCache.clear', () => {
  it('disposes everything and resets protection', () => {
    const gl = fakeGl()
    const cache = new RegionCache()
    const keys = fill(cache, 3)
    for (const key of keys) cache.get(key)!.texture = {} as WebGLTexture
    cache.rebuildProtection(keys)

    cache.clear(gl)
    expect(cache.size).toBe(0)
    expect(gl.deleteTexture).toHaveBeenCalledTimes(3)
    for (const key of keys) expect(cache.isProtected(key)).toBe(false)
  })
})
