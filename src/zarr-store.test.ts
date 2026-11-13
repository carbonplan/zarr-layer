import { describe, it, expect } from 'vitest'
import { ZarrStore } from './zarr-store'
import {
  buildMemoryZarrStore,
  ramp,
  type MemoryStore,
} from './__fixtures__/memory-zarr'

/**
 * Integration test for the metadata → description pipeline. A hand-authored,
 * in-memory Zarr v3 store (no network/fs/GL) is driven through the real
 * `ZarrStore._initialize()` path, asserting that `describe()` reflects the
 * fixture's structure and that bounds / orientation are correctly DETECTED
 * from the coordinate arrays (not supplied explicitly).
 */

// 4-lat × 8-lon grid; coordinates are pixel centers on a 45° grid, lat ordered
// north-first (descending). Half-pixel expansion + global snap should yield an
// exactly-global extent, and the descending lat should be detected.
const LAT_CENTERS = [67.5, 22.5, -22.5, -67.5]
const LON_CENTERS = [-157.5, -112.5, -67.5, -22.5, 22.5, 67.5, 112.5, 157.5]

function makeStore(): MemoryStore {
  return buildMemoryZarrStore({
    arrays: [
      {
        name: 'temperature',
        shape: [2, 4, 8],
        chunkShape: [2, 4, 8],
        dtype: 'float32',
        fillValue: -9999,
        dimensionNames: ['time', 'lat', 'lon'],
        attributes: { scale_factor: 0.1, add_offset: 5 },
        chunks: { '0/0/0': ramp(2 * 4 * 8) },
      },
      {
        name: 'lat',
        shape: [4],
        chunkShape: [4],
        dimensionNames: ['lat'],
        chunks: { '0': LAT_CENTERS },
      },
      {
        name: 'lon',
        shape: [8],
        chunkShape: [8],
        dimensionNames: ['lon'],
        chunks: { '0': LON_CENTERS },
      },
    ],
  })
}

describe('ZarrStore (in-memory v3 fixture)', () => {
  it('reads array metadata into the store description', async () => {
    const store = new ZarrStore({
      customStore: makeStore(),
      variable: 'temperature',
      version: 3,
    })
    await store.initialized
    const d = store.describe()

    expect(d.dimensions).toEqual(['time', 'lat', 'lon'])
    expect(d.shape).toEqual([2, 4, 8])
    expect(d.chunks).toEqual([2, 4, 8])
    expect(d.dtype).toBe('float32')
    expect(d.fill_value).toBe(-9999)
    expect(d.scaleFactor).toBe(0.1)
    expect(d.addOffset).toBe(5)
    expect(d.resolutionLevels).toEqual([])
  })

  it('identifies spatial dimension indices', async () => {
    const store = new ZarrStore({
      customStore: makeStore(),
      variable: 'temperature',
      version: 3,
    })
    await store.initialized
    const { dimIndices } = store.describe()

    expect(dimIndices.lat?.index).toBe(1)
    expect(dimIndices.lon?.index).toBe(2)
    expect(dimIndices.time?.index).toBe(0)
  })

  it('detects bounds and orientation from coordinate arrays', async () => {
    const store = new ZarrStore({
      customStore: makeStore(),
      variable: 'temperature',
      version: 3,
    })
    await store.initialized
    const d = store.describe()

    // Half-pixel expansion (45° spacing → ±22.5°) + global snap → exactly global.
    expect(d.xyLimits).toEqual({ xMin: -180, xMax: 180, yMin: -90, yMax: 90 })
    // lat is north-first (67.5 → -67.5), so row 0 is north.
    expect(d.latIsAscending).toBe(false)
    // Degree-range bounds → EPSG:4326 inferred.
    expect(d.crs).toBe('EPSG:4326')
  })

  it('opens the variable array and decodes a chunk', async () => {
    const store = new ZarrStore({
      customStore: makeStore(),
      variable: 'temperature',
      version: 3,
    })
    await store.initialized

    const array = await store.getArray()
    const chunk = await array.getChunk([0, 0, 0])
    expect(Array.from(chunk.data as ArrayLike<number>)).toEqual(ramp(2 * 4 * 8))
  })

  it('infers EPSG:3857 from metric coordinates', async () => {
    const metric = buildMemoryZarrStore({
      arrays: [
        {
          name: 'temperature',
          shape: [4, 8],
          chunkShape: [4, 8],
          dimensionNames: ['lat', 'lon'],
        },
        {
          name: 'lat',
          shape: [4],
          chunkShape: [4],
          dimensionNames: ['lat'],
          chunks: { '0': [6e6, 2e6, -2e6, -6e6] },
        },
        {
          name: 'lon',
          shape: [8],
          chunkShape: [8],
          dimensionNames: ['lon'],
          chunks: { '0': [-1.4e7, -1e7, -6e6, -2e6, 2e6, 6e6, 1e7, 1.4e7] },
        },
      ],
    })
    const store = new ZarrStore({
      customStore: metric,
      variable: 'temperature',
      version: 3,
    })
    await store.initialized
    expect(store.describe().crs).toBe('EPSG:3857')
  })
})

/**
 * The multiscale parser (`_getPyramidMetadata`/`_parseLayoutMultiscale`)
 * recognizes the supported metadata layouts and resolves their levels, CRS,
 * and spatial defaults. Explicit bounds and orientation keep the tests without
 * slippy-map defaults focused on metadata parsing.
 */

/** Build a pyramid store: root `multiscales` attr + one variable array per level. */
function pyramidStore(multiscales: unknown, levels: string[]): MemoryStore {
  return buildMemoryZarrStore({
    attributes: { multiscales },
    arrays: levels.map((lvl) => ({
      name: `${lvl}/temperature`,
      shape: [256, 256],
      chunkShape: [256, 256],
      dimensionNames: ['lat', 'lon'],
    })),
  })
}

describe('ZarrStore multiscale metadata', () => {
  it('uses pixels_per_tile metadata for slippy-map spatial defaults', async () => {
    const store = new ZarrStore({
      customStore: pyramidStore(
        [
          {
            datasets: [
              { path: '0', pixels_per_tile: 256, crs: 'EPSG:4326' },
              { path: '1', pixels_per_tile: 256, crs: 'EPSG:4326' },
            ],
          },
        ],
        ['0', '1']
      ),
      variable: 'temperature',
      version: 3,
    })
    await store.initialized
    const d = store.describe()

    expect(d.levelAssets).toEqual(['0', '1'])
    expect(d.resolutionLevels.map((l) => l.asset)).toEqual(['0', '1'])
    expect(d.crs).toBe('EPSG:4326')
    // Slippy-map pyramids default to a global extent, north-first.
    expect(d.xyLimits).toEqual({ xMin: -180, xMax: 180, yMin: -90, yMax: 90 })
    expect(d.latIsAscending).toBe(false)
  })

  it('parses OME-NGFF resolution levels without pixels_per_tile', async () => {
    const store = new ZarrStore({
      customStore: pyramidStore(
        [{ datasets: [{ path: '0' }, { path: '1' }] }],
        ['0', '1']
      ),
      variable: 'temperature',
      version: 3,
      bounds: [-180, -90, 180, 90],
      latIsAscending: false,
    })
    await store.initialized
    const d = store.describe()

    expect(d.levelAssets).toEqual(['0', '1'])
    expect(d.resolutionLevels.map((l) => l.asset)).toEqual(['0', '1'])
    // Intentionally NOT pinned here:
    //  - crs: OME-NGFF metadata with absent CRS currently resolves to EPSG:3857
    //    (the classifier defaults there and bounds inference never demotes to
    //    EPSG:4326). That looks incidental rather than intentional, so we don't
    //    cement it — see the CRS-resolution test for the tiled default.
  })

  it('parses a zarr-conventions layout pyramid', async () => {
    const store = new ZarrStore({
      customStore: pyramidStore(
        {
          layout: [{ asset: '0' }, { asset: '1' }],
          crs: 'EPSG:4326',
        },
        ['0', '1']
      ),
      variable: 'temperature',
      version: 3,
      bounds: [-180, -90, 180, 90],
      latIsAscending: false,
    })
    await store.initialized
    const d = store.describe()

    expect(d.levelAssets).toEqual(['0', '1'])
    expect(d.crs).toBe('EPSG:4326')
    expect(d.resolutionLevels).toEqual([{ asset: '0' }, { asset: '1' }])
  })

  it('resolves the CRS of a tiled OME-NGFF pyramid from the dataset crs field', async () => {
    // `pixels_per_tile` marks these as slippy-map pyramids. One with absent CRS
    // conventionally defaults to Web Mercator, so pinning that default is
    // intentional; the no-`pixels_per_tile` case above leaves it unspecified.
    const crsFor = async (crs?: string) => {
      const dataset = {
        path: '0',
        pixels_per_tile: 256,
        ...(crs ? { crs } : {}),
      }
      const store = new ZarrStore({
        customStore: pyramidStore([{ datasets: [dataset] }], ['0']),
        variable: 'temperature',
        version: 3,
      })
      await store.initialized
      return store.describe().crs
    }
    expect(await crsFor(undefined)).toBe('EPSG:3857')
    expect(await crsFor('EPSG:4326')).toBe('EPSG:4326')
    expect(await crsFor('EPSG:3857')).toBe('EPSG:3857')
  })
})

describe('ZarrStore selector coordinates', () => {
  const storeWithTime = (time: {
    dtype?: 'float64' | 'int64'
    chunkShape: number[]
    chunks: Record<string, number[]>
    length: number
  }) =>
    buildMemoryZarrStore({
      attributes: { multiscales: [{ datasets: [{ path: '0' }] }] },
      arrays: [
        {
          name: '0/temperature',
          shape: [time.length, 4, 4],
          chunkShape: [1, 4, 4],
          dimensionNames: ['time', 'lat', 'lon'],
        },
        {
          name: '0/time',
          shape: [time.length],
          chunkShape: time.chunkShape,
          dtype: time.dtype ?? 'float64',
          dimensionNames: ['time'],
          chunks: time.chunks,
        },
      ],
    })

  const loadTime = async (customStore: MemoryStore) => {
    const store = new ZarrStore({
      customStore,
      variable: 'temperature',
      version: 3,
      bounds: [-180, -90, 180, 90],
      latIsAscending: false,
      coordinateKeys: ['time'],
    })
    await store.initialized
    return store.describe().coordinates.time
  }

  it('reads every chunk of a chunked coordinate array', async () => {
    const time = await loadTime(
      storeWithTime({
        length: 5,
        chunkShape: [2],
        chunks: { '0': [10, 20], '1': [30, 40], '2': [50, 0] },
      })
    )
    expect(time).toEqual([10, 20, 30, 40, 50])
  })

  it('converts int64 coordinates to numbers', async () => {
    const time = await loadTime(
      storeWithTime({
        length: 3,
        dtype: 'int64',
        chunkShape: [3],
        chunks: { '0': [100, 200, 300] },
      })
    )
    expect(time).toEqual([100, 200, 300])
    expect(time.indexOf(200)).toBe(1)
  })
})

describe('ZarrStore fill value', () => {
  it('keeps an int64 fill value as a number', async () => {
    const store = new ZarrStore({
      customStore: buildMemoryZarrStore({
        arrays: [
          {
            name: 'count',
            shape: [4, 4],
            chunkShape: [4, 4],
            dtype: 'int64',
            fillValue: -9999,
            dimensionNames: ['lat', 'lon'],
          },
        ],
      }),
      variable: 'count',
      version: 3,
      bounds: [-180, -90, 180, 90],
      latIsAscending: false,
    })
    await store.initialized
    expect(store.describe().fill_value).toBe(-9999)
  })
})
