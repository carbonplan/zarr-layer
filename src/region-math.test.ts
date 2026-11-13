import { describe, it, expect } from 'vitest'
import type * as zarr from 'zarrita'
import {
  computeRegionMercatorBounds,
  getCandidateRegions,
  getRegionBounds,
  getRegionSize,
  getRegionsInBounds,
  MAX_CACHED_REGION_BOXES,
  setBounded,
  type RegionBoxCache,
  longitudeWorldFraction,
  selectLevelForZoom,
  type RegionCoordinate,
} from './region-math'
import { createProjectionContext } from './projection-utils'
import { boundsToMercatorNorm } from './map-utils'
import { getTileLonLatBounds } from './tile-utils'
import type { ResolutionLevel } from './types'

/**
 * Pure viewport/level math: region grid enumeration, pixel↔geo bounds,
 * resolution-matched level selection. These functions take all state as
 * explicit inputs, so the tests double as a signature spec.
 */

const WORLD = { xMin: -180, xMax: 180, yMin: -90, yMax: 90 }

const identityTransformer = {
  forward: (lon: number, lat: number): [number, number] => [lon, lat],
  inverse: (x: number, y: number): [number, number] => [x, y],
}

function fakeArray(spec: {
  shape: number[]
  chunks?: number[]
  codecs?: unknown[]
}): zarr.Array<zarr.DataType> {
  return {
    shape: spec.shape,
    chunks: spec.chunks,
    codecs: spec.codecs ?? [],
  } as unknown as zarr.Array<zarr.DataType>
}

const LATLON_INDICES = {
  lat: { index: 0, name: 'lat', array: null },
  lon: { index: 1, name: 'lon', array: null },
}

describe('getRegionSize', () => {
  it('uses the chunk shape when chunks subdivide the array', () => {
    const array = fakeArray({ shape: [100, 200], chunks: [50, 100] })
    expect(getRegionSize(array, LATLON_INDICES)).toEqual([50, 100])
  })

  it('prefers the shard shape from a sharding codec', () => {
    const array = fakeArray({
      shape: [100, 200],
      chunks: [10, 10],
      codecs: [
        {
          name: 'sharding_indexed',
          configuration: { chunk_shape: [64, 128] },
        },
      ],
    })
    expect(getRegionSize(array, LATLON_INDICES)).toEqual([64, 128])
  })

  it('groups small chunks up to a minimum region size', () => {
    const array = fakeArray({
      shape: [4096, 4096],
      chunks: [4096, 4096],
      codecs: [
        { name: 'sharding_indexed', configuration: { chunk_shape: [32, 32] } },
      ],
    })
    expect(getRegionSize(array, LATLON_INDICES, 256)).toEqual([256, 256])
    // Rounded up to a whole number of chunks, per axis.
    expect(getRegionSize(array, LATLON_INDICES, 100)).toEqual([128, 128])
  })

  it('stops growing at the WebGL2 minimum texture size', () => {
    const small = fakeArray({ shape: [8192, 8192], chunks: [300, 300] })
    expect(getRegionSize(small, LATLON_INDICES, 4096)).toEqual([1800, 1800])
    const large = fakeArray({ shape: [8192, 8192], chunks: [3000, 3000] })
    expect(getRegionSize(large, LATLON_INDICES, 4096)).toEqual([3000, 3000])
  })

  it('grows each axis separately for non-square chunks', () => {
    const rows = fakeArray({ shape: [8192, 4096], chunks: [1, 4096] })
    // A chunk cannot be split, so the wide axis stays one chunk wide.
    expect(getRegionSize(rows, LATLON_INDICES, 256)).toEqual([256, 4096])
    const strips = fakeArray({ shape: [4096, 4096], chunks: [16, 1024] })
    expect(getRegionSize(strips, LATLON_INDICES, 256)).toEqual([256, 1024])
  })

  it('leaves chunks at or above the minimum alone', () => {
    const array = fakeArray({ shape: [1000, 2000], chunks: [256, 512] })
    expect(getRegionSize(array, LATLON_INDICES, 256)).toEqual([256, 512])
  })

  it('returns null for a single-chunk array', () => {
    const array = fakeArray({ shape: [100, 200], chunks: [100, 200] })
    expect(getRegionSize(array, LATLON_INDICES)).toBeNull()
  })

  it('returns null without spatial dimension indices', () => {
    const array = fakeArray({ shape: [100, 200], chunks: [50, 100] })
    expect(getRegionSize(array, {})).toBeNull()
  })
})

describe('longitudeWorldFraction', () => {
  it('is 1 for global and degenerate extents', () => {
    expect(longitudeWorldFraction({ xMin: -180, xMax: 180 })).toBe(1)
    expect(longitudeWorldFraction({ xMin: 0, xMax: 360 })).toBe(1)
    expect(longitudeWorldFraction({ xMin: 10, xMax: 10 })).toBe(1)
    expect(longitudeWorldFraction({ xMin: NaN, xMax: 10 })).toBe(1)
  })

  it('is the longitude span over 360 for regional extents', () => {
    expect(longitudeWorldFraction({ xMin: -90, xMax: 90 })).toBeCloseTo(0.5, 12)
  })

  it('unwraps antimeridian-crossing extents', () => {
    expect(longitudeWorldFraction({ xMin: 170, xMax: -170 })).toBeCloseTo(
      20 / 360,
      12
    )
  })
})

describe('getRegionBounds', () => {
  const levelMeta = {
    width: 360,
    height: 180,
    regionSize: [90, 180] as [number, number],
  }

  it('maps region (0,0) to the north-west corner when lat is descending', () => {
    const b = getRegionBounds({
      regionX: 0,
      regionY: 0,
      levelMeta,
      xyLimits: WORLD,
      latIsAscending: false,
    })
    expect(b).toEqual({ xMin: -180, xMax: 0, yMin: 0, yMax: 90 })
  })

  it('maps region (0,0) to the south-west corner when lat is ascending', () => {
    const b = getRegionBounds({
      regionX: 0,
      regionY: 0,
      levelMeta,
      xyLimits: WORLD,
      latIsAscending: true,
    })
    expect(b).toEqual({ xMin: -180, xMax: 0, yMin: -90, yMax: 0 })
  })

  it('clamps edge regions to the array extent', () => {
    const meta = {
      width: 300,
      height: 180,
      regionSize: [90, 180] as [number, number],
    }
    const b = getRegionBounds({
      regionX: 1,
      regionY: 0,
      levelMeta: meta,
      xyLimits: WORLD,
      latIsAscending: false,
    })
    // Pixel columns 180..300 of a 300px world span.
    expect(b.xMin).toBeCloseTo(-180 + (180 / 300) * 360, 9)
    expect(b.xMax).toBeCloseTo(180, 9)
  })

  it('falls back to the unit square without xyLimits', () => {
    const b = getRegionBounds({
      regionX: 0,
      regionY: 0,
      levelMeta,
      xyLimits: null,
      latIsAscending: false,
    })
    expect(b).toEqual({ xMin: 0, xMax: 1, yMin: 0, yMax: 1 })
  })
})

describe('getCandidateRegions', () => {
  const grid = {
    transformer: identityTransformer,
    numRegionsX: 40,
    numRegionsY: 20,
    regionW: 90,
    regionH: 90,
    width: 3600,
    height: 1800,
    xyLimits: WORLD,
    latIsAscending: false,
  }

  /**
   * Candidates are always a solid rectangle of the region grid, so its extent
   * plus the count pins the exact block — including the prefetch margin, which
   * a min/max range assertion would let drift to zero unnoticed.
   */
  const block = (candidates: RegionCoordinate[]) => {
    const xs = candidates.map((c) => c.regionX)
    const ys = candidates.map((c) => c.regionY)
    return {
      xMin: Math.min(...xs),
      xMax: Math.max(...xs),
      yMin: Math.min(...ys),
      yMax: Math.max(...ys),
      count: candidates.length,
    }
  }

  it('returns the viewport block padded by the prefetch margin', () => {
    // lon -10..10 -> px 1700..1900 -> columns 18..21, padded by 2 -> 16..23.
    // lat -10..10 north-first -> px rows 800..1000 -> rows 8..11 -> 6..13.
    expect(
      block(
        getCandidateRegions({
          ...grid,
          west: -10,
          south: -10,
          east: 10,
          north: 10,
        })
      )
    ).toEqual({ xMin: 16, xMax: 23, yMin: 6, yMax: 13, count: 8 * 8 })
  })

  it('mirrors the row block for ascending latitude', () => {
    // Asymmetric viewport: a box centered on the equator maps to the same rows
    // under either orientation, so it can't distinguish them.
    const northern = { ...grid, west: -10, south: 10, east: 10, north: 50 }
    expect(block(getCandidateRegions(northern))).toMatchObject({
      yMin: 2,
      yMax: 10,
    })
    expect(
      block(getCandidateRegions({ ...northern, latIsAscending: true }))
    ).toMatchObject({ yMin: 9, yMax: 17 })
  })

  it('widens the margin when some viewport samples fail to project', () => {
    // Samples above lat 5 fall outside the projection's valid domain, so the
    // sampled extent understates the viewport and the margin grows 2 -> 8.
    const partial = {
      forward: (lon: number, lat: number): [number, number] =>
        lat > 5 ? [NaN, NaN] : [lon, lat],
    }
    expect(
      block(
        getCandidateRegions({
          ...grid,
          transformer: partial,
          west: -10,
          south: -10,
          east: 10,
          north: 10,
        })
      )
    ).toEqual({ xMin: 10, xMax: 29, yMin: 1, yMax: 19, count: 20 * 19 })
  })

  it('widens to every X column when the viewport crosses the antimeridian', () => {
    // Unwrapped bounds (east past +180) are the discriminating case: the
    // sampled X span is narrow and would otherwise yield only the far-east
    // columns, but the projection folds source X back on itself so that span
    // no longer bounds the visible columns.
    const { xMin, xMax, yMin, yMax } = block(
      getCandidateRegions({
        ...grid,
        west: 170,
        south: -10,
        east: 190,
        north: 10,
      })
    )
    expect([xMin, xMax]).toEqual([0, grid.numRegionsX - 1])
    // Rows stay bounded by the viewport — only the X span is widened.
    expect([yMin, yMax]).toEqual([6, 13])

    // Wrapped bounds (east < west) get the same treatment.
    const wrapped = block(
      getCandidateRegions({
        ...grid,
        west: 170,
        south: -10,
        east: -170,
        north: 10,
      })
    )
    expect([wrapped.xMin, wrapped.xMax]).toEqual([0, grid.numRegionsX - 1])
  })

  it('widens to every X column when the viewport enters the part of the extent beyond 180', () => {
    // A node-registered extent reaches to -180.5, so 179.5..180 is its first
    // half cell; a viewport there samples as longitudes a turn away from it.
    expect(
      block(
        getCandidateRegions({
          ...grid,
          xyLimits: { ...WORLD, xMin: -180.5, xMax: 179.5 },
          wrapLongitude: true,
          west: 179.6,
          south: -10,
          east: 179.9,
          north: 10,
        })
      )
    ).toEqual({ xMin: 0, xMax: 39, yMin: 6, yMax: 13, count: 40 * 8 })
  })

  it('falls back to every region when no viewport sample projects', () => {
    const candidates = getCandidateRegions({
      ...grid,
      transformer: { forward: () => [NaN, NaN] },
      west: -10,
      south: -10,
      east: 10,
      north: 10,
    })
    expect(candidates).toHaveLength(grid.numRegionsX * grid.numRegionsY)
  })
})

describe('getRegionsInBounds', () => {
  const projection = createProjectionContext({
    crs: 'EPSG:4326',
    proj4def: null,
    xyLimits: WORLD,
  })
  const levelMeta = {
    width: 360,
    height: 180,
    regionSize: [90, 90] as [number, number],
  }
  const bounds = { west: -10, south: -10, east: 10, north: 10 }

  it('returns exactly the regions overlapping the bounds', () => {
    const regions = getRegionsInBounds({
      bounds,
      xyLimits: WORLD,
      levelMeta,
      projection,
      latIsAscending: false,
    })
    // 4x2 grid of 90° regions; bounds straddling (0,0) touch the two middle
    // columns in both rows.
    const keys = regions.map((r) => `${r.regionX},${r.regionY}`).sort()
    expect(keys).toEqual(['1,0', '1,1', '2,0', '2,1'])
  })

  it('returns empty without limits, level, or transformer', () => {
    const args = { bounds, levelMeta, projection, latIsAscending: false }
    expect(getRegionsInBounds({ ...args, xyLimits: null })).toEqual([])
    expect(
      getRegionsInBounds({ ...args, xyLimits: WORLD, levelMeta: null })
    ).toEqual([])
    expect(
      getRegionsInBounds({
        ...args,
        xyLimits: WORLD,
        projection: { ...projection, toWGS84: null },
      })
    ).toEqual([])
  })

  it('finds the wrapped half cell of a node-registered global extent', () => {
    const limits = { ...WORLD, xMin: -180.5, xMax: 179.5 }
    const regions = getRegionsInBounds({
      bounds: { west: 179.6, south: -10, east: 179.9, north: 10 },
      xyLimits: limits,
      levelMeta: {
        width: 360,
        height: 180,
        regionSize: [90, 90] as [number, number],
      },
      projection: createProjectionContext({
        crs: 'EPSG:4326',
        proj4def: null,
        xyLimits: limits,
      }),
      latIsAscending: false,
    })
    const keys = regions.map((r) => `${r.regionX},${r.regionY}`).sort()
    expect(keys).toEqual(['0,0', '0,1'])
  })

  it('generates candidates against the extent it verifies with', () => {
    // The level covers the eastern hemisphere across 20 region columns, and
    // the bounds sit over its western end. Index math run against the
    // dataset extent points at columns 10-14; the margin widens that to 8-16,
    // so the leading columns are never even considered and the west edge of
    // the level goes missing.
    const levelLimits = { xMin: 0, xMax: 180, yMin: -90, yMax: 90 }
    const regions = getRegionsInBounds({
      bounds: { west: 1, south: -89, east: 89, north: 89 },
      xyLimits: WORLD,
      levelMeta: {
        width: 100,
        height: 100,
        regionSize: [5, 5],
        xyLimits: levelLimits,
      },
      projection: createProjectionContext({
        crs: 'EPSG:4326',
        proj4def: null,
        xyLimits: levelLimits,
      }),
      latIsAscending: false,
    })

    expect(regions.some((r) => r.regionX === 0)).toBe(true)
  })
})

describe('getRegionsInBounds with cached region boxes', () => {
  // A deterministic stream of boxes, small and large, some crossing the
  // antimeridian (east < west) or running past ±180.
  function boxes(count: number) {
    let seed = 7
    const next = () => {
      seed = (seed * 16807) % 2147483647
      return seed / 2147483647
    }
    const out: Array<{
      west: number
      south: number
      east: number
      north: number
    }> = []
    for (let i = 0; i < count; i++) {
      const span = [0.5, 5, 40, 200][i % 4] * next()
      const west = -200 + next() * 400
      const south = -90 + next() * 170
      const north = Math.min(90, south + span / 2 + next())
      let east = west + span
      if (i % 5 === 0 && east > 180) east -= 360
      out.push({ west, south, east, north })
    }
    // Edges landing on region seams and the antimeridian exactly.
    out.push({ west: 170, south: -10, east: -170, north: 10 })
    out.push({ west: 90, south: 0, east: 180, north: 45 })
    out.push({ west: -180, south: -90, east: 180, north: 90 })
    return out
  }

  const cases = [
    {
      name: 'EPSG:4326',
      projection: createProjectionContext({
        crs: 'EPSG:4326',
        proj4def: null,
        xyLimits: WORLD,
      }),
      xyLimits: WORLD,
      levelMeta: { width: 720, height: 360, regionSize: [45, 45] },
    },
    {
      name: 'a 0-360 longitude extent',
      projection: createProjectionContext({
        crs: 'EPSG:4326',
        proj4def: null,
        xyLimits: { xMin: 0, xMax: 360, yMin: -90, yMax: 90 },
      }),
      xyLimits: { xMin: 0, xMax: 360, yMin: -90, yMax: 90 },
      levelMeta: { width: 720, height: 360, regionSize: [45, 45] },
    },
    {
      name: 'Lambert conformal conic',
      projection: createProjectionContext({
        crs: 'EPSG:4326',
        proj4def:
          '+proj=lcc +lat_0=40 +lon_0=-97 +lat_1=33 +lat_2=45 +datum=WGS84 +units=m +no_defs',
        xyLimits: { xMin: -2.7e6, xMax: 2.7e6, yMin: -1.6e6, yMax: 1.6e6 },
      }),
      xyLimits: { xMin: -2.7e6, xMax: 2.7e6, yMin: -1.6e6, yMax: 1.6e6 },
      levelMeta: { width: 1800, height: 1060, regionSize: [128, 128] },
    },
    {
      name: 'polar stereographic',
      projection: createProjectionContext({
        crs: 'EPSG:4326',
        proj4def:
          '+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs',
        xyLimits: { xMin: -4e6, xMax: 4e6, yMin: -4e6, yMax: 4e6 },
      }),
      xyLimits: { xMin: -4e6, xMax: 4e6, yMin: -4e6, yMax: 4e6 },
      levelMeta: { width: 1600, height: 1600, regionSize: [100, 100] },
    },
  ] as const

  for (const { name, projection, xyLimits, levelMeta } of cases) {
    it(`matches the uncached result for ${name}`, () => {
      const meta = {
        ...levelMeta,
        regionSize: [...levelMeta.regionSize] as [number, number],
      }
      for (const latIsAscending of [false, true]) {
        const regionBoxes: RegionBoxCache = new Map()
        let found = 0
        for (const bounds of boxes(300)) {
          for (const strict of [false, true]) {
            const args = {
              bounds,
              xyLimits,
              levelMeta: meta,
              projection,
              latIsAscending,
              strict,
            }
            const uncached = getRegionsInBounds(args)
            const cached = getRegionsInBounds({ ...args, regionBoxes })
            expect(cached).toEqual(uncached)
            found += uncached.length
          }
        }
        expect(found).toBeGreaterThan(0)
        expect(regionBoxes.size).toBeGreaterThan(0)
      }
    })
  }
})

describe('setBounded', () => {
  it('drops the least recently set entry once full', () => {
    const map = new Map<string, number>()
    setBounded(map, 'a', 1, 2)
    setBounded(map, 'b', 2, 2)
    setBounded(map, 'a', 1, 2)
    setBounded(map, 'c', 3, 2)
    expect([...map.keys()]).toEqual(['a', 'c'])
  })

  it('bounds the region box cache', () => {
    const regionBoxes: RegionBoxCache = new Map()
    for (let i = 0; i <= MAX_CACHED_REGION_BOXES; i++) {
      setBounded(regionBoxes, `${i},0`, null, MAX_CACHED_REGION_BOXES)
    }
    expect(regionBoxes.size).toBe(MAX_CACHED_REGION_BOXES)
    expect(regionBoxes.has('0,0')).toBe(false)
  })
})

describe('selectLevelForZoom', () => {
  const level = (asset: string, lonSize: number): ResolutionLevel => ({
    asset,
    shape: [lonSize / 2, lonSize],
  })
  const projection4326 = createProjectionContext({
    crs: 'EPSG:4326',
    proj4def: null,
    xyLimits: null,
  })

  it('matches slippy zoom levels for a 256px global pyramid', () => {
    // Levels 0..3 of a 256px-tile pyramid: lon sizes 256, 512, 1024, 2048.
    const levels = [0, 1, 2, 3].map((i) => level(String(i), 256 * 2 ** i))
    for (const zoom of [0, 1, 2, 3]) {
      expect(
        selectLevelForZoom({
          mapZoom: zoom,
          xyLimits: WORLD,
          levels,
          projection: projection4326,
          lonIndex: 1,
        })
      ).toBe(zoom)
    }
  })

  it('picks one level finer for a 128px pyramid', () => {
    const levels = [0, 1, 2, 3].map((i) => level(String(i), 128 * 2 ** i))
    expect(
      selectLevelForZoom({
        mapZoom: 1,
        xyLimits: WORLD,
        levels,
        projection: projection4326,
        lonIndex: 1,
      })
    ).toBe(2)
  })

  it('scales resolution by the longitude world fraction for regional data', () => {
    // Half-world data: each pixel covers half the ground, so effective
    // resolution doubles and a coarser level suffices at the same zoom.
    const levels = [0, 1, 2].map((i) => level(String(i), 256 * 2 ** i))
    const regional = { xMin: -90, xMax: 90, yMin: -45, yMax: 45 }
    expect(
      selectLevelForZoom({
        mapZoom: 1,
        xyLimits: regional,
        levels,
        projection: projection4326,
        lonIndex: 1,
      })
    ).toBe(0)
  })

  it('returns the finest level when the zoom exceeds every level', () => {
    const levels = [0, 1].map((i) => level(String(i), 256 * 2 ** i))
    expect(
      selectLevelForZoom({
        mapZoom: 10,
        xyLimits: WORLD,
        levels,
        projection: projection4326,
        lonIndex: 1,
      })
    ).toBe(1)
  })

  it('uses meter extents for EPSG:3857 data', () => {
    const E = 20037508.342789244
    const projection3857 = createProjectionContext({
      crs: 'EPSG:3857',
      proj4def: null,
      xyLimits: null,
    })
    const levels = [0, 1, 2].map((i) => level(String(i), 256 * 2 ** i))
    expect(
      selectLevelForZoom({
        mapZoom: 2,
        xyLimits: { xMin: -E, xMax: E, yMin: -E, yMax: E },
        levels,
        projection: projection3857,
        lonIndex: 1,
      })
    ).toBe(2)
  })

  it('returns level 0 without limits or levels', () => {
    expect(
      selectLevelForZoom({
        mapZoom: 3,
        xyLimits: null,
        levels: [],
        projection: projection4326,
        lonIndex: 1,
      })
    ).toBe(0)
  })
})

describe('computeRegionMercatorBounds', () => {
  it('matches boundsToMercatorNorm for the builtin CRSes', () => {
    const bounds = { xMin: -90, xMax: 90, yMin: -45, yMax: 45 }
    const p4326 = createProjectionContext({
      crs: 'EPSG:4326',
      proj4def: null,
      xyLimits: WORLD,
    })
    expect(computeRegionMercatorBounds(bounds, p4326)).toEqual(
      boundsToMercatorNorm(bounds, 'EPSG:4326')
    )

    const E = 20037508.342789244
    const meters = { xMin: -E / 2, xMax: E / 2, yMin: -E / 2, yMax: E / 2 }
    const p3857 = createProjectionContext({
      crs: 'EPSG:3857',
      proj4def: null,
      xyLimits: null,
    })
    expect(computeRegionMercatorBounds(meters, p3857)).toEqual(
      boundsToMercatorNorm(meters, 'EPSG:3857')
    )
  })
})

describe('getRegionsInBounds strict overlap', () => {
  const projection = createProjectionContext({
    crs: 'EPSG:4326',
    proj4def: null,
    xyLimits: WORLD,
  })
  const levelMeta = {
    width: 360,
    height: 180,
    regionSize: [90, 90] as [number, number],
  }
  const keysIn = (bounds: {
    west: number
    south: number
    east: number
    north: number
  }) =>
    getRegionsInBounds({
      bounds,
      xyLimits: WORLD,
      levelMeta,
      projection,
      latIsAscending: false,
      strict: true,
    })
      .map((r) => `${r.regionX},${r.regionY}`)
      .sort()

  it('leaves out a region that only touches an edge', () => {
    // The 90° columns meet at 0°: a box ending exactly there shows nothing
    // of the column east of it.
    expect(keysIn({ west: -45, south: -45, east: 0, north: 0 })).toEqual([
      '1,1',
    ])
  })

  it('keeps a region crossing an edge by a hair', () => {
    // A region reaching 5e-8° past the seam is in: a fixed inset would
    // have left a sliver nobody draws.
    expect(keysIn({ west: -45, south: -45, east: 5e-8, north: 0 })).toEqual([
      '1,1',
      '2,1',
    ])
  })

  it('applies the same rule across the antimeridian', () => {
    expect(keysIn({ west: 170, south: -45, east: 180, north: 0 })).toEqual([
      '3,1',
    ])
    expect(
      keysIn({ west: 170, south: -45, east: 180.00000005, north: 0 })
    ).toEqual(['0,1', '3,1'])
  })
})

describe('getRegionsInBounds strict overlap in EPSG:3857', () => {
  // A global 32768-pixel web-mercator raster of 256-pixel regions: 128 per
  // axis, so a zoom-4 tile holds 8 by 8 of them, their edges on its seams.
  const E = 20037508.342789244
  const levelMeta = {
    width: 32768,
    height: 32768,
    regionSize: [256, 256] as [number, number],
  }
  const regionsIn = (tile: { z: number; x: number; y: number }, shift = 0) => {
    const xyLimits = {
      xMin: -E + shift,
      xMax: E + shift,
      yMin: -E + shift,
      yMax: E + shift,
    }
    const regions = getRegionsInBounds({
      bounds: getTileLonLatBounds(tile),
      xyLimits,
      levelMeta,
      projection: createProjectionContext({
        crs: 'EPSG:3857',
        proj4def: null,
        xyLimits,
      }),
      latIsAscending: false,
      strict: true,
    })
    return {
      count: regions.length,
      columns: [...new Set(regions.map((r) => r.regionX))].sort(
        (a, b) => a - b
      ),
      rows: [...new Set(regions.map((r) => r.regionY))].sort((a, b) => a - b),
    }
  }
  const range = (from: number, to: number) =>
    Array.from({ length: to - from + 1 }, (_, i) => from + i)

  it('leaves out neighbours whose edges land on the seams', () => {
    // Projected back, an aligned edge lands a rounding error across the
    // seam (-157.50000000000003° against -157.5°); that is no overlap.
    expect(regionsIn({ z: 4, x: 0, y: 0 })).toEqual({
      count: 64,
      columns: range(0, 7),
      rows: range(0, 7),
    })
    expect(regionsIn({ z: 4, x: 1, y: 0 })).toEqual({
      count: 64,
      columns: range(8, 15),
      rows: range(0, 7),
    })
  })

  it('keeps a region crossing a seam by a hair', () => {
    // Shifted 5e-8° of longitude east and north, column 7 reaches past
    // -157.5° and row 8 past the row seam: each tile they cross owns them.
    const shift = (5e-8 / 180) * E
    expect(regionsIn({ z: 4, x: 0, y: 0 }, shift)).toEqual({
      count: 72,
      columns: range(0, 7),
      rows: range(0, 8),
    })
    expect(regionsIn({ z: 4, x: 1, y: 0 }, shift)).toEqual({
      count: 81,
      columns: range(7, 15),
      rows: range(0, 8),
    })
  })
})

describe('getRegionBounds with per-level extents', () => {
  const DATASET = { xMin: 0, xMax: 100, yMin: 0, yMax: 100 }

  it('places a region against the dataset extent by default', () => {
    expect(
      getRegionBounds({
        regionX: 0,
        regionY: 0,
        levelMeta: { width: 10, height: 10, regionSize: [10, 10] },
        xyLimits: DATASET,
        latIsAscending: true,
      })
    ).toEqual({ xMin: 0, xMax: 100, yMin: 0, yMax: 100 })
  })

  it("prefers the level's own extent when it declares one", () => {
    // A floor-divided level covering 90 of the dataset's 100 units must not be
    // stretched over the full extent.
    expect(
      getRegionBounds({
        regionX: 0,
        regionY: 0,
        levelMeta: {
          width: 10,
          height: 10,
          regionSize: [10, 10],
          xyLimits: { xMin: 0, xMax: 90, yMin: 0, yMax: 90 },
        },
        xyLimits: DATASET,
        latIsAscending: true,
      })
    ).toEqual({ xMin: 0, xMax: 90, yMin: 0, yMax: 90 })
  })

  it('scales sub-regions within the level extent', () => {
    expect(
      getRegionBounds({
        regionX: 1,
        regionY: 0,
        levelMeta: {
          width: 10,
          height: 10,
          regionSize: [10, 5],
          xyLimits: { xMin: 0, xMax: 90, yMin: 0, yMax: 90 },
        },
        xyLimits: DATASET,
        latIsAscending: true,
      })
    ).toEqual({ xMin: 45, xMax: 90, yMin: 0, yMax: 90 })
  })
})
