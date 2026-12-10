import { describe, it, expect } from 'vitest'
import {
  shiftGeometryIntoExtent,
  buildScanlineTable,
  preprocessQueryGeometry,
  transformGeometryToPixelSpace,
  computePixelBoundsFromGeometry,
} from './query-utils'
import type { AreaQueryGeometry as QueryGeometry } from './types'
import type { Bounds } from '../types'
import { WEB_MERCATOR_EXTENT } from '../constants'
import {
  rect,
  squareWithHole,
  antimeridianPolygon,
} from '../__fixtures__/geometry'

describe('buildScanlineTable', () => {
  it('returns the two edge crossings for a simple square', () => {
    const square = rect(2, 2, 8, 8) as QueryGeometry
    const row5 = buildScanlineTable(square, 0, 10).get(5)
    expect(row5).toBeDefined()
    expect(row5!.map((x) => Math.round(x))).toEqual([2, 8])
  })

  it('uses center-based sampling (row + 0.5)', () => {
    // Triangle whose tip is at y=2.6: row 2 center (2.5) is above the tip and
    // excluded; row 3 center (3.5) is inside.
    const triangle: QueryGeometry = {
      type: 'Polygon',
      coordinates: [
        [
          [5, 2.6],
          [10, 8],
          [0, 8],
          [5, 2.6],
        ],
      ],
    }
    const table = buildScanlineTable(triangle, 0, 10)
    expect(table.has(2)).toBe(false)
    expect(table.has(3)).toBe(true)
  })

  it('produces four crossings across a polygon with a hole', () => {
    const row10 = buildScanlineTable(
      squareWithHole as QueryGeometry,
      0,
      20
    ).get(10)
    expect(row10).toBeDefined()
    expect(row10!.map((x) => Math.round(x))).toEqual([0, 5, 15, 20])
  })

  it('unions disjoint multipolygon members into separate intervals', () => {
    const disjoint: QueryGeometry = {
      type: 'MultiPolygon',
      coordinates: [
        rect(0, 0, 2, 10).coordinates,
        rect(5, 0, 7, 10).coordinates,
      ],
    }
    const row5 = buildScanlineTable(disjoint, 0, 10).get(5)
    expect(row5!.map((x) => Math.round(x))).toEqual([0, 2, 5, 7])
  })

  it('merges overlapping multipolygon members into a single interval', () => {
    const overlapping: QueryGeometry = {
      type: 'MultiPolygon',
      coordinates: [
        rect(0, 0, 5, 10).coordinates,
        rect(3, 0, 8, 10).coordinates,
      ],
    }
    const row5 = buildScanlineTable(overlapping, 0, 10).get(5)
    expect(row5!.map((x) => Math.round(x))).toEqual([0, 8])
  })

  describe('multipolygon union matches merging members one at a time', () => {
    function pairwiseUnion(a: number[], b: number[]): number[] {
      const intervals: [number, number][] = []
      for (let i = 0; i < a.length - 1; i += 2) intervals.push([a[i], a[i + 1]])
      for (let i = 0; i < b.length - 1; i += 2) intervals.push([b[i], b[i + 1]])
      intervals.sort((x, y) => x[0] - y[0])
      const result: number[] = []
      let [curStart, curEnd] = intervals[0]
      for (let i = 1; i < intervals.length; i++) {
        if (intervals[i][0] <= curEnd) {
          curEnd = Math.max(curEnd, intervals[i][1])
        } else {
          result.push(curStart, curEnd)
          curStart = intervals[i][0]
          curEnd = intervals[i][1]
        }
      }
      result.push(curStart, curEnd)
      return result
    }

    function referenceTable(
      members: number[][][][],
      yStart: number,
      yEnd: number
    ): Map<number, number[]> {
      const merged = new Map<number, number[]>()
      for (const polygon of members) {
        const table = buildScanlineTable(
          { type: 'Polygon', coordinates: polygon },
          yStart,
          yEnd
        )
        for (const [row, crossings] of table) {
          const existing = merged.get(row)
          merged.set(
            row,
            existing ? pairwiseUnion(existing, crossings) : crossings
          )
        }
      }
      return merged
    }

    function mulberry32(seed: number) {
      return () => {
        seed = (seed + 0x6d2b79f5) | 0
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296
      }
    }

    function randomMember(rand: () => number): number[][][] {
      // Integer corners make members touch and share edges often.
      const snap = rand() < 0.5
      const coord = (scale: number) =>
        snap ? Math.floor(rand() * scale) : rand() * scale
      const vertices = 3 + Math.floor(rand() * 4)
      const cx = coord(40)
      const cy = coord(30)
      const outer: number[][] = []
      for (let v = 0; v < vertices; v++) {
        const angle = (v / vertices) * 2 * Math.PI
        const r = 1 + coord(8)
        outer.push([cx + r * Math.cos(angle), cy + r * Math.sin(angle)])
      }
      outer.push(outer[0])
      if (rand() < 0.2) {
        const hole = [
          [cx - 0.5, cy - 0.5],
          [cx + 0.5, cy - 0.5],
          [cx + 0.5, cy + 0.5],
          [cx - 0.5, cy + 0.5],
          [cx - 0.5, cy - 0.5],
        ]
        return [outer, hole]
      }
      if (rand() < 0.3) {
        const x0 = coord(40)
        const y0 = coord(30)
        const w = 1 + coord(10)
        const h = 1 + coord(10)
        return rect(x0, y0, x0 + w, y0 + h).coordinates as number[][][]
      }
      return [outer]
    }

    it('on random member sets', () => {
      const rand = mulberry32(12345)
      for (let trial = 0; trial < 300; trial++) {
        const count = 2 + Math.floor(rand() * 30)
        const members = Array.from({ length: count }, () => randomMember(rand))
        const yStart = Math.floor(rand() * 10)
        const yEnd = yStart + 5 + Math.floor(rand() * 40)
        const actual = buildScanlineTable(
          { type: 'MultiPolygon', coordinates: members },
          yStart,
          yEnd
        )
        const expected = referenceTable(members, yStart, yEnd)
        expect([...actual.keys()]).toEqual([...expected.keys()])
        for (const [row, crossings] of expected) {
          expect(actual.get(row)).toEqual(crossings)
        }
      }
    })

    it('stays fast with many side-by-side members', () => {
      const members = Array.from({ length: 2000 }, (_, i) => [
        [
          [i * 2, 0],
          [i * 2 + 1.5, 0],
          [i * 2 + 1.5, 500],
          [i * 2, 500],
          [i * 2, 0],
        ],
      ])
      const start = performance.now()
      const table = buildScanlineTable(
        { type: 'MultiPolygon', coordinates: members },
        0,
        500
      )
      expect(performance.now() - start).toBeLessThan(2000)
      expect(table.get(250)).toHaveLength(4000)
    })
  })
})

describe('preprocessQueryGeometry', () => {
  it('passes a non-crossing polygon through and closes its ring', () => {
    const { geometry, bbox } = preprocessQueryGeometry(rect(-10, -10, 10, 10))
    expect(bbox.crossesAntimeridian).toBe(false)
    expect(geometry.type).toBe('Polygon')
  })

  it('detects an antimeridian crossing and splits into west/east strips', () => {
    const { geometry, bbox } = preprocessQueryGeometry(antimeridianPolygon)
    expect(bbox.crossesAntimeridian).toBe(true)
    // west (170) > east (-170) is the crossing invariant.
    expect(bbox.west).toBeCloseTo(170, 6)
    expect(bbox.east).toBeCloseTo(-170, 6)
    expect(geometry.type).toBe('MultiPolygon')
    if (geometry.type === 'MultiPolygon') {
      expect(geometry.coordinates).toHaveLength(2)
    }
  })

  it('returns a point unchanged', () => {
    const point: QueryGeometry = { type: 'Point', coordinates: [5, 6] }
    const { geometry, bbox } = preprocessQueryGeometry(point)
    expect(geometry).toEqual(point)
    expect(bbox).toMatchObject({
      west: 5,
      east: 5,
      south: 6,
      north: 6,
      crossesAntimeridian: false,
    })
  })
})

describe('transformGeometryToPixelSpace', () => {
  const worldBounds: Bounds = [-180, -90, 180, 90]

  it('maps a polygon linearly under EPSG:4326', () => {
    const result = transformGeometryToPixelSpace(
      rect(-90, -45, 90, 45),
      worldBounds,
      360,
      180,
      'EPSG:4326',
      false // north at top
    )
    expect(result).not.toBeNull()
    expect(result!.type).toBe('Polygon')
    // lon -90 -> x 90, lon 90 -> x 270; lat 45 -> y 45 (north), lat -45 -> y 135.
    const ring = (result as { coordinates: number[][][] }).coordinates[0]
    const xs = ring.map((p) => p[0])
    const ys = ring.map((p) => p[1])
    expect(Math.min(...xs)).toBeCloseTo(90, 6)
    expect(Math.max(...xs)).toBeCloseTo(270, 6)
    expect(Math.min(...ys)).toBeCloseTo(45, 6)
    expect(Math.max(...ys)).toBeCloseTo(135, 6)
  })

  it('keeps a polygon past the mercator pole limit finite and non-collapsed', () => {
    // lat 86 is past the mercator limit (~85.05°); the projection must clamp
    // rather than blow up to infinity. EPSG:3857 bounds are in meters, so the
    // source-CRS forward output and the bounds share units (a realistic call).
    const E = WEB_MERCATOR_EXTENT
    const nearPole: QueryGeometry = {
      type: 'Polygon',
      coordinates: [
        [
          [0, 85],
          [10, 85],
          [10, 86],
          [0, 86],
          [0, 85],
        ],
      ],
    }
    const result = transformGeometryToPixelSpace(
      nearPole,
      [-E, -E, E, E],
      100,
      100,
      'EPSG:3857'
    )
    // transformGeometryToPixelSpace *drops* non-finite vertices, so a bare
    // "no NaN in output" check is vacuous — a singularity would silently
    // collapse the ring (or null the result) instead of emitting NaN. Assert
    // the ring actually survived, then that every surviving vertex is finite.
    expect(result).not.toBeNull()
    expect(result!.type).toBe('Polygon')
    const rings = (result as { coordinates: number[][][] }).coordinates
    expect(rings[0].length).toBeGreaterThanOrEqual(4)
    for (const ring of rings) {
      for (const [x, y] of ring) {
        expect(Number.isFinite(x)).toBe(true)
        expect(Number.isFinite(y)).toBe(true)
      }
    }
  })
})

describe('computePixelBoundsFromGeometry', () => {
  const worldBounds: Bounds = [-180, -90, 180, 90]

  it('returns a single-pixel rect for a point', () => {
    const point: QueryGeometry = { type: 'Point', coordinates: [0, 0] }
    const r = computePixelBoundsFromGeometry(
      point,
      worldBounds,
      360,
      180,
      'EPSG:4326',
      false
    )
    expect(r).toEqual({ minX: 180, maxX: 181, minY: 90, maxY: 91 })
  })

  it('computes a tight bbox for a polygon', () => {
    const r = computePixelBoundsFromGeometry(
      rect(-90, -45, 90, 45),
      worldBounds,
      360,
      180,
      'EPSG:4326',
      false
    )
    expect(r).not.toBeNull()
    expect(r!.minX).toBe(90)
    expect(r!.minY).toBe(45)
    expect(r!.maxX).toBeGreaterThanOrEqual(270)
    expect(r!.maxY).toBeGreaterThanOrEqual(135)
  })
})

describe('shiftGeometryIntoExtent', () => {
  it('shifts a polygon in the wrapped strip by a whole turn', () => {
    const geometry: QueryGeometry = {
      type: 'Polygon',
      coordinates: [
        [
          [179.6, 0],
          [179.9, 0],
          [179.9, 1],
          [179.6, 1],
          [179.6, 0],
        ],
      ],
    }
    const shifted = shiftGeometryIntoExtent(
      geometry,
      { west: 179.6, east: 179.9 },
      -180.5,
      179.5
    )
    expect(shifted.type).toBe('Polygon')
    const ring = (shifted as typeof geometry).coordinates[0]
    expect(ring[1][0]).toBeCloseTo(-180.1)
    expect(ring[1][1]).toBe(0)
  })

  it('leaves a geometry alone when it already fits or only partly fits', () => {
    const inside: QueryGeometry = { type: 'Point', coordinates: [10, 0] }
    expect(
      shiftGeometryIntoExtent(inside, { west: 10, east: 10 }, -180.5, 179.5)
    ).toBe(inside)
    const partial: QueryGeometry = {
      type: 'Polygon',
      coordinates: [
        [
          [179, 0],
          [179.9, 0],
          [179.9, 1],
          [179, 0],
        ],
      ],
    }
    expect(
      shiftGeometryIntoExtent(
        partial,
        { west: 179, east: 179.9 },
        -180.5,
        179.5
      )
    ).toBe(partial)
  })
})

describe('transformGeometryToPixelSpace — unprojectable vertices', () => {
  it('keeps a ring closed when its first vertex cannot be projected', () => {
    const ortho = '+proj=ortho +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs'
    const bounds: Bounds = [-6378137, -6378137, 6378137, 6378137]
    const result = transformGeometryToPixelSpace(
      {
        type: 'Polygon',
        coordinates: [
          [
            [180, 0],
            [-10, -10],
            [10, -10],
            [0, 10],
            [180, 0],
          ],
        ],
      },
      bounds,
      100,
      100,
      ortho,
      false
    )
    expect(result).not.toBeNull()
    const ring = (result as { coordinates: number[][][] }).coordinates[0]
    expect(ring.length).toBeGreaterThanOrEqual(4)
    expect(ring[ring.length - 1]).toEqual(ring[0])
  })
})

describe('transformGeometryToPixelSpace — curvature that cancels at the midpoint', () => {
  it('densifies a Mercator polygon edge centred on the equator', () => {
    const bounds: Bounds = [
      -WEB_MERCATOR_EXTENT,
      -WEB_MERCATOR_EXTENT,
      WEB_MERCATOR_EXTENT,
      WEB_MERCATOR_EXTENT,
    ]
    const result = transformGeometryToPixelSpace(
      {
        type: 'Polygon',
        coordinates: [
          [
            [-60, -60],
            [60, 60],
            [60, -60],
            [-60, -60],
          ],
        ],
      },
      bounds,
      1024,
      1024,
      'EPSG:3857',
      false
    )
    const ring = (result as { coordinates: number[][][] }).coordinates[0]
    // The other two edges are straight in Mercator, so every added vertex
    // comes from the diagonal.
    expect(ring.length).toBeGreaterThan(10)
  })
})
