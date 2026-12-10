import type * as zarr from 'zarrita'
import { WEB_MERCATOR_EXTENT } from './constants'
import {
  boundsToMercatorNorm,
  lonRangeOverlaps,
  type MercatorBounds,
  type XYLimits,
} from './map-utils'
import type { ProjectionContext } from './projection-utils'
import { sampleEdgesToMercatorBounds } from './projection-utils'
import type { LevelMeta } from './region-state'
import type { DimIndicesProps, ResolutionLevel } from './types'
import {
  worldBoundsOf,
  worldToSource,
  type WorldBounds,
  type WorldMapping,
} from './world-mapping'

export type RegionCoordinate = { regionX: number; regionY: number }
type SourceBounds = { xMin: number; xMax: number; yMin: number; yMax: number }

/**
 * Largest size `minRegionSize` grows a region to, per axis: the smallest
 * MAX_TEXTURE_SIZE WebGL2 guarantees, so a grown region always uploads.
 */
export const MAX_GROWN_REGION_SIZE = 2048

/**
 * Region size in pixels along [lat, lon]: one chunk (the inner chunk of a
 * sharded array), grown to a whole number of chunks of at least
 * `minRegionSize` per axis, up to MAX_GROWN_REGION_SIZE. Grouping small
 * chunks keeps the number of regions, each a draw and a cache entry, down.
 */
export function getRegionSize(
  array: zarr.Array<zarr.DataType>,
  dimIndices: DimIndicesProps,
  minRegionSize = 0
): [number, number] | null {
  const size = getChunkRegionSize(array, dimIndices)
  if (!size) return null
  const grow = (chunk: number) => {
    const wanted = Math.ceil(minRegionSize / chunk)
    const fits = Math.floor(MAX_GROWN_REGION_SIZE / chunk)
    return chunk * Math.max(1, Math.min(wanted, fits))
  }
  return [grow(size[0]), grow(size[1])]
}

function getChunkRegionSize(
  array: zarr.Array<zarr.DataType>,
  dimIndices: DimIndicesProps
): [number, number] | null {
  const latIdx = dimIndices.lat?.index
  const lonIdx = dimIndices.lon?.index
  if (latIdx === undefined || lonIdx === undefined) return null
  const codecs = (array as any).codecs || []
  for (const codec of codecs) {
    if (codec.name === 'sharding_indexed' && codec.configuration?.chunk_shape) {
      const shardShape = codec.configuration.chunk_shape as number[]
      return [shardShape[latIdx], shardShape[lonIdx]]
    }
  }
  const chunks = array.chunks as number[] | undefined
  if (chunks && chunks.length > Math.max(latIdx, lonIdx)) {
    const chunkH = chunks[latIdx]
    const chunkW = chunks[lonIdx]
    // Only use region-based loading if chunks are smaller than the array
    const shape = array.shape as number[]
    if (chunkH < shape[latIdx] || chunkW < shape[lonIdx]) {
      return [chunkH, chunkW]
    }
  }
  return null // No chunking or single chunk
}

/**
 * Overlap in degrees a strict test needs: far above the float error of a
 * projected region edge landing on a tile seam (about 1e-13°), far below a
 * pixel at zoom 24 even where Mercator stretches latitude near its limit.
 */
const STRICT_OVERLAP_DEGREES = 1e-10

export interface LonLatBounds {
  west: number
  south: number
  east: number
  north: number
}

/**
 * A region's WGS84 box, from its corners and edge midpoints projected back
 * from the source CRS; null when none of them project.
 */
export type RegionLonLatBox = LonLatBounds | null

/** Region boxes of one level, keyed by `regionX,regionY`. */
export type RegionBoxCache = Map<string, RegionLonLatBox>

/** Boxes a RegionBoxCache keeps before dropping its oldest. */
export const MAX_CACHED_REGION_BOXES = 16384

/**
 * Set a map entry as its newest, dropping the oldest entry once past `max`,
 * so a map refreshed on every read keeps the entries in use.
 */
export function setBounded<K, V>(
  map: Map<K, V>,
  key: K,
  value: V,
  max: number
): void {
  map.delete(key)
  map.set(key, value)
  if (map.size > max) map.delete(map.keys().next().value as K)
}

/** Regions of a level that overlap a WGS84 bounding box. */
export function getRegionsInBounds({
  bounds,
  xyLimits,
  levelMeta,
  projection,
  latIsAscending,
  strict = false,
  regionBoxes,
}: {
  bounds: LonLatBounds
  xyLimits: XYLimits | null
  levelMeta: LevelMeta | null
  projection: ProjectionContext
  latIsAscending: boolean
  /**
   * Require a positive-width overlap: a region touching an edge is out, even
   * when projecting it puts the edge a rounding error across.
   */
  strict?: boolean
  /**
   * Boxes of this level's regions computed by earlier calls. A box depends
   * only on the level, its extent, the projection and the row order, so the
   * cache must be scoped to all four.
   */
  regionBoxes?: RegionBoxCache
}): RegionCoordinate[] {
  if (!xyLimits || !levelMeta) return []
  if (!projection.def || !projection.toWGS84) {
    // No proj4 transformer was set up — either because the CRS isn't
    // one proj4js handles natively and no `proj4` prop was supplied
    // (constructor warned), or because proj4 init threw on a malformed
    // string. Either way, computing region indices here would be wrong;
    // skip rather than render a misleading partial result.
    return []
  }
  const { width, height, regionSize } = levelMeta
  const { west, south, east, north } = bounds
  const [regionH, regionW] = regionSize
  // Candidate index math and the verification below must agree on the extent,
  // or a level placed against its own bounds can generate no candidates at all.
  const limits = levelMeta.xyLimits ?? xyLimits
  // For projected data, use a two-pass approach:
  // 1. Forward-transform viewport edges to source CRS to find candidate
  //    regions via index math (O(1) proj4 cost, may include false
  //    positives for non-bijective projections like UTM outside their zone)
  // 2. Inverse-transform candidate region bounds to WGS84 for precise overlap
  const transformer = projection.toWGS84
  const candidates = getCandidateRegions({
    west,
    south,
    east,
    north,
    transformer,
    numRegionsX: Math.ceil(width / regionW),
    numRegionsY: Math.ceil(height / regionH),
    regionW,
    regionH,
    width,
    height,
    xyLimits: limits,
    latIsAscending,
    wrapLongitude:
      projection.kind === 'epsg4326' &&
      (limits.xMin < -180 || limits.xMax > 180),
  })

  // Verify candidates via inverse transform to WGS84 for precise overlap.
  // This handles non-bijective projections where forward transforms can
  // produce false positives.
  const inset = strict ? STRICT_OVERLAP_DEGREES : 0
  const lonSpan = east >= west ? east - west : east + 360 - west
  if (strict && (lonSpan <= 2 * inset || north - south <= 2 * inset)) return []
  const regionBox = ({ regionX, regionY }: RegionCoordinate) =>
    getRegionLonLatBox({
      regionX,
      regionY,
      levelMeta,
      xyLimits,
      latIsAscending,
      transformer,
    })
  const regions: RegionCoordinate[] = []
  for (const region of candidates) {
    let box: RegionLonLatBox
    if (regionBoxes) {
      const key = `${region.regionX},${region.regionY}`
      const cached = regionBoxes.get(key)
      if (cached !== undefined) {
        box = cached
      } else {
        box = regionBox(region)
        setBounded(regionBoxes, key, box, MAX_CACHED_REGION_BOXES)
      }
    } else {
      box = regionBox(region)
    }
    if (!box) continue
    const latOverlaps = strict
      ? box.north > south + inset && box.south < north - inset
      : box.north >= south && box.south <= north
    if (
      lonRangeOverlaps(
        west + inset,
        east - inset,
        box.west,
        box.east,
        strict
      ) &&
      latOverlaps
    ) {
      regions.push(region)
    }
  }
  return regions
}

function getRegionLonLatBox({
  regionX,
  regionY,
  levelMeta,
  xyLimits,
  latIsAscending,
  transformer,
}: {
  regionX: number
  regionY: number
  levelMeta: LevelMeta
  xyLimits: XYLimits
  latIsAscending: boolean
  transformer: { inverse: (x: number, y: number) => [number, number] }
}): RegionLonLatBox {
  const regBounds = getRegionBounds({
    regionX,
    regionY,
    levelMeta,
    xyLimits,
    latIsAscending,
  })
  const xMid = (regBounds.xMin + regBounds.xMax) / 2
  const yMid = (regBounds.yMin + regBounds.yMax) / 2
  const samplePoints = [
    transformer.inverse(regBounds.xMin, regBounds.yMin),
    transformer.inverse(regBounds.xMax, regBounds.yMin),
    transformer.inverse(regBounds.xMax, regBounds.yMax),
    transformer.inverse(regBounds.xMin, regBounds.yMax),
    transformer.inverse(xMid, regBounds.yMin),
    transformer.inverse(xMid, regBounds.yMax),
    transformer.inverse(regBounds.xMin, yMid),
    transformer.inverse(regBounds.xMax, yMid),
  ]
  let west = Infinity
  let east = -Infinity
  let south = Infinity
  let north = -Infinity
  let hasValid = false
  for (const [lon, lat] of samplePoints) {
    if (!isFinite(lon) || !isFinite(lat)) continue
    hasValid = true
    west = Math.min(west, lon)
    east = Math.max(east, lon)
    south = Math.min(south, lat)
    north = Math.max(north, lat)
  }
  return hasValid ? { west, south, east, north } : null
}

/** Fast projected viewport prefilter; callers verify inverse overlap. */
export function getCandidateRegions({
  west,
  south,
  east,
  north,
  transformer,
  numRegionsX,
  numRegionsY,
  regionW,
  regionH,
  width,
  height,
  xyLimits,
  latIsAscending,
  wrapLongitude = false,
}: {
  west: number
  south: number
  east: number
  north: number
  transformer: { forward: (lon: number, lat: number) => [number, number] }
  numRegionsX: number
  numRegionsY: number
  regionW: number
  regionH: number
  width: number
  height: number
  xyLimits: XYLimits
  latIsAscending: boolean
  /** Source X is a longitude and the extent reaches past ±180. */
  wrapLongitude?: boolean
}): RegionCoordinate[] {
  const { xMin, xMax, yMin, yMax } = xyLimits
  const edgeSamples = 16
  let srcXMin = Infinity
  let srcXMax = -Infinity
  let srcYMin = Infinity
  let srcYMax = -Infinity
  let validCount = 0
  let totalCount = 0
  const record = ([x, y]: [number, number]) => {
    totalCount++
    if (!isFinite(x) || !isFinite(y)) return
    validCount++
    srcXMin = Math.min(srcXMin, x)
    srcXMax = Math.max(srcXMax, x)
    srcYMin = Math.min(srcYMin, y)
    srcYMax = Math.max(srcYMax, y)
  }
  // Densely sample viewport edges and interior to capture projection curvature
  // and extrema that may fall inside the viewport (e.g., pole in polar stereo).
  for (let i = 0; i <= edgeSamples; i++) {
    const t = i / edgeSamples
    const lon = west + t * (east - west)
    const lat = south + t * (north - south)
    record(transformer.forward(lon, south))
    record(transformer.forward(lon, north))
    record(transformer.forward(west, lat))
    record(transformer.forward(east, lat))
  }
  // Sample interior grid to catch extrema inside viewport (e.g., pole in polar stereo)
  const interiorSamples = 4
  for (let iy = 1; iy <= interiorSamples; iy++) {
    for (let ix = 1; ix <= interiorSamples; ix++) {
      record(
        transformer.forward(
          west + (ix / (interiorSamples + 1)) * (east - west),
          south + (iy / (interiorSamples + 1)) * (north - south)
        )
      )
    }
  }
  // No valid points — fall back to all regions
  if (validCount === 0) {
    const all: RegionCoordinate[] = []
    for (let ry = 0; ry < numRegionsY; ry++)
      for (let rx = 0; rx < numRegionsX; rx++)
        all.push({ regionX: rx, regionY: ry })
    return all
  }
  // When the viewport straddles the antimeridian, forward-projecting the
  // sampled longitudes folds source X back on itself (e.g. proj4 adjust_lon),
  // so the srcX min/max span no longer bounds the visible columns. Treat
  // every X region as a candidate; the antimeridian-aware overlap check in
  // getRegionsInBounds then keeps only the columns that are actually visible,
  // so this widens the search without over-fetching the result (issue #64).
  // A viewport inside the part of the extent beyond ±180 samples as
  // longitudes a turn away from it, so the same widening applies.
  const everyColumn =
    east < west ||
    east > 180 ||
    west < -180 ||
    (wrapLongitude && (srcXMin < xMin || srcXMax > xMax))
  // Widen margin when some samples failed (projection boundary)
  const margin = validCount < totalCount ? 8 : 2
  const pxXMin = ((srcXMin - xMin) / (xMax - xMin)) * width
  const pxXMax = ((srcXMax - xMin) / (xMax - xMin)) * width
  const pxYMin = ((srcYMin - yMin) / (yMax - yMin)) * height
  const pxYMax = ((srcYMax - yMin) / (yMax - yMin)) * height
  let rYMin = Math.floor(pxYMin / regionH) - margin
  let rYMax = Math.floor(pxYMax / regionH) + margin
  if (!latIsAscending) {
    rYMin = Math.floor((height - pxYMax) / regionH) - margin
    rYMax = Math.floor((height - pxYMin) / regionH) + margin
  }
  let rXMin = Math.max(0, Math.floor(pxXMin / regionW) - margin)
  let rXMax = Math.min(numRegionsX - 1, Math.floor(pxXMax / regionW) + margin)
  rYMin = Math.max(0, rYMin)
  rYMax = Math.min(numRegionsY - 1, rYMax)
  if (everyColumn) {
    rXMin = 0
    rXMax = numRegionsX - 1
  }
  const candidates: RegionCoordinate[] = []
  for (let ry = rYMin; ry <= rYMax; ry++)
    for (let rx = rXMin; rx <= rXMax; rx++)
      candidates.push({ regionX: rx, regionY: ry })
  return candidates
}

/** Below this overlap a region only touches a world box. */
const STRICT_OVERLAP_WORLD = 1e-9

/**
 * Regions of a level whose footprint in the world square of a map in a
 * registered projection overlaps a box. Candidates come from the box mapped
 * back to the source CRS; each is kept only when its own world footprint
 * overlaps by more than a touch.
 */
export function getRegionsInWorldBox({
  box,
  xyLimits,
  levelMeta,
  projection,
  mapping,
  latIsAscending,
}: {
  box: WorldBounds
  xyLimits: XYLimits | null
  levelMeta: LevelMeta | null
  projection: ProjectionContext
  mapping: WorldMapping
  latIsAscending: boolean
}): RegionCoordinate[] {
  const to4326 = projection.to4326
  if (!xyLimits || !levelMeta || !to4326) return []
  const { width, height, regionSize } = levelMeta
  const [regionH, regionW] = regionSize
  const limits = levelMeta.xyLimits ?? xyLimits
  const wrapLongitude =
    projection.kind === 'epsg4326' && (limits.xMin < -180 || limits.xMax > 180)
  const candidates = getCandidateRegions({
    west: box.x0,
    south: box.y0,
    east: box.x1,
    north: box.y1,
    transformer: { forward: worldToSource(mapping, to4326) },
    numRegionsX: Math.ceil(width / regionW),
    numRegionsY: Math.ceil(height / regionH),
    regionW,
    regionH,
    width,
    height,
    xyLimits: limits,
    latIsAscending,
    wrapLongitude,
  })
  const inset = STRICT_OVERLAP_WORLD
  const reach = sourceReachOfWorldBox(box, mapping, to4326)
  // The map gives longitudes in [-180, 180]; regions past it are reached a
  // turn away.
  const turns = wrapLongitude ? [-360, 0, 360] : [0]
  return candidates.filter(({ regionX, regionY }) => {
    const bounds = getRegionBounds({
      regionX,
      regionY,
      levelMeta,
      xyLimits,
      latIsAscending,
    })
    // Curved footprints, such as lon/lat cells around a pole, have boxes far
    // larger than themselves; both boxes must overlap.
    if (
      reach &&
      (bounds.yMax <= reach.yMin ||
        bounds.yMin >= reach.yMax ||
        turns.every(
          (turn) =>
            bounds.xMax + turn <= reach.xMin || bounds.xMin + turn >= reach.xMax
        ))
    ) {
      return false
    }
    const footprint = worldBoundsOf(bounds, mapping, to4326, 4)
    return (
      !!footprint &&
      footprint.x0 < box.x1 - inset &&
      footprint.x1 > box.x0 + inset &&
      footprint.y0 < box.y1 - inset &&
      footprint.y1 > box.y0 + inset
    )
  })
}

/**
 * The source-CRS box a world box reaches, from a grid of samples across it
 * and each pole inside it, padded by a grid cell for what falls between
 * samples. Null when no sample has a source position.
 */
function sourceReachOfWorldBox(
  box: WorldBounds,
  mapping: WorldMapping,
  to4326: {
    forward(x: number, y: number): [number, number]
    inverse(lng: number, lat: number): [number, number]
  }
): SourceBounds | null {
  const toSource = worldToSource(mapping, to4326)
  const samples = 8
  let xMin = Infinity
  let xMax = -Infinity
  let yMin = Infinity
  let yMax = -Infinity
  const record = ([x, y]: [number, number]) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return
    xMin = Math.min(xMin, x)
    xMax = Math.max(xMax, x)
    yMin = Math.min(yMin, y)
    yMax = Math.max(yMax, y)
  }
  for (let j = 0; j <= samples; j++) {
    for (let i = 0; i <= samples; i++) {
      record(
        toSource(
          box.x0 + (i / samples) * (box.x1 - box.x0),
          box.y0 + (j / samples) * (box.y1 - box.y0)
        )
      )
    }
  }
  for (const lat of [-90, 90]) {
    const [px, py] = mapping.toWorld(0, lat)
    if (px < box.x0 || px > box.x1 || py < box.y0 || py > box.y1) continue
    // Every longitude meets at the pole.
    for (const lng of [-180, -90, 0, 90, 180]) {
      record(to4326.inverse(lng, lat))
    }
  }
  if (!Number.isFinite(xMin)) return null
  const padX = (xMax - xMin) / samples
  const padY = (yMax - yMin) / samples
  return {
    xMin: xMin - padX,
    xMax: xMax + padX,
    yMin: yMin - padY,
    yMax: yMax + padY,
  }
}

export function getRegionBounds({
  regionX,
  regionY,
  levelMeta,
  xyLimits,
  latIsAscending,
}: {
  regionX: number
  regionY: number
  levelMeta: LevelMeta
  xyLimits: XYLimits | null
  latIsAscending: boolean
}): SourceBounds {
  const { width, height, regionSize } = levelMeta
  // A level that declares its own extent is placed against that; the dataset
  // extent describes the base level and would stretch any level covering less.
  const limits = levelMeta.xyLimits ?? xyLimits
  if (!limits) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 }
  const [regionH, regionW] = regionSize
  const { xMin, xMax, yMin, yMax } = limits
  const pxXStart = regionX * regionW
  const pxXEnd = Math.min(pxXStart + regionW, width)
  const pxYStart = regionY * regionH
  const pxYEnd = Math.min(pxYStart + regionH, height)
  const geoXMin = xMin + (pxXStart / width) * (xMax - xMin)
  const geoXMax = xMin + (pxXEnd / width) * (xMax - xMin)
  let geoYMin: number
  let geoYMax: number
  if (!latIsAscending) {
    geoYMax = yMax - (pxYStart / height) * (yMax - yMin)
    geoYMin = yMax - (pxYEnd / height) * (yMax - yMin)
  } else {
    geoYMin = yMin + (pxYStart / height) * (yMax - yMin)
    geoYMax = yMin + (pxYEnd / height) * (yMax - yMin)
  }
  return { xMin: geoXMin, xMax: geoXMax, yMin: geoYMin, yMax: geoYMax }
}

export function longitudeWorldFraction(bounds: { xMin: number; xMax: number }) {
  const rawSpan = bounds.xMax - bounds.xMin
  if (!Number.isFinite(rawSpan) || rawSpan === 0 || Math.abs(rawSpan) >= 360)
    return 1
  const span = rawSpan > 0 ? rawSpan : rawSpan + 360
  return Math.max(span / 360, Number.EPSILON)
}

export function selectLevelForZoom({
  mapZoom,
  xyLimits,
  levels,
  projection,
  lonIndex,
  worldFraction: mapWorldFraction,
}: {
  mapZoom: number
  xyLimits: XYLimits | null
  levels: ResolutionLevel[]
  projection: ProjectionContext
  lonIndex?: number
  /**
   * The share of the map's world width the data spans, for a map whose
   * world is not Web Mercator's.
   */
  worldFraction?: number
}): number {
  if (!xyLimits || levels.length === 0) return 0
  const mapPixelsPerWorld = 256 * Math.pow(2, mapZoom)
  let worldFraction: number
  if (mapWorldFraction !== undefined && mapWorldFraction > 0) {
    worldFraction = mapWorldFraction
  } else if (projection.kind === 'epsg4326') {
    // proj4's adjust_lon folds inputs outside [-180, 180] back into range
    // (e.g. forward(360,·)→0, forward(190,·)→-170), which collapses or
    // distorts the width for 0-360° stores and antimeridian-crossing
    // extents. Use the source longitude span for level selection because
    // render bounds may conservatively expand antimeridian-crossing regions
    // to full-world X for tile intersection.
    worldFraction = longitudeWorldFraction(xyLimits)
  } else if (projection.kind === 'epsg3857') {
    worldFraction = (xyLimits.xMax - xyLimits.xMin) / (2 * WEB_MERCATOR_EXTENT)
  } else if (projection.def && projection.toMercator) {
    const [minMercX] = projection.toMercator.forward(
      xyLimits.xMin,
      xyLimits.yMin
    )
    const [maxMercX] = projection.toMercator.forward(
      xyLimits.xMax,
      xyLimits.yMax
    )
    let dataWidthMeters = Math.abs(maxMercX - minMercX)
    const fullWorldMeters = 2 * WEB_MERCATOR_EXTENT
    // worldFraction > 1 means the corner projection failed: for projections
    // like MODIS sinusoidal the rectangular bbox corners fall outside the
    // valid CRS domain (near-polar latitudes give out-of-domain longitudes),
    // yielding a garbage or non-finite width. Fall back to the equatorial
    // strip (y=0), which stays in-domain for any cylindrical-like projection
    // and gives the correct horizontal extent.
    if (!isFinite(dataWidthMeters) || dataWidthMeters > fullWorldMeters) {
      const [eqMinX] = projection.toMercator.forward(xyLimits.xMin, 0)
      const [eqMaxX] = projection.toMercator.forward(xyLimits.xMax, 0)
      dataWidthMeters = Math.abs(eqMaxX - eqMinX)
    }
    worldFraction = Math.min(1, dataWidthMeters / fullWorldMeters)
  } else {
    worldFraction = (xyLimits.xMax - xyLimits.xMin) / 360
  }
  const levelResolutions: Array<{ index: number; effectivePixels: number }> = []
  for (let i = 0; i < levels.length; i++) {
    const shape = levels[i].shape
    if (!shape) continue
    const index = lonIndex ?? shape.length - 1
    levelResolutions.push({
      index: i,
      effectivePixels: shape[index] / worldFraction,
    })
  }
  if (levelResolutions.length === 0) return levels.length - 1
  levelResolutions.sort((a, b) => a.effectivePixels - b.effectivePixels)
  for (const level of levelResolutions)
    if (level.effectivePixels >= mapPixelsPerWorld) return level.index
  return levelResolutions[levelResolutions.length - 1].index
}

export function computeMercatorBoundsFromProjection(
  xyLimits: XYLimits | null,
  projection: ProjectionContext
): MercatorBounds {
  if (!xyLimits) return { x0: 0, y0: 0, x1: 1, y1: 1 }
  if (projection.kind === 'epsg4326')
    return boundsToMercatorNorm(xyLimits, 'EPSG:4326')
  if (projection.kind === 'epsg3857')
    return boundsToMercatorNorm(xyLimits, 'EPSG:3857')
  if (!projection.def || !projection.toMercator)
    return { x0: 0, y0: 0, x1: 1, y1: 1 }
  const result = sampleEdgesToMercatorBounds(
    xyLimits,
    projection.toMercator,
    20
  )
  if (!result) {
    console.warn('computeMercatorBoundsFromProjection: No valid samples found')
    return { x0: 0, y0: 0, x1: 1, y1: 1 }
  }
  return result
}

export function computeRegionMercatorBounds(
  bounds: SourceBounds,
  projection: ProjectionContext
): MercatorBounds {
  if (projection.kind === 'epsg4326')
    return boundsToMercatorNorm(bounds, 'EPSG:4326')
  if (projection.kind === 'epsg3857')
    return boundsToMercatorNorm(bounds, 'EPSG:3857')
  if (!projection.def || !projection.toMercator)
    return { x0: 0, y0: 0, x1: 1, y1: 1 }
  const result = sampleEdgesToMercatorBounds(bounds, projection.toMercator, 5)
  if (!result) {
    console.warn('computeRegionMercatorBounds: No valid samples found')
    return { x0: 0, y0: 0, x1: 1, y1: 1 }
  }
  return result
}
