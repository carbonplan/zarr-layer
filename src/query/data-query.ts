import * as zarr from 'zarrita'
import type {
  Bounds,
  NormalizedSelector,
  Selector,
  ResolutionLevel,
} from '../types'
import type { MercatorBounds, XYLimits } from '../map-utils'
import type { ProjectionContext } from '../projection-utils'
import { pixelToSourceCRS } from '../projection-utils'
import type { QueryLevelSnapshot } from '../region-state'
import type { ZarrStore } from '../zarr-store'
import {
  buildChannelCombinations,
  assertSelectorKeysAreDimensions,
  buildSliceArgsForSelector,
  findQueryMultiValueDims,
  type DimensionValuesCache,
} from '../selector-resolution'
import { normalizeSelector } from '../zarr-utils'
import { contiguousBandRange, splitBands } from '../region-fetcher'
import { wrapError } from '../errors'
import {
  queryRegion,
  findSpatialDimNames,
  createResultBuilder,
  buildEmptyResult,
} from './region-query'
import {
  computePixelBoundsFromGeometry,
  preprocessQueryGeometry,
  wrappedBboxToPixelSpans,
  rasterExtentCrossesAntimeridian,
  shiftGeometryIntoExtent,
  type PixelRect,
} from './query-utils'
import {
  groupCellsIntoRuns,
  lineToPixelPaths,
  splitLineAtAntimeridian,
  traceLineCells,
  validateLineCoordinates,
  type TracedCell,
} from './line-query'
import { QUERY_LINE_RUN_MAX_PX } from '../constants'
import {
  decodeValues,
  resolveValueTransform,
  type ValueTransform,
} from '../value-transform'
import {
  QUERY_MAX_CONCURRENT_READS,
  createReadLimiter,
  runAdmitted,
  type ReadLimiter,
} from './read-limiter'
import type {
  AreaQueryGeometry,
  NestedValues,
  QueryDataValues,
  QueryGeometry,
  QueryOptions,
  QueryResult,
} from './types'

const DEFAULT_LINE_DISTANCE_KEY = 'distance'

/**
 * Key that a LineString result reports distance under. Every other key in
 * `coordinates` is a store dimension name, so a clash would overwrite that
 * dimension's values and is rejected.
 */
function resolveLineDistanceKey(
  dimensions: string[],
  dimIndices: Parameters<typeof findSpatialDimNames>[1],
  options?: QueryOptions
): string {
  const key = options?.distanceKey ?? DEFAULT_LINE_DISTANCE_KEY
  const { yDim, xDim } = findSpatialDimNames(dimensions, dimIndices)
  if (key === yDim || key === xDim || dimensions.includes(key)) {
    throw new Error(
      `[ZarrLayer] LineString queries report distance under the result coordinate \`${key}\`, which this store already uses as a dimension name. Pass a different \`distanceKey\` in the query options.`
    )
  }
  return key
}

export type QueryContext = {
  zarrStore: ZarrStore
  variable: string
  selector: NormalizedSelector
  xyLimits: XYLimits | null
  mercatorBounds: MercatorBounds | null
  latIsAscending: boolean
  levels: ResolutionLevel[]
  level: QueryLevelSnapshot | null
  projection: ProjectionContext
  antimeridianWarnings: Set<string>
  dimensionValues: DimensionValuesCache
  isMultiscale: boolean
  coordLevelIndex: number
  /** Dimensions already warned about after coordinate-read failures. */
  warnedDimensions: Set<string>
  /** The layer's `fillValue` option, which replaces the store's fill. */
  fillValue: number | null
}

type FetchedWindow = {
  data: Float64Array
  width: number
  height: number
  channels: number
  channelLabels: (string | number)[][]
  multiValueDimNames: string[]
}

/**
 * Everything one query's windows share: the selector resolved once, the
 * level and transform it reads with, and one limiter over all of its reads.
 */
type QueryReader = {
  level: QueryLevelSnapshot
  transform: ValueTransform
  signal?: AbortSignal
  limiter: ReadLimiter
  baseSliceArgs: (number | zarr.Slice)[]
  multiValueDims: Awaited<
    ReturnType<typeof buildSliceArgsForSelector>
  >['multiValueDims']
  channelCombinations: number[][]
  channelLabels: (string | number)[][]
  multiValueDimNames: string[]
}

// Only typed numeric arrays split into band views; bool arrays are read band
// by band.
const SPLITTABLE_DTYPES = new Set<string>([
  'int8',
  'uint8',
  'int16',
  'uint16',
  'int32',
  'uint32',
  'int64',
  'uint64',
  'float16',
  'float32',
  'float64',
])

function rethrowReadError(err: unknown): never {
  if (err instanceof DOMException && err.name === 'AbortError') throw err
  // Propagated, not swallowed: a read that failed is not a region that holds
  // no data, and returning empty here makes the two indistinguishable.
  throw wrapError('[ZarrLayer] failed to read query data', err)
}

/** Resolve the query's non-spatial selection, which every window shares. */
async function createQueryReader(
  context: QueryContext,
  level: QueryLevelSnapshot,
  selector: NormalizedSelector,
  transform: ValueTransform,
  signal?: AbortSignal
): Promise<QueryReader> {
  try {
    const { sliceArgs, multiValueDims } = await buildSliceArgsForSelector(
      {
        zarrStore: context.zarrStore,
        dimIndices: context.zarrStore.describe().dimIndices,
        levels: context.levels,
        isMultiscale: context.isMultiscale,
        dimensionValues: context.dimensionValues,
        coordLevelIndex: context.coordLevelIndex,
        warnedDimensions: context.warnedDimensions,
      },
      selector,
      {
        includeSpatialSlices: false,
        trackMultiValue: true,
        queryLabelling: true,
        array: level.zarrArray,
      }
    )
    const { combinations, labelCombinations } =
      buildChannelCombinations(multiValueDims)
    return {
      level,
      transform,
      signal,
      limiter: createReadLimiter(QUERY_MAX_CONCURRENT_READS, signal),
      baseSliceArgs: sliceArgs,
      multiValueDims,
      channelCombinations: combinations,
      channelLabels: labelCombinations,
      multiValueDimNames: multiValueDims.map((d) => d.dimName),
    }
  } catch (err) {
    rethrowReadError(err)
  }
}

/**
 * Read one pixel window for every channel. Values come back transformed,
 * with missing values as NaN, packed pixel by pixel with channels innermost.
 *
 * Every read is queued on the limiter before this returns, which is what
 * lets `runAdmitted` hold back later windows until these have started.
 */
function readWindow(
  reader: QueryReader,
  context: QueryContext,
  rect: PixelRect
): Promise<FetchedWindow> {
  const { level, transform, limiter, multiValueDims } = reader
  const { dimIndices } = context.zarrStore.describe()
  const sliceArgs = [...reader.baseSliceArgs]
  if (dimIndices.lon) {
    sliceArgs[dimIndices.lon.index] = zarr.slice(rect.minX, rect.maxX)
  }
  if (dimIndices.lat) {
    sliceArgs[dimIndices.lat.index] = zarr.slice(rect.minY, rect.maxY)
  }
  const getOpts = reader.signal ? { signal: reader.signal } : undefined
  const read = (args: (number | zarr.Slice)[]) =>
    limiter.run(() => zarr.get(level.zarrArray, args, getOpts))

  const width = rect.maxX - rect.minX
  const height = rect.maxY - rect.minY
  const numChannels = reader.channelCombinations.length || 1
  const fetched = (data: Float64Array): FetchedWindow => ({
    data,
    width,
    height,
    channels: numChannels,
    channelLabels: reader.channelLabels,
    multiValueDimNames: reader.multiValueDimNames,
  })

  if (numChannels === 1) {
    return read(sliceArgs).then((result) => {
      const { data } = result as { data: ArrayLike<number> }
      return fetched(
        decodeValues(data, transform, new Float64Array(data.length))
      )
    }, rethrowReadError)
  }

  const pixelCount = width * height
  let packed: Float64Array | null = null
  let band: Float64Array | null = null
  const pack = (data: ArrayLike<number>, c: number) => {
    packed ??= new Float64Array(pixelCount * numChannels)
    band ??= new Float64Array(pixelCount)
    decodeValues(data, transform, band)
    for (let pixIdx = 0; pixIdx < pixelCount; pixIdx++) {
      packed[pixIdx * numChannels + c] = band[pixIdx]
    }
  }

  const range = SPLITTABLE_DTYPES.has(level.zarrArray.dtype)
    ? contiguousBandRange(multiValueDims, sliceArgs, level.zarrArray.shape)
    : null
  let reads: Promise<unknown>
  if (range) {
    const rangeArgs = [...sliceArgs]
    rangeArgs[range.dimIndex] = zarr.slice(
      range.start,
      range.start + numChannels
    )
    reads = read(rangeArgs).then((result) => {
      const bands = splitBands(result as Parameters<typeof splitBands>[0])
      bands.forEach(pack)
    })
  } else {
    reads = Promise.all(
      reader.channelCombinations.map((combo, c) => {
        const channelArgs = [...sliceArgs]
        for (let i = 0; i < multiValueDims.length; i++) {
          channelArgs[multiValueDims[i].dimIndex] = combo[i]
        }
        return read(channelArgs).then((result) =>
          pack((result as { data: ArrayLike<number> }).data, c)
        )
      })
    )
  }
  return reads.then(() => fetched(packed!), rethrowReadError)
}

/** Query data for point or region geometries. */
export async function queryData(
  context: QueryContext,
  geometry: QueryGeometry,
  selector?: Selector,
  options?: QueryOptions
): Promise<QueryResult> {
  const desc = context.zarrStore.describe()
  // Queries index into the active level, so they must map through whatever
  // extent that level is drawn against.
  const queryLimits = context.level?.xyLimits ?? context.xyLimits
  const sourceBounds: Bounds | null = queryLimits
    ? [queryLimits.xMin, queryLimits.yMin, queryLimits.xMax, queryLimits.yMax]
    : null
  // A query selector overrides the layer's selector key by key, so a
  // dimension it leaves out stays on the slice the layer is showing.
  const normalizedSelector = selector
    ? { ...context.selector, ...normalizeSelector(selector) }
    : context.selector
  assertSelectorKeysAreDimensions(normalizedSelector, desc.dimIndices)
  if (geometry.type === 'LineString') {
    validateLineCoordinates(geometry.coordinates)
  }
  const lineDistanceKey =
    geometry.type === 'LineString'
      ? resolveLineDistanceKey(desc.dimensions, desc.dimIndices, options)
      : null
  const emptyResult = (): QueryResult => {
    const result = buildEmptyResult(
      context.variable,
      normalizedSelector,
      desc.dimensions,
      desc.coordinates,
      findQueryMultiValueDims(normalizedSelector, desc.dimIndices),
      desc.dimIndices
    )
    if (lineDistanceKey !== null) result.coordinates[lineDistanceKey] = []
    return result
  }

  const level = context.level
  if (!context.mercatorBounds || !level || !sourceBounds) {
    return emptyResult()
  }
  const projectionDef = context.projection.def
  if (!projectionDef) return emptyResult()

  const transform = resolveValueTransform(
    level.zarrArray.dtype,
    context.levels[level.index],
    desc,
    context.fillValue
  )

  if (geometry.type === 'LineString') {
    return queryLineString(
      context,
      geometry.coordinates,
      level,
      sourceBounds,
      projectionDef,
      normalizedSelector,
      transform,
      emptyResult,
      lineDistanceKey!,
      options
    )
  }

  // Run pixel-bounds strip queries, reading every strip under one limiter.
  // Captures request-scoped locals (not instance state) to avoid races
  // when queryData is called concurrently on the same instance.
  const runStrips = async (
    geom: AreaQueryGeometry,
    strips: PixelRect[]
  ): Promise<QueryResult[]> => {
    const reader = await createQueryReader(
      context,
      level,
      normalizedSelector,
      transform,
      options?.signal
    )
    return runAdmitted(reader.limiter, strips, async (pixelBounds) =>
      resultForStrip(
        geom,
        pixelBounds,
        await readWindow(reader, context, pixelBounds)
      )
    )
  }

  const resultForStrip = (
    geom: AreaQueryGeometry,
    pixelBounds: PixelRect,
    fetched: FetchedWindow
  ): QueryResult => {
    const subsetSourceBounds = pixelRectToSourceBounds(
      pixelBounds,
      sourceBounds,
      level.width,
      level.height,
      context.latIsAscending
    )

    return queryRegion(
      context.variable,
      geom,
      normalizedSelector,
      fetched.data,
      fetched.width,
      fetched.height,
      desc.dimensions,
      desc.coordinates,
      subsetSourceBounds,
      projectionDef,
      fetched.channels,
      fetched.channelLabels,
      fetched.multiValueDimNames,
      context.latIsAscending,
      options,
      desc.dimIndices,
      context.projection.toWGS84 ?? undefined
    )
  }

  const singleFetch = async (geom: AreaQueryGeometry): Promise<QueryResult> => {
    const pixelBounds = computePixelBoundsFromGeometry(
      geom,
      sourceBounds,
      level.width,
      level.height,
      projectionDef,
      context.latIsAscending,
      context.projection.toWGS84 ?? undefined
    )
    if (!pixelBounds) return emptyResult()
    const [result] = await runStrips(geom, [pixelBounds])
    return result
  }

  const { geometry: processedGeometry, bbox: wrappedBbox } =
    preprocessQueryGeometry(geometry)
  const supportsWrappedLongitude =
    context.projection.kind === 'epsg4326' ||
    context.projection.kind === 'epsg3857'
  const queryGeometry = supportsWrappedLongitude ? processedGeometry : geometry

  const extentPastAntimeridian =
    context.projection.kind === 'epsg4326' &&
    rasterExtentCrossesAntimeridian('EPSG:4326', queryLimits)

  if (!wrappedBbox.crossesAntimeridian) {
    if (!extentPastAntimeridian || !queryLimits)
      return singleFetch(queryGeometry)
    const { xMin, xMax } = queryLimits
    const shifted = shiftGeometryIntoExtent(
      queryGeometry,
      wrappedBbox,
      xMin,
      xMax
    )
    const fits = (lon: number) => lon >= xMin && lon <= xMax
    if (
      shifted === queryGeometry &&
      !(fits(wrappedBbox.west) && fits(wrappedBbox.east)) &&
      !context.antimeridianWarnings.has('raster-extent-partial')
    ) {
      context.antimeridianWarnings.add('raster-extent-partial')
      console.warn(
        'Queries only partly inside the part of a raster extent beyond ±180 read the side inside it; results may be incomplete'
      )
    }
    return singleFetch(shifted)
  }

  if (!supportsWrappedLongitude) {
    if (!context.antimeridianWarnings.has('proj4-crossing')) {
      context.antimeridianWarnings.add('proj4-crossing')
      console.warn(
        'Antimeridian-crossing polygon queries are not supported for proj4 projections; results may be incorrect'
      )
    }
    return singleFetch(queryGeometry)
  }

  // Crossing: raster extent guard (EPSG:4326 only — 3857 xyLimits are in
  // meters). Checked against the same extent the pixel-span mapping uses.
  if (extentPastAntimeridian) {
    if (!context.antimeridianWarnings.has('raster-extent-crossing')) {
      context.antimeridianWarnings.add('raster-extent-crossing')
      console.warn(
        'Antimeridian-crossing polygon queries are not supported for rasters whose own extent crosses the antimeridian; results may be incorrect'
      )
    }
    return singleFetch(geometry)
  }

  // Crossing: two-strip fetch
  const spans = wrappedBboxToPixelSpans(
    wrappedBbox,
    sourceBounds,
    level.width,
    level.height,
    projectionDef,
    context.latIsAscending,
    context.projection.toWGS84 ?? undefined
  )
  // A side has no strip only when the wrapped bbox produced no span there; a
  // strip that failed to read threw rather than coming back empty.
  const strips = [spans.west, spans.east].filter(
    (span): span is PixelRect => !!span
  )
  if (strips.length === 0) return emptyResult()
  const stripResults = await runStrips(processedGeometry, strips)

  // West-strip pixels come first, then east-strip pixels; consumers index the
  // parallel coordinate arrays by position, not by grid layout.
  const { yDim, xDim } = findSpatialDimNames(desc.dimensions, desc.dimIndices)
  return concatQueryResults(stripResults, context.variable, [yDim, xDim])
}

/** Source-CRS extent of a pixel rectangle within a level. */
function pixelRectToSourceBounds(
  rect: PixelRect,
  sourceBounds: Bounds,
  width: number,
  height: number,
  latIsAscending: boolean
): Bounds {
  const [x0, y0] = pixelToSourceCRS(
    rect.minX,
    rect.minY,
    sourceBounds,
    width,
    height,
    latIsAscending
  )
  const [x1, y1] = pixelToSourceCRS(
    rect.maxX,
    rect.maxY,
    sourceBounds,
    width,
    height,
    latIsAscending
  )
  return [
    Math.min(x0, x1),
    Math.min(y0, y1),
    Math.max(x0, x1),
    Math.max(y0, y1),
  ]
}

/**
 * Sample every cell a line passes through, in path order.
 *
 * The line is traced once through the level's full pixel grid, and the
 * traced cells are read in runs of bounded extent so a long line costs a
 * chain of small windows rather than the rectangle it spans. Each sample
 * carries the distance along the line from its start in `distance`.
 */
async function queryLineString(
  context: QueryContext,
  coords: number[][],
  level: QueryLevelSnapshot,
  sourceBounds: Bounds,
  projectionDef: string,
  selector: NormalizedSelector,
  transform: ValueTransform,
  emptyResult: () => QueryResult,
  distanceKey: string,
  options?: QueryOptions
): Promise<QueryResult> {
  const desc = context.zarrStore.describe()
  const { yDim, xDim } = findSpatialDimNames(desc.dimensions, desc.dimIndices)
  const includeSpatialCoordinates = options?.includeSpatialCoordinates ?? true
  const signal = options?.signal

  const supportsWrappedLongitude =
    context.projection.kind === 'epsg4326' ||
    context.projection.kind === 'epsg3857'
  const queryLimits = level.xyLimits ?? context.xyLimits
  const extentPastAntimeridian =
    context.projection.kind === 'epsg4326' &&
    rasterExtentCrossesAntimeridian('EPSG:4326', queryLimits)

  let pieces: number[][][]
  if (!supportsWrappedLongitude) {
    pieces = [coords]
    if (
      coords.some(([lon]) => lon > 180 || lon < -180) &&
      !context.antimeridianWarnings.has('proj4-crossing')
    ) {
      context.antimeridianWarnings.add('proj4-crossing')
      console.warn(
        'Antimeridian-crossing queries are not supported for proj4 projections; results may be incorrect'
      )
    }
  } else if (extentPastAntimeridian && queryLimits) {
    if (queryLimits.xMin < queryLimits.xMax) {
      // The raster's seam sits at its own west edge, so pieces are cut there
      // and land on its grid wherever it reaches past ±180.
      pieces = splitLineAtAntimeridian(coords, queryLimits.xMin)
    } else {
      pieces = [coords]
      if (!context.antimeridianWarnings.has('raster-extent-crossing')) {
        context.antimeridianWarnings.add('raster-extent-crossing')
        console.warn(
          'Antimeridian-crossing queries are not supported for rasters whose own extent crosses the antimeridian; results may be incorrect'
        )
      }
    }
  } else {
    pieces = splitLineAtAntimeridian(coords)
  }

  const cells: TracedCell[] = []
  let distance = 0
  for (const piece of pieces) {
    const { sections, trailingGap } = lineToPixelPaths(
      piece,
      sourceBounds,
      level.width,
      level.height,
      projectionDef,
      context.latIsAscending,
      context.projection.toWGS84 ?? undefined
    )
    for (const section of sections) {
      const traced = traceLineCells(
        section.path,
        level.width,
        level.height,
        distance + section.gapBefore
      )
      for (const cell of traced.cells) cells.push(cell)
      distance = traced.endDistance
    }
    distance += trailingGap
  }

  const runs = groupCellsIntoRuns(cells, QUERY_LINE_RUN_MAX_PX)
  if (runs.length === 0) return emptyResult()

  if (signal?.aborted) {
    throw new DOMException('The operation was aborted.', 'AbortError')
  }
  const reader = await createQueryReader(
    context,
    level,
    selector,
    transform,
    signal
  )
  const runResults = await runAdmitted(reader.limiter, runs, async (run) => {
    const fetched = await readWindow(reader, context, run.rect)
    const builder = createResultBuilder({
      variable: context.variable,
      selector,
      data: fetched.data,
      width: fetched.width,
      height: fetched.height,
      dimensions: desc.dimensions,
      coordinates: desc.coordinates,
      sourceBounds: pixelRectToSourceBounds(
        run.rect,
        sourceBounds,
        level.width,
        level.height,
        context.latIsAscending
      ),
      channels: fetched.channels,
      channelLabels: fetched.channelLabels,
      multiValueDimNames: fetched.multiValueDimNames,
      latIsAscending: context.latIsAscending,
      includeSpatialCoordinates,
      dimIndices: desc.dimIndices,
    })

    const distances: number[] = []
    for (const cell of run.cells) {
      const emitted = builder.processPixel(
        cell.x - run.rect.minX,
        cell.y - run.rect.minY
      )
      if (emitted && includeSpatialCoordinates) distances.push(cell.distance)
    }
    const result = builder.buildResult()
    result.coordinates[distanceKey] = distances
    return result
  })

  return concatQueryResults(runResults, context.variable, [
    yDim,
    xDim,
    distanceKey,
  ])
}

/**
 * Join per-window results, in order, into one. Each per-pixel array is built
 * once at its final length, so the cost is linear in the samples however
 * many windows a long line was read in.
 *
 * `perPixelKeys` names the coordinate arrays that hold one entry per sample.
 * Other coordinates describe the selection and are taken from the first
 * result.
 */
export function concatQueryResults(
  results: QueryResult[],
  variable: string,
  perPixelKeys: string[]
): QueryResult {
  const [first] = results
  if (results.length === 1) return first

  const coordinates: Record<string, (number | string)[]> = {}
  for (const key of Object.keys(first.coordinates)) {
    coordinates[key] = perPixelKeys.includes(key)
      ? concatArrays(results.map((r) => r.coordinates[key] ?? []))
      : first.coordinates[key]
  }

  return {
    [variable]: concatValues(
      results.map((r) => r[variable] as QueryDataValues)
    ),
    dimensions: first.dimensions,
    coordinates,
  }
}

function concatArrays<T>(parts: T[][]): T[] {
  let total = 0
  for (const part of parts) total += part.length
  const out = new Array<T>(total)
  let offset = 0
  for (const part of parts) {
    for (let i = 0; i < part.length; i++) out[offset + i] = part[i]
    offset += part.length
  }
  return out
}

/**
 * Concatenate flat value arrays, or nested series leaf by leaf. A window that
 * emitted no samples has no series keys and adds nothing to any leaf.
 */
function concatValues(parts: QueryDataValues[]): QueryDataValues {
  if (parts.every((part) => Array.isArray(part))) {
    return concatArrays(parts as number[][])
  }
  const nested = parts.filter(
    (part): part is NestedValues => !Array.isArray(part)
  )
  const result: NestedValues = {}
  const has = (target: object, key: string) =>
    Object.prototype.hasOwnProperty.call(target, key)
  for (const part of nested) {
    for (const key of Object.keys(part)) {
      if (has(result, key)) continue
      Object.defineProperty(result, key, {
        value: concatValues(
          nested.filter((p) => has(p, key)).map((p) => p[key])
        ),
        enumerable: true,
        writable: true,
        configurable: true,
      })
    }
  }
  return result
}
