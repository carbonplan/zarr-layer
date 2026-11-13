import { describe, it, expect, vi, afterEach } from 'vitest'
import * as zarr from 'zarrita'
import { queryData, type QueryContext } from './data-query'
import { QUERY_MAX_CONCURRENT_READS } from './read-limiter'
import type { NestedValues, QueryGeometry } from './types'
import { ZarrStore } from '../zarr-store'
import { createProjectionContext } from '../projection-utils'
import {
  buildMemoryZarrStore,
  ramp,
  type ArraySpec,
} from '../__fixtures__/memory-zarr'
import { rect } from '../__fixtures__/geometry'
import { normalizeSelector } from '../zarr-utils'
import {
  buildChannelCombinations,
  buildSliceArgsForSelector,
} from '../selector-resolution'
import { decodeValues, resolveValueTransform } from '../value-transform'
import type { Selector } from '../types'

/**
 * How query windows read their channels: one read over a contiguous band
 * range, concurrent per-channel reads otherwise, all under one per-query
 * bound, with the same packed values a serial read of each channel gives.
 */

/** Reads of the data variable; coordinate reads are not counted. */
const inFlight = { now: 0, max: 0, calls: 0 }

vi.mock('zarrita', async (importOriginal) => {
  const actual = await importOriginal<typeof import('zarrita')>()
  return {
    ...actual,
    get: vi.fn(async (...args: Parameters<typeof actual.get>) => {
      if (args[0].path !== '/temp') return actual.get(...args)
      inFlight.calls++
      inFlight.now++
      inFlight.max = Math.max(inFlight.max, inFlight.now)
      try {
        return await actual.get(...args)
      } finally {
        inFlight.now--
      }
    }),
  }
})

vi.mock('../constants', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../constants')>()),
  QUERY_LINE_RUN_MAX_PX: 3,
}))

type Listener = (err: unknown) => void
const nodeProcess = (
  globalThis as unknown as {
    process: {
      on(event: string, listener: Listener): void
      off(event: string, listener: Listener): void
    }
  }
).process

const resetCounts = () => {
  inFlight.now = 0
  inFlight.max = 0
  inFlight.calls = 0
}

afterEach(resetCounts)

const WORLD = { xMin: -180, xMax: 180, yMin: -90, yMax: 90 }
const world = rect(-180, -90, 180, 90)

type Dim = { name: string; size: number; coords?: number[] }

async function makeContext(opts: {
  dims: Dim[]
  chunkShape?: number[]
  dtype?: ArraySpec['dtype']
  order?: 'C' | 'F'
  fillValue?: number
  attributes?: Record<string, unknown>
  values?: (length: number) => number[]
  wrapStore?: (store: {
    get(key: string): Promise<Uint8Array | undefined>
  }) => { get(key: string): Promise<Uint8Array | undefined> }
}): Promise<QueryContext> {
  const shape = opts.dims.map((d) => d.size)
  const chunkShape = opts.chunkShape ?? shape
  const length = shape.reduce((a, b) => a * b, 1)
  const values = (opts.values ?? ramp)(length)

  // Split the C-order values into the chunks of the chunk grid.
  const chunks: Record<string, number[]> = {}
  const grid = shape.map((s, d) => Math.ceil(s / chunkShape[d]))
  const gridCount = grid.reduce((a, b) => a * b, 1)
  for (let g = 0; g < gridCount; g++) {
    const chunkIdx: number[] = []
    let rest = g
    for (let d = grid.length - 1; d >= 0; d--) {
      chunkIdx[d] = rest % grid[d]
      rest = Math.floor(rest / grid[d])
    }
    const chunkLength = chunkShape.reduce((a, b) => a * b, 1)
    const chunk = new Array<number>(chunkLength).fill(opts.fillValue ?? 0)
    for (let i = 0; i < chunkLength; i++) {
      let local = i
      let flat = 0
      let stride = 1
      let inside = true
      const pos: number[] = []
      for (let d = chunkShape.length - 1; d >= 0; d--) {
        pos[d] = local % chunkShape[d]
        local = Math.floor(local / chunkShape[d])
      }
      for (let d = shape.length - 1; d >= 0; d--) {
        const at = chunkIdx[d] * chunkShape[d] + pos[d]
        if (at >= shape[d]) inside = false
        flat += at * stride
        stride *= shape[d]
      }
      if (inside) chunk[i] = values[flat]
    }
    chunks[chunkIdx.join('/')] = chunk
  }

  const coordArrays: ArraySpec[] = opts.dims
    .filter((d) => d.name !== 'lat' && d.name !== 'lon')
    .map((d) => ({
      name: d.name,
      shape: [d.size],
      chunkShape: [d.size],
      dimensionNames: [d.name],
      chunks: {
        '0': d.coords ?? Array.from({ length: d.size }, (_, i) => i * 10),
      },
    }))

  const memory = buildMemoryZarrStore({
    arrays: [
      {
        name: 'temp',
        shape,
        chunkShape,
        dimensionNames: opts.dims.map((d) => d.name),
        dtype: opts.dtype,
        order: opts.order,
        fillValue: opts.fillValue,
        attributes: opts.attributes,
        chunks,
      },
      ...coordArrays,
    ],
  })
  const store = new ZarrStore({
    customStore: opts.wrapStore ? opts.wrapStore(memory) : memory,
    variable: 'temp',
    version: 3,
    bounds: [-180, -90, 180, 90],
    latIsAscending: false,
    spatialDimensions: { lat: 'lat', lon: 'lon' },
  })
  await store.initialized
  const zarrArray = await store.getArray()
  const height = shape[opts.dims.findIndex((d) => d.name === 'lat')]
  const width = shape[opts.dims.findIndex((d) => d.name === 'lon')]
  resetCounts()

  return {
    zarrStore: store,
    variable: 'temp',
    selector: {},
    xyLimits: WORLD,
    mercatorBounds: { x0: 0, y0: 0, x1: 1, y1: 1 },
    latIsAscending: false,
    levels: [],
    level: { index: 0, zarrArray, width, height },
    projection: createProjectionContext({
      crs: 'EPSG:4326',
      proj4def: null,
      xyLimits: WORLD,
    }),
    antimeridianWarnings: new Set(),
    dimensionValues: {},
    isMultiscale: false,
    coordLevelIndex: 0,
    warnedDimensions: new Set(),
    fillValue: null,
  }
}

/**
 * The whole raster read one channel after another, decoded, and laid out as
 * a whole-raster query reports it: one entry per cell holding any value.
 */
async function serialReference(
  context: QueryContext,
  selector: Selector
): Promise<NestedValues> {
  const level = context.level!
  const desc = context.zarrStore.describe()
  const { sliceArgs, multiValueDims } = await buildSliceArgsForSelector(
    {
      zarrStore: context.zarrStore,
      dimIndices: desc.dimIndices,
      levels: context.levels,
      isMultiscale: context.isMultiscale,
      dimensionValues: {},
      coordLevelIndex: 0,
      warnedDimensions: new Set(),
    },
    normalizeSelector(selector),
    {
      includeSpatialSlices: true,
      trackMultiValue: true,
      queryLabelling: true,
      array: level.zarrArray,
    }
  )
  const { combinations, labelCombinations } =
    buildChannelCombinations(multiValueDims)
  const transform = resolveValueTransform(
    level.zarrArray.dtype,
    undefined,
    desc,
    null
  )
  const bands: Float64Array[] = []
  for (const combo of combinations) {
    const args = [...sliceArgs]
    multiValueDims.forEach((d, i) => (args[d.dimIndex] = combo[i]))
    const { data } = (await zarr.get(level.zarrArray, args)) as {
      data: ArrayLike<number>
    }
    bands.push(decodeValues(data, transform, new Float64Array(data.length)))
  }

  const out: NestedValues = {}
  const pixels = level.width * level.height
  for (let p = 0; p < pixels; p++) {
    if (!bands.some((band) => Number.isFinite(band[p]))) continue
    bands.forEach((band, c) => {
      let node = out
      const labels = labelCombinations[c]
      labels.forEach((label, i) => {
        if (i === labels.length - 1) {
          const leaf = (node[label] ??= []) as number[]
          leaf.push(band[p])
        } else {
          node = (node[label] ??= {}) as NestedValues
        }
      })
    })
  }
  return out
}

async function expectMatchesSerial(
  context: QueryContext,
  selector: Selector,
  expectedReads: number
) {
  const result = await queryData(context, world, selector)
  expect(inFlight.calls).toBe(expectedReads)
  resetCounts()
  expect(result.temp).toEqual(await serialReference(context, selector))
}

const TIME_LAT_LON: Dim[] = [
  { name: 'time', size: 6 },
  { name: 'lat', size: 4 },
  { name: 'lon', size: 8 },
]

describe('multi-channel window reads match a serial read of each channel', () => {
  it('reads a contiguous index run once', async () => {
    const context = await makeContext({
      dims: TIME_LAT_LON,
      chunkShape: [4, 2, 3],
    })
    await expectMatchesSerial(context, { time: [10, 20, 30, 40] }, 1)
  })

  it('splits a Fortran-order read with scaling and fill', async () => {
    const context = await makeContext({
      dims: TIME_LAT_LON,
      chunkShape: [4, 2, 3],
      dtype: 'int16',
      order: 'F',
      fillValue: -1,
      attributes: { scale_factor: 0.25, add_offset: 3 },
      values: (n) => ramp(n).map((v) => (v % 7 === 0 ? -1 : v)),
    })
    await expectMatchesSerial(context, { time: [0, 10, 20, 30, 40, 50] }, 1)
  })

  it('reads a bool contiguous run channel by channel', async () => {
    const context = await makeContext({
      dims: TIME_LAT_LON,
      dtype: 'bool',
      values: (n) => ramp(n).map((v) => (v % 3 === 0 ? 1 : 0)),
    })
    await expectMatchesSerial(context, { time: [10, 20, 30] }, 3)
  })

  it('reads a non-contiguous selection channel by channel', async () => {
    const context = await makeContext({
      dims: TIME_LAT_LON,
      chunkShape: [4, 2, 3],
    })
    await expectMatchesSerial(context, { time: [50, 10, 30] }, 3)
  })

  it('reads two multi-value dimensions channel by channel', async () => {
    const context = await makeContext({
      dims: [
        { name: 'band', size: 3, coords: [100, 200, 300] },
        ...TIME_LAT_LON,
      ],
      chunkShape: [2, 4, 2, 3],
    })
    await expectMatchesSerial(
      context,
      { band: [100, 300], time: [10, 20, 30] },
      6
    )
  })

  it('reads a contiguous run behind a single-index dimension once', async () => {
    const context = await makeContext({
      dims: [
        { name: 'band', size: 3, coords: [100, 200, 300] },
        ...TIME_LAT_LON,
      ],
      chunkShape: [2, 4, 2, 3],
    })
    await expectMatchesSerial(context, { band: 200, time: [20, 30, 40] }, 1)
  })

  it('reads channel by channel when the multi-value dimension follows a spatial one', async () => {
    const context = await makeContext({
      dims: [
        { name: 'lat', size: 4 },
        { name: 'time', size: 5 },
        { name: 'lon', size: 8 },
      ],
      chunkShape: [2, 3, 4],
    })
    await expectMatchesSerial(context, { time: [10, 20, 30] }, 3)

    const last = await makeContext({
      dims: [
        { name: 'lat', size: 4 },
        { name: 'lon', size: 8 },
        { name: 'time', size: 5 },
      ],
      chunkShape: [2, 4, 3],
    })
    await expectMatchesSerial(last, { time: [0, 10, 20, 30, 40] }, 5)
  })
})

describe('query read concurrency', () => {
  const MANY_TIMES: Dim[] = [
    { name: 'time', size: 40 },
    { name: 'lat', size: 4 },
    { name: 'lon', size: 8 },
  ]
  const everyOther = Array.from({ length: 20 }, (_, i) => i * 20)
  const slowStore =
    (gate?: Promise<void>) =>
    (memory: { get(key: string): Promise<Uint8Array | undefined> }) => ({
      get: async (key: string) => {
        if (key.includes('/temp/c/')) {
          if (gate) await gate
          await new Promise((resolve) => setTimeout(resolve, 1))
        }
        return memory.get(key)
      },
    })

  it('keeps a point query within the read bound', async () => {
    const context = await makeContext({
      dims: MANY_TIMES,
      chunkShape: [1, 4, 8],
      wrapStore: slowStore(),
    })
    const result = await queryData(
      context,
      { type: 'Point', coordinates: [-157.5, 67.5] },
      { time: everyOther }
    )
    expect(inFlight.calls).toBe(20)
    expect(inFlight.max).toBeGreaterThan(1)
    expect(inFlight.max).toBeLessThanOrEqual(QUERY_MAX_CONCURRENT_READS)
    expect(Object.keys(result.temp)).toHaveLength(20)
    expect((result.temp as NestedValues)[20]).toEqual([64])
  })

  it('keeps every window of a line within one shared bound, in order', async () => {
    const context = await makeContext({
      dims: MANY_TIMES,
      chunkShape: [1, 4, 8],
      wrapStore: slowStore(),
    })
    const lineGeometry: QueryGeometry = {
      type: 'LineString',
      coordinates: [
        [-157.5, 67.5],
        [157.5, 67.5],
      ],
    }
    const result = await queryData(context, lineGeometry, {
      time: everyOther,
    })
    // Eight cells in runs of at most three: three windows of 20 reads.
    expect(inFlight.calls).toBe(60)
    expect(inFlight.max).toBeGreaterThan(1)
    expect(inFlight.max).toBeLessThanOrEqual(QUERY_MAX_CONCURRENT_READS)
    expect((result.temp as NestedValues)[20]).toEqual([
      64, 65, 66, 67, 68, 69, 70, 71,
    ])
    expect(result.coordinates.distance).toHaveLength(8)
  })

  it('rejects on abort mid-read without starting more reads', async () => {
    let release = () => {}
    const gate = new Promise<void>((resolve) => (release = resolve))
    const context = await makeContext({
      dims: MANY_TIMES,
      chunkShape: [1, 4, 8],
      wrapStore: slowStore(gate),
    })
    const unhandled: unknown[] = []
    const onUnhandled = (err: unknown) => unhandled.push(err)
    nodeProcess.on('unhandledRejection', onUnhandled)
    try {
      const controller = new AbortController()
      const pending = queryData(
        context,
        { type: 'Point', coordinates: [-157.5, 67.5] },
        { time: everyOther },
        { signal: controller.signal }
      )
      while (inFlight.calls < QUERY_MAX_CONCURRENT_READS) {
        await new Promise((resolve) => setTimeout(resolve, 0))
      }
      controller.abort()
      release()
      await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
      await new Promise((resolve) => setTimeout(resolve, 20))
      expect(inFlight.calls).toBe(QUERY_MAX_CONCURRENT_READS)
      expect(unhandled).toEqual([])
    } finally {
      nodeProcess.off('unhandledRejection', onUnhandled)
    }
  })

  it('rejects on the first failed read and starts no more', async () => {
    const context = await makeContext({
      dims: MANY_TIMES,
      chunkShape: [1, 4, 8],
      wrapStore: (memory) => ({
        get: async (key: string) => {
          if (key.endsWith('/temp/c/2/0/0')) throw new Error('network down')
          if (key.includes('/temp/c/')) {
            await new Promise((resolve) => setTimeout(resolve, 5))
          }
          return memory.get(key)
        },
      }),
    })
    const unhandled: unknown[] = []
    const onUnhandled = (err: unknown) => unhandled.push(err)
    nodeProcess.on('unhandledRejection', onUnhandled)
    try {
      await expect(
        queryData(
          context,
          { type: 'Point', coordinates: [-157.5, 67.5] },
          { time: everyOther }
        )
      ).rejects.toThrow(/failed to read query data: .*network down/)
      await new Promise((resolve) => setTimeout(resolve, 30))
      expect(inFlight.calls).toBeLessThan(20)
      expect(unhandled).toEqual([])
    } finally {
      nodeProcess.off('unhandledRejection', onUnhandled)
    }
  })
})

describe('selector resolution per query', () => {
  it('attempts an unreadable coordinate array once per query', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    let coordinateReads = 0
    const context = await makeContext({
      dims: TIME_LAT_LON,
      wrapStore: (memory) => ({
        get: async (key: string) => {
          if (key.startsWith('/time/c/')) {
            coordinateReads++
            throw new Error('coordinates unavailable')
          }
          return memory.get(key)
        },
      }),
    })
    try {
      coordinateReads = 0
      const result = await queryData(
        context,
        {
          type: 'LineString',
          coordinates: [
            [-157.5, 67.5],
            [157.5, 67.5],
          ],
        },
        { time: [1, 2, 3] }
      )
      expect(coordinateReads).toBe(1)
      // Numeric values fall back to indices when the coordinates are unreadable.
      expect((result.temp as NestedValues)[2]).toEqual([
        64, 65, 66, 67, 68, 69, 70, 71,
      ])
      expect(warn).toHaveBeenCalledTimes(1)
    } finally {
      warn.mockRestore()
    }
  })
})
