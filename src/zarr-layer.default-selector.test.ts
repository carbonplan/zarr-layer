import { describe, it, expect, vi } from 'vitest'
import { ZarrLayer } from './zarr-layer'
import { buildMemoryZarrStore, ramp } from './__fixtures__/memory-zarr'
import { createRecordingGl } from './__fixtures__/fake-gl'
import type { MapLike, ZarrLayerOptions } from './types'

function staticMap() {
  return {
    getProjection: () => ({ type: 'mercator' }),
    getTerrain: () => null,
    getZoom: () => 0,
    getBounds: () => ({
      getWest: () => -180,
      getEast: () => 180,
      toArray: () => [
        [-180, -85],
        [180, 85],
      ],
    }),
    getRenderWorldCopies: () => true,
    triggerRepaint: vi.fn(),
    on: vi.fn(),
    off: vi.fn(),
  } as unknown as MapLike
}

// Three 4x8 time slices; slice t holds 100 * t + pixel index. The time
// coordinate holds 0 at index 1, so resolving 0 by value would read slice 1.
function store() {
  const slice = (t: number) => ramp(32).map((v) => 100 * t + v)
  return buildMemoryZarrStore({
    arrays: [
      {
        name: 'temperature',
        shape: [3, 4, 8],
        chunkShape: [1, 4, 8],
        dimensionNames: ['time', 'lat', 'lon'],
        chunks: { '0/0/0': slice(0), '1/0/0': slice(1), '2/0/0': slice(2) },
      },
      {
        name: 'time',
        shape: [3],
        chunkShape: [3],
        dimensionNames: ['time'],
        chunks: { '0': [5, 0, 9] },
      },
    ],
  })
}

describe('a dimension the selector does not name', () => {
  it('reads index 0 without loading its coordinates', async () => {
    const memory = store()
    const get = vi.spyOn(memory, 'get')
    const layer = new ZarrLayer({
      id: 'zarr',
      variable: 'temperature',
      selector: {},
      colormap: [
        [0, 0, 0],
        [255, 255, 255],
      ],
      clim: [0, 300],
      crs: 'EPSG:4326',
      bounds: [-180, -90, 180, 90],
      latIsAscending: false,
      store: memory,
    } as ZarrLayerOptions)
    layer.onAdd(staticMap(), createRecordingGl())
    await layer.ready

    const result = await layer.queryData({
      type: 'Point',
      coordinates: [((3 + 0.5) / 8) * 360 - 180, 67.5],
    })
    expect(result.temperature).toEqual([3])
    expect(get.mock.calls.map(([key]) => key)).not.toContain('/time/c/0')
  })
})
