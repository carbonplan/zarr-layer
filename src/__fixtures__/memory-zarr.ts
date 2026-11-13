/**
 * @module __fixtures__/memory-zarr
 *
 * Builds an in-memory, zarrita-compatible Zarr v3 store from a declarative
 * spec — no network, filesystem, or GL. The returned object implements the
 * zarrita `Readable` interface (`get(key)`), so it can be passed to
 * `new ZarrStore({ customStore })` to exercise the real metadata → description
 * pipeline against frozen fixture bytes.
 *
 * Store keys use zarrita's leading-slash convention (`/zarr.json`,
 * `/lat/zarr.json`, `/lat/c/0`). Arrays are written uncompressed with the v3
 * `bytes` codec, so chunk bytes are just the raw little-endian typed-array
 * buffer.
 */

export interface ArraySpec {
  /** Array name / path segment (e.g. 'temperature', 'lat'). */
  name: string
  shape: number[]
  chunkShape: number[]
  /** Defaults to 'float32'. */
  dtype?:
    | 'float32'
    | 'float64'
    | 'int8'
    | 'uint8'
    | 'int16'
    | 'uint16'
    | 'int64'
    | 'uint64'
    | 'bool'
  fillValue?: number | null
  dimensionNames?: string[]
  /** Array-level attributes (e.g. scale_factor, add_offset). */
  attributes?: Record<string, unknown>
  /**
   * Chunk data keyed by chunk index joined with '/' (matching the v3 default
   * chunk-key encoding). A 1D array's only chunk is `'0'`; a 3D array's is
   * `'0/0/0'`.
   */
  chunks?: Record<string, ArrayLike<number>>
  /**
   * 'F' stores chunks in Fortran order through a transpose codec. Chunk data
   * is still given in C order and converted when written.
   */
  order?: 'C' | 'F'
}

/** Reorder a C-order chunk into Fortran order. */
function toFortranOrder(data: ArrayLike<number>, shape: number[]): number[] {
  const out = new Array<number>(data.length)
  const index = new Array<number>(shape.length).fill(0)
  for (let i = 0; i < data.length; i++) {
    let f = 0
    let stride = 1
    for (let d = 0; d < shape.length; d++) {
      f += index[d] * stride
      stride *= shape[d]
    }
    out[f] = data[i]
    for (let d = shape.length - 1; d >= 0; d--) {
      if (++index[d] < shape[d]) break
      index[d] = 0
    }
  }
  return out
}

export interface ZarrSpec {
  /** Root group attributes (e.g. `multiscales`). */
  attributes?: Record<string, unknown>
  arrays: ArraySpec[]
}

const CHUNK_ENCODERS: Record<string, (data: ArrayLike<number>) => Uint8Array> =
  {
    float32: (data) => new Uint8Array(Float32Array.from(data).buffer),
    float64: (data) => new Uint8Array(Float64Array.from(data).buffer),
    int8: (data) => new Uint8Array(Int8Array.from(data).buffer),
    uint8: (data) => Uint8Array.from(data),
    int16: (data) => new Uint8Array(Int16Array.from(data).buffer),
    uint16: (data) => new Uint8Array(Uint16Array.from(data).buffer),
    bool: (data) => Uint8Array.from(data, (v) => (v ? 1 : 0)),
    int64: (data) =>
      new Uint8Array(BigInt64Array.from(Array.from(data, BigInt)).buffer),
    uint64: (data) =>
      new Uint8Array(BigUint64Array.from(Array.from(data, BigInt)).buffer),
  }

/** Minimal Readable shape; matches zarrita's `Readable` structurally. */
export interface MemoryStore {
  get(key: string): Promise<Uint8Array | undefined>
}

export function buildMemoryZarrStore(spec: ZarrSpec): MemoryStore {
  const map = new Map<string, Uint8Array>()
  const enc = new TextEncoder()
  const writeJson = (key: string, value: unknown) =>
    map.set(key, enc.encode(JSON.stringify(value)))

  writeJson('/zarr.json', {
    zarr_format: 3,
    node_type: 'group',
    attributes: spec.attributes ?? {},
  })

  for (const a of spec.arrays) {
    const dtype = a.dtype ?? 'float32'
    writeJson(`/${a.name}/zarr.json`, {
      zarr_format: 3,
      node_type: 'array',
      shape: a.shape,
      data_type: dtype,
      chunk_grid: {
        name: 'regular',
        configuration: { chunk_shape: a.chunkShape },
      },
      chunk_key_encoding: {
        name: 'default',
        configuration: { separator: '/' },
      },
      codecs: [
        ...(a.order === 'F'
          ? [
              {
                name: 'transpose',
                configuration: {
                  order: a.shape.map((_, d) => a.shape.length - 1 - d),
                },
              },
            ]
          : []),
        { name: 'bytes', configuration: { endian: 'little' } },
      ],
      fill_value: a.fillValue ?? null,
      dimension_names: a.dimensionNames,
      attributes: a.attributes ?? {},
    })

    const encode = CHUNK_ENCODERS[dtype]
    for (const [idx, data] of Object.entries(a.chunks ?? {})) {
      const stored = a.order === 'F' ? toFortranOrder(data, a.chunkShape) : data
      map.set(`/${a.name}/c/${idx}`, encode(stored))
    }
  }

  return { get: async (key: string) => map.get(key) }
}

/** Build a row-major ramp [0, 1, ..., n-1] of the given length. */
export function ramp(length: number): number[] {
  return Array.from({ length }, (_, i) => i)
}
