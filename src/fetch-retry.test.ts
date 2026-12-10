import { describe, it, expect } from 'vitest'
import * as zarr from 'zarrita'
import {
  RETRY_MAX_DELAY_MS,
  classifyFetchFailure,
  retryDelay,
  shouldRetry,
} from './fetch-retry'

describe('classifyFetchFailure', () => {
  it.each([
    ['Unexpected response status 500 Internal Server Error', 'transient'],
    ['Unexpected response status 503 Service Unavailable', 'transient'],
    ['Unexpected response status 429 Too Many Requests', 'transient'],
    ['Unexpected response status 408 Request Timeout', 'transient'],
    ['Unexpected response status 403 Forbidden', 'permanent'],
    ['Unexpected response status 400 Bad Request', 'permanent'],
    ['Invalid codec configuration', 'unknown'],
  ])('%s is %s', (message, kind) => {
    expect(classifyFetchFailure(new Error(message))).toBe(kind)
  })

  it('treats a request that got no response as transient', () => {
    expect(classifyFetchFailure(new TypeError('Failed to fetch'))).toBe(
      'transient'
    )
    const timeout = new Error('signal timed out')
    timeout.name = 'TimeoutError'
    expect(classifyFetchFailure(timeout)).toBe('transient')
  })

  it('reads a status from a wrapped cause or a status field', () => {
    const wrapped = Object.assign(new Error('read failed'), {
      cause: new Error('Unexpected response status 502 Bad Gateway'),
    })
    expect(classifyFetchFailure(wrapped)).toBe('transient')
    expect(classifyFetchFailure({ status: 404 })).toBe('permanent')
  })
})

describe('classifyFetchFailure on zarrita errors', () => {
  const openArray = async (chunk: Uint8Array) => {
    const metadata = {
      zarr_format: 3,
      node_type: 'array',
      shape: [4],
      data_type: 'float32',
      chunk_grid: { name: 'regular', configuration: { chunk_shape: [4] } },
      chunk_key_encoding: {
        name: 'default',
        configuration: { separator: '/' },
      },
      fill_value: 0,
      codecs: [
        { name: 'bytes', configuration: { endian: 'little' } },
        { name: 'gzip', configuration: { level: 1 } },
      ],
      attributes: {},
    }
    const entries = new Map<string, Uint8Array>([
      ['/zarr.json', new TextEncoder().encode(JSON.stringify(metadata))],
      ['/c/0', chunk],
    ])
    const store = { get: async (key: string) => entries.get(key) }
    return zarr.open.v3(zarr.root(store), { kind: 'array' })
  }

  it('treats a chunk that cannot be decoded as permanent', async () => {
    const array = await openArray(new Uint8Array([1, 2, 3]))
    const err = await zarr.get(array).catch((e: unknown) => e)
    expect(zarr.isZarritaError(err, 'CodecPipelineError')).toBe(true)
    expect(classifyFetchFailure(err)).toBe('permanent')
  })

  it('treats a selection outside the array as permanent', async () => {
    const array = await openArray(new Uint8Array([1, 2, 3]))
    const err = await zarr.get(array, [9]).catch((e: unknown) => e)
    expect(zarr.isZarritaError(err, 'InvalidSelectionError')).toBe(true)
    expect(classifyFetchFailure(err)).toBe('permanent')
  })
})

describe('retryDelay', () => {
  it('doubles from one second up to a ceiling, with jitter below it', () => {
    expect(retryDelay(1, () => 1)).toBe(1000)
    expect(retryDelay(3, () => 1)).toBe(4000)
    expect(retryDelay(20, () => 1)).toBe(RETRY_MAX_DELAY_MS)
    expect(retryDelay(3, () => 0)).toBe(2000)
  })
})

describe('shouldRetry', () => {
  it('retries transient failures indefinitely and permanent ones never', () => {
    expect(shouldRetry('transient', 50)).toBe(true)
    expect(shouldRetry('permanent', 1)).toBe(false)
    expect(shouldRetry('unknown', 1)).toBe(true)
    expect(shouldRetry('unknown', 3)).toBe(false)
  })
})
