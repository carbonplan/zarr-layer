/** Reads one query keeps in flight at once, across all of its windows. */
export const QUERY_MAX_CONCURRENT_READS = 8

export type ReadLimiter = {
  /**
   * Start `read` once a slot is free. After any read fails or `signal`
   * aborts, reads not yet started reject with that failure instead.
   */
  run<T>(read: () => Promise<T>): Promise<T>
  /** Resolves once every queued read has started, or the limiter failed. */
  drained(): Promise<void>
  readonly failed: boolean
}

const abortError = () =>
  new DOMException('The operation was aborted.', 'AbortError')

export function createReadLimiter(
  maxInFlight: number,
  signal?: AbortSignal
): ReadLimiter {
  type Queued = { start: () => void; reject: (err: unknown) => void }
  const queue: Queued[] = []
  let drainWaiters: (() => void)[] = []
  let active = 0
  let failure: { error: unknown } | null = null

  const notifyDrained = () => {
    if (queue.length > 0 && !failure) return
    const waiters = drainWaiters
    drainWaiters = []
    for (const resolve of waiters) resolve()
  }

  const fail = (error: unknown) => {
    if (failure) return
    failure = { error }
    for (const queued of queue.splice(0)) queued.reject(error)
    notifyDrained()
  }

  const pump = () => {
    while (!failure && active < maxInFlight && queue.length > 0) {
      if (signal?.aborted) {
        fail(abortError())
        break
      }
      queue.shift()!.start()
    }
    notifyDrained()
  }

  return {
    run<T>(read: () => Promise<T>): Promise<T> {
      if (failure) return Promise.reject(failure.error)
      return new Promise<T>((resolve, reject) => {
        queue.push({
          reject,
          start: () => {
            active++
            let pending: Promise<T>
            try {
              pending = read()
            } catch (err) {
              pending = Promise.reject(err)
            }
            pending.then(
              (value) => {
                active--
                resolve(value)
                pump()
              },
              (err) => {
                active--
                fail(err)
                reject(err)
                pump()
              }
            )
          },
        })
        pump()
      })
    },
    drained() {
      if (queue.length === 0 || failure) return Promise.resolve()
      return new Promise((resolve) => drainWaiters.push(resolve))
    },
    get failed() {
      return failure !== null
    },
  }
}

/**
 * Run `task` over `items`, admitting the next item only once every read the
 * earlier ones queued has started. The limiter bounds reads in flight; this
 * keeps queued work, and the buffers items allocate, to the few items being
 * read. Results keep the order of `items`, and the first failure rejects.
 */
export async function runAdmitted<I, R>(
  limiter: ReadLimiter,
  items: readonly I[],
  task: (item: I) => Promise<R>
): Promise<R[]> {
  const started: Promise<R>[] = []
  let taskFailed = false
  for (const item of items) {
    if (started.length > 0) await limiter.drained()
    if (limiter.failed || taskFailed) break
    const pending = task(item)
    pending.catch(() => {
      taskFailed = true
    })
    started.push(pending)
  }
  return Promise.all(started)
}
