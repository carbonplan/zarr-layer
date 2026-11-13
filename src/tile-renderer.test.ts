import { describe, expect, it, vi } from 'vitest'
import { renderTile } from './tile-renderer'
import type { RenderContext } from './renderer-types'
import type { ZarrRenderer } from './zarr-renderer'

describe('renderTile', () => {
  it('builds no program for a tile with no regions', () => {
    const getProgram = vi.fn()
    const renderer = { getProgram, gl: {} } as unknown as ZarrRenderer

    const needsRedraw = renderTile({
      renderer,
      tileId: { z: 0, x: 0, y: 0 },
      context: {} as RenderContext,
      regions: [],
      northUp: true,
    })

    expect(needsRedraw).toBe(false)
    expect(getProgram).not.toHaveBeenCalled()
  })
})
