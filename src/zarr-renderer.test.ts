import { describe, it, expect, vi } from 'vitest'
import { ZarrRenderer } from './zarr-renderer'
import { maplibreFragmentShaderSource } from './shaders'
import type { CustomShaderConfig, RendererUniforms } from './renderer-types'
import { createRecordingGl, FAKE_SHADER_DATA } from './__fixtures__/fake-gl'

const uniforms: RendererUniforms = {
  clim: [0, 1],
  opacity: 1,
  fixedDataScale: 1,
}

const customFrag = 'fragColor = vec4(temp * gain * weights[0]) * opacity;'

function draw(
  gl: ReturnType<typeof createRecordingGl>,
  renderer: ZarrRenderer,
  config: CustomShaderConfig
) {
  const program = renderer.getProgram(FAKE_SHADER_DATA, config)
  renderer.applyCommonUniforms(program, {} as WebGLTexture, uniforms, config)
  return program
}

describe('custom uniforms', () => {
  it('uploads floats with uniform1f and arrays with uniform1fv', () => {
    const gl = createRecordingGl()
    const config: CustomShaderConfig = {
      bands: ['temp'],
      customFrag,
      customUniforms: { gain: 2, weights: new Float32Array([0.5, 0.25]) },
    }
    const renderer = new ZarrRenderer(gl, maplibreFragmentShaderSource)
    draw(gl, renderer, config)

    expect(gl.callsTo('uniform1f')).toContainEqual({
      name: 'uniform1f',
      args: ['gain', 2],
    })
    expect(gl.callsTo('uniform1fv')).toEqual([
      { name: 'uniform1fv', args: ['weights', [0.5, 0.25]] },
    ])
  })

  it('recompiles when an array changes length, not when its values change', () => {
    const gl = createRecordingGl()
    const config: CustomShaderConfig = {
      bands: ['temp'],
      customFrag,
      customUniforms: { gain: 1, weights: [1, 2] },
    }
    const renderer = new ZarrRenderer(gl, maplibreFragmentShaderSource)
    const first = draw(gl, renderer, config)

    config.customUniforms = { gain: 1, weights: [3, 4] }
    expect(draw(gl, renderer, config)).toBe(first)

    config.customUniforms = { gain: 1, weights: [1, 2, 3] }
    const resized = draw(gl, renderer, config)
    expect(resized).not.toBe(first)
    expect(gl.sourcesFor(resized.program).fragment).toContain(
      'uniform float weights[3];'
    )
  })

  it('leaves the uniform budget to the driver', () => {
    // Only uniforms the shader reads count against the budget, which the
    // driver knows and this library does not, so a large array links when
    // the driver accepts it.
    const gl = createRecordingGl({ maxFragmentUniformVectors: 16 })
    const config: CustomShaderConfig = {
      bands: ['temp'],
      customFrag,
      customUniforms: { gain: 1, weights: new Float32Array(64) },
    }
    const renderer = new ZarrRenderer(gl, maplibreFragmentShaderSource)
    expect(() => renderer.getProgram(FAKE_SHADER_DATA, config)).not.toThrow()
  })

  it('counts the uniform vectors when a program fails to link', () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    try {
      const gl = createRecordingGl({
        maxFragmentUniformVectors: 16,
        linkFails: true,
      })
      const config: CustomShaderConfig = {
        bands: ['temp'],
        customFrag,
        customUniforms: { gain: 1, weights: new Float32Array(64) },
      }
      const renderer = new ZarrRenderer(gl, maplibreFragmentShaderSource)
      expect(() => renderer.getProgram(FAKE_SHADER_DATA, config)).toThrow(
        /declares \d+ uniform vectors, 65 of them for the custom uniforms and \d+ for the layer and the shader's own; this device allows 16\./
      )
    } finally {
      errorSpy.mockRestore()
    }
  })
})

describe('getProgram', () => {
  it('builds the flat source-projected program for each provider', () => {
    const gl = createRecordingGl()
    const renderer = new ZarrRenderer(gl, maplibreFragmentShaderSource)
    expect(
      renderer.getProgram(FAKE_SHADER_DATA, undefined, true).projectionMode
    ).toBe('mapbox-proj4')
    expect(
      renderer.getProgram(FAKE_SHADER_DATA, undefined, false).projectionMode
    ).toBe('maplibre-proj4')
  })
})
