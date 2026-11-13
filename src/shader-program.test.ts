import { describe, it, expect } from 'vitest'
import {
  applyProjectionUniforms,
  createShaderProgram,
  makeShaderVariantKey,
  resolveProjectionMode,
  type ShaderProgram,
} from './shader-program'
import { maplibreFragmentShaderSource } from './shaders'
import type { ProjectionMode } from './renderer-types'
import { createRecordingGl, FAKE_SHADER_DATA } from './__fixtures__/fake-gl'

/**
 * The map-settings decision table. Every visible difference between
 * mapbox/maplibre, mercator/globe, and flat/polar-preserving rendering is a
 * different ProjectionMode, and each mode has to reach the GPU as a specific
 * vertex shader with a specific set of uploaded uniforms. Getting the table
 * right but the shader or uniform routing wrong (or vice versa) shows up only
 * as a wrong-looking map, so all three layers are pinned here:
 *
 *   1. (useMapbox, useDirectEcef) -> ProjectionMode
 *   2. ProjectionMode                       -> the GLSL that gets compiled
 *   3. ProjectionMode                       -> which uniforms get uploaded
 */

const ALL_MODES: ProjectionMode[] = [
  'maplibre-proj4',
  'maplibre-ecef',
  'mapbox-proj4',
  'mapbox-ecef',
]

const buildProgram = (projectionMode: ProjectionMode) => {
  const gl = createRecordingGl()
  const { shaderProgram } = createShaderProgram(gl, {
    fragmentShaderSource: maplibreFragmentShaderSource,
    shaderData: FAKE_SHADER_DATA,
    projectionMode,
  })
  return { gl, shaderProgram, source: gl.sourcesFor(shaderProgram.program) }
}

describe('resolveProjectionMode', () => {
  it('maps every (provider, globe) combination', () => {
    // useMapbox, useDirectEcef
    expect(resolveProjectionMode(false, false)).toBe('maplibre-proj4')
    expect(resolveProjectionMode(false, true)).toBe('maplibre-ecef')
    expect(resolveProjectionMode(true, false)).toBe('mapbox-proj4')
    expect(resolveProjectionMode(true, true)).toBe('mapbox-ecef')
  })

  it('defaults to the flat maplibre mode', () => {
    expect(resolveProjectionMode()).toBe('maplibre-proj4')
  })
})

describe('makeShaderVariantKey', () => {
  it('gives every projection mode its own cache entry', () => {
    const keys = ALL_MODES.map((projectionMode) =>
      makeShaderVariantKey({ projectionMode, shaderData: FAKE_SHADER_DATA })
    )
    expect(new Set(keys).size).toBe(ALL_MODES.length)
  })

  it('recompiles when MapLibre swaps its prelude mid-transition', () => {
    // MapLibre hands a different prelude (and variantName) across the
    // globe->mercator morph; reusing the cached program would keep the old
    // prelude.
    const globe = makeShaderVariantKey({
      projectionMode: 'maplibre-ecef',
      shaderData: { ...FAKE_SHADER_DATA, variantName: 'globe' },
    })
    const mercator = makeShaderVariantKey({
      projectionMode: 'maplibre-ecef',
      shaderData: { ...FAKE_SHADER_DATA, variantName: 'mercator' },
    })
    expect(globe).not.toBe(mercator)
  })

  it('keys custom band shaders separately from the base shader', () => {
    const base = makeShaderVariantKey({ projectionMode: 'mapbox-proj4' })
    const banded = makeShaderVariantKey({
      projectionMode: 'mapbox-proj4',
      customShaderConfig: { bands: ['red', 'nir'] },
    })
    expect(banded).not.toBe(base)
    expect(banded).toContain('red_nir')
  })

  it('keys custom shaders by uniform array length', () => {
    const key = (customUniforms: Record<string, number | number[]>) =>
      makeShaderVariantKey({
        projectionMode: 'mapbox-proj4',
        customShaderConfig: { bands: ['a'], customUniforms },
      })
    // Lengths are compiled into the declarations; values are not.
    expect(key({ w: [1, 2] })).toBe(key({ w: [3, 4] }))
    expect(key({ w: [1, 2] })).not.toBe(key({ w: [1, 2, 3] }))
    expect(key({ w: 1 })).not.toBe(key({ w: [1] }))
  })
})

describe('projection mode -> compiled vertex shader', () => {
  it('maplibre flat uses the eye-coords output and the prelude', () => {
    const { source } = buildProgram('maplibre-proj4')
    // Region-local mercator deltas plus a precomputed anchor keep high zoom
    // free of jitter.
    expect(source.vertex).toContain('#define ZARR_FAKE 1')
    expect(source.vertex).toContain('vec2 mercDelta')
    expect(source.vertex).toContain('gl_Position = u_anchor_clip + deltaClip;')
  })

  it('maplibre globe builds vertices on the sphere and blends to flat', () => {
    const { source } = buildProgram('maplibre-ecef')
    expect(source.vertex).toContain('vec3 ecef')
    expect(source.vertex).toContain('u_projection_matrix * vec4(ecef, 1.0)')
    // The flat fallback the globe morph blends toward.
    expect(source.vertex).toContain('u_projection_fallback_matrix')
    expect(source.vertex).toContain('u_projection_transition')
  })

  it('mapbox flat and globe share one shader driven by the transition', () => {
    const { source } = buildProgram('mapbox-proj4')
    // Mapbox drives mercator/globe from a single program: the mix() endpoint is
    // chosen by u_globe_transition, so a mercator map is transition=1 here.
    expect(source.vertex).toContain('u_globe_transition')
    expect(source.vertex).toContain('mix(globeClip, mercClip')
    expect(source.vertex).toContain('u_tile_render == 1')
    expect(source.vertex).not.toContain('projectTile')
  })

  it('mapbox globe uses the Y-DOWN ECEF sphere with a depth bias', () => {
    const { source } = buildProgram('mapbox-ecef')
    expect(source.vertex).toContain('-GLOBE_RADIUS * sin(latRad)')
    // `matrix` is projection * view from Mapbox's public render parameters,
    // which already map the ECEF sphere to clip space.
    expect(source.vertex).toContain('matrix * vec4(ecef, 1.0)')
    // Keeps the custom layer off the globe surface it z-fights with.
    expect(source.vertex).toContain('gl_Position.z -=')
  })

  it('resolves eye-coords uniforms only on the source-projected flat variants', () => {
    // Other variants never reference them, so the compiler drops them and the
    // per-region uploads in renderRegion become no-ops.
    for (const mode of ALL_MODES) {
      const { shaderProgram } = buildProgram(mode)
      const usesEyeCoords = mode.endsWith('-proj4')
      expect(!!shaderProgram.eyeMatrixLoc).toBe(usesEyeCoords)
      expect(!!shaderProgram.anchorClipLoc).toBe(usesEyeCoords)
    }
  })

  it('gives the draped mapbox modes the globe-to-mercator matrix and maplibre modes none', () => {
    for (const mode of ALL_MODES) {
      const { shaderProgram } = buildProgram(mode)
      const isMapbox = mode.startsWith('mapbox')
      // The direct globe path projects ECEF with a single world-to-clip
      // matrix, so it has no mercator detour to feed.
      const drapedMapbox = isMapbox && mode !== 'mapbox-ecef'
      expect(!!shaderProgram.globeToMercMatrixLoc).toBe(drapedMapbox)
      expect(!!shaderProgram.projMatrixLoc).toBe(!isMapbox)
    }
  })

  it('drops the globe blend uniforms on the direct mapbox globe path', () => {
    // mapbox-ecef only ever draws the fully-globe endpoint, so it has no
    // mercator blend and no draped-tile branch to switch on.
    const direct = buildProgram('mapbox-ecef').shaderProgram
    expect(direct.globeTransitionLoc).toBeNull()
    expect(direct.tileRenderLoc).toBeNull()

    // The draped mode carries both, since one program serves the whole morph.
    const draped = buildProgram('mapbox-proj4').shaderProgram
    expect(draped.globeTransitionLoc).not.toBeNull()
    expect(draped.tileRenderLoc).not.toBeNull()
  })
})

describe('applyProjectionUniforms', () => {
  const MATRIX = Array.from({ length: 16 }, (_, i) => i)
  const ECEF_CLIP = new Float32Array(16).fill(9)
  const GLOBE_TO_MERC = new Float32Array(16).fill(3)

  const projectionData = {
    mainMatrix: MATRIX,
    fallbackMatrix: new Float32Array(16).fill(2),
    tileMercatorCoords: [0, 0, 1, 1] as [number, number, number, number],
    clippingPlane: [0, 0, 1, 0] as [number, number, number, number],
    projectionTransition: 0.6,
  }

  const mapbox = {
    projection: { name: 'globe' },
    globeToMercatorMatrix: GLOBE_TO_MERC,
    transition: 0.25,
    ecefClipMatrix: ECEF_CLIP,
  }

  const apply = (
    mode: ProjectionMode,
    options: {
      withProjectionData?: boolean
      withMapbox?: boolean
      isGlobeTileRender?: boolean
    } = {}
  ) => {
    const { gl, shaderProgram } = buildProgram(mode)
    gl.calls.length = 0
    applyProjectionUniforms(
      gl,
      shaderProgram,
      MATRIX,
      options.withProjectionData === false ? undefined : projectionData,
      options.withMapbox === false ? undefined : mapbox,
      options.isGlobeTileRender
    )
    return { gl, shaderProgram }
  }

  const uploadFor = (gl: ReturnType<typeof createRecordingGl>, name: string) =>
    gl.calls.find((call) => call.args[0] === name)

  it('routes maplibre modes to the maplibre projection uniforms', () => {
    for (const mode of ['maplibre-proj4', 'maplibre-ecef'] as const) {
      const { gl } = apply(mode)
      expect(uploadFor(gl, 'u_projection_matrix')?.args[1]).toEqual(
        new Float32Array(MATRIX)
      )
      expect(uploadFor(gl, 'u_projection_fallback_matrix')).toBeDefined()
      expect(uploadFor(gl, 'u_projection_transition')?.args[1]).toBe(0.6)
      // Only the prelude's projectTile() reads it, and no variant calls that.
      expect(uploadFor(gl, 'u_projection_tile_mercator_coords')).toBeUndefined()
      // Mapbox's `matrix` does not exist in these programs; uploading it would
      // mean the provider detection upstream went wrong.
      expect(uploadFor(gl, 'matrix')).toBeUndefined()
      expect(uploadFor(gl, 'u_globe_to_merc')).toBeUndefined()
    }
  })

  it('uploads nothing for maplibre when projection data is absent', () => {
    // Legacy MapLibre without a prelude has no projection data; a partial
    // upload would leave stale matrices from the previous frame in place.
    const { gl } = apply('maplibre-ecef', { withProjectionData: false })
    expect(gl.calls).toHaveLength(0)
  })

  it('routes the draped mapbox mode to the matrix and globe uniforms', () => {
    const { gl } = apply('mapbox-proj4')
    expect(uploadFor(gl, 'matrix')?.args[1]).toEqual(new Float32Array(MATRIX))
    expect(uploadFor(gl, 'u_globe_to_merc')?.args[1]).toBe(GLOBE_TO_MERC)
    expect(uploadFor(gl, 'u_globe_transition')?.args[1]).toBe(0.25)
    expect(uploadFor(gl, 'u_projection_matrix')).toBeUndefined()
  })

  it('defaults a missing mapbox transition to mercator', () => {
    const { gl } = apply('mapbox-proj4', { withMapbox: false })
    expect(uploadFor(gl, 'u_globe_transition')?.args[1]).toBe(1)
  })

  it('gives the direct globe path the ECEF clip matrix', () => {
    // The custom-layer matrix expects mercator input and carries the regular
    // far plane; the ECEF path needs the globe-world product with the
    // infinite far plane or it z-fights against the globe surface.
    const { gl } = apply('mapbox-ecef')
    expect(uploadFor(gl, 'matrix')?.args[1]).toBe(ECEF_CLIP)
  })

  it('keeps the tile matrix when the direct globe path renders a tile', () => {
    const { gl } = apply('mapbox-ecef', { isGlobeTileRender: true })
    expect(uploadFor(gl, 'matrix')?.args[1]).toEqual(new Float32Array(MATRIX))
  })

  it('never swaps in the ECEF clip matrix on the draped mapbox mode', () => {
    const { gl } = apply('mapbox-proj4')
    expect(uploadFor(gl, 'matrix')?.args[1]).not.toBe(ECEF_CLIP)
  })

  it('flags tile rendering so the shader takes its flat branch', () => {
    // renderToTile draws into a flat tile texture that Mapbox then drapes; the
    // shader must not apply the globe projection a second time.
    const draped = apply('mapbox-proj4', { isGlobeTileRender: true })
    expect(uploadFor(draped.gl, 'u_tile_render')?.args[1]).toBe(1)

    const direct = apply('mapbox-proj4', { isGlobeTileRender: false })
    expect(uploadFor(direct.gl, 'u_tile_render')?.args[1]).toBe(0)
  })
})

describe('shader program uniform surface', () => {
  it('exposes the latitude lookup uniforms on every mode', () => {
    // Draped tiles are Mercator in every mode, so any program may need the
    // EPSG:4326 latitude lookup.
    for (const mode of ALL_MODES) {
      const { shaderProgram } = buildProgram(mode)
      const program: ShaderProgram = shaderProgram
      expect(program.latLookupLoc).not.toBeNull()
      expect(program.latAnchorLoc).not.toBeNull()
      expect(program.latShiftLoc).not.toBeNull()
    }
  })
})

describe('driver-eliminated uniforms', () => {
  const build = (gl: ReturnType<typeof createRecordingGl>) =>
    createShaderProgram(gl, {
      fragmentShaderSource: maplibreFragmentShaderSource,
      shaderData: FAKE_SHADER_DATA,
      projectionMode: 'maplibre-proj4',
    })

  it('builds the flat source-projected shader without the mercator-only uniforms', () => {
    // In that variant gl_Position is u_anchor_clip + deltaClip, so shift_x,
    // shift_y and u_worldXOffset reach nothing the fragment shader reads. Mesa
    // eliminates the chain at link time and reports the uniforms inactive;
    // NVIDIA keeps them. Throwing here made the layer vanish on Intel/AMD GPUs
    // the moment MapLibre left the globe transition (opengeos/GeoLibre#2357).
    const gl = createRecordingGl({
      inactiveUniforms: ['shift_x', 'shift_y', 'u_worldXOffset'],
    })
    const { shaderProgram } = build(gl)
    expect(shaderProgram.shiftXLoc).toBeNull()
    expect(shaderProgram.shiftYLoc).toBeNull()
    expect(shaderProgram.worldXOffsetLoc).toBeNull()
  })

  it('builds a custom shader that reads neither opacity nor any band', () => {
    const gl = createRecordingGl({
      inactiveUniforms: ['opacity', 'u_texScale', 'u_texOffset'],
    })
    const { shaderProgram } = createShaderProgram(gl, {
      fragmentShaderSource: maplibreFragmentShaderSource,
      shaderData: FAKE_SHADER_DATA,
      projectionMode: 'maplibre-proj4',
      customShaderConfig: {
        bands: ['temp'],
        customFrag: 'fragColor = vec4(1.0, 0.0, 0.0, 1.0);',
      },
    })
    expect(shaderProgram.opacityLoc).toBeNull()
    expect(shaderProgram.texScaleLoc).toBeNull()
    expect(shaderProgram.texOffsetLoc).toBeNull()
  })

  it('still rejects a program missing a uniform every variant samples', () => {
    const gl = createRecordingGl({ inactiveUniforms: ['opacity'] })
    expect(() => build(gl)).toThrow(
      'Failed to get uniform location for opacity'
    )
  })
})
