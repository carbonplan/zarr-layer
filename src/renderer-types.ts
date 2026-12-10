import type { BandFormat } from './band-format'
import type { ValueTransform } from './value-transform'
import type { MercatorBounds, MeshMercatorBounds } from './map-utils'
import type { ProjectionData, ShaderData } from './shaders'

export interface RendererUniforms {
  clim: [number, number]
  opacity: number
  fixedDataScale: number
}

/** A custom-shader uniform: a float, or a float array declared at its length. */
export type UniformValue = number | number[] | Float32Array

export interface CustomShaderConfig {
  bands: string[]
  customFrag?: string
  customUniforms?: Record<string, UniformValue>
  /** Storage format of the band texture; decides the sampler type. */
  bandFormat?: BandFormat
}

export interface MapboxParams {
  projection: { name: string }
  globeToMercatorMatrix: number[] | Float32Array | Float64Array
  transition: number
  /** True when this frame uses the direct globe path instead of draped tiles. */
  directGlobePathActive?: boolean
  /** Globe world (ECEF) to clip for the direct globe path: Mapbox's public
   *  projection matrix with an infinite far plane, times its view matrix. */
  ecefClipMatrix?: Float32Array
}

/**
 * Projection modes: {backend}-{input path}
 *
 * 'maplibre-proj4' — flat MapLibre path (region-local Mercator deltas, eye coords)
 * 'maplibre-ecef'  — MapLibre globe path (Mercator deltas → sphere), which
 *                    reaches the poles
 * 'mapbox-proj4'   — Mapbox flat path and draped globe morph
 * 'mapbox-ecef'    — direct Mapbox globe path (Mercator deltas → sphere)
 */
export type ProjectionMode =
  | 'maplibre-proj4'
  | 'maplibre-ecef'
  | 'mapbox-proj4'
  | 'mapbox-ecef'

export interface RenderContext {
  gl: WebGL2RenderingContext
  matrix: number[] | Float32Array | Float64Array
  uniforms: RendererUniforms
  colormapTexture: WebGLTexture
  worldOffsets: number[]
  customShaderConfig?: CustomShaderConfig
  shaderData?: ShaderData
  projectionData?: ProjectionData
  mapbox?: MapboxParams
  isGlobe?: boolean
}

/** Identifies a Mapbox tile for the draped renderToTile path. */
export interface TileId {
  z: number
  x: number
  y: number
}

export interface RegionRenderState {
  /** Null when a custom shader samples band textures instead. */
  texture: WebGLTexture | null
  vertexBuffer: WebGLBuffer
  /** Texture coordinate buffer for sampling resampled data */
  pixCoordBuffer: WebGLBuffer
  mercatorBounds: MercatorBounds
  width: number
  height: number
  /** Latitudes of the texture's v = 0 and v = 1 edges for EPSG:4326 data */
  texLatEdges: [number, number] | null
  /** Band texture array for multi-band custom shaders */
  bandTexture: WebGLTexture | null
  bandTextureKey: string | null
  bandTransform: ValueTransform | null
  /** Index buffer for the adaptive mesh */
  indexBuffer: WebGLBuffer
  /** Number of indices to draw */
  indexCount: number
  /** Normalized-Mercator bounds for reconstructing region-local mesh positions */
  meshBounds: MeshMercatorBounds
}
