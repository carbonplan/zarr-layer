import {
  applyProjectionUniforms,
  createShaderProgram,
  makeShaderVariantKey,
  resolveProjectionMode,
  type ShaderProgram,
} from './shader-program'
import type { ProjectionData, ShaderData } from './shaders'
import type {
  CustomShaderConfig,
  MapboxParams,
  RendererUniforms,
} from './renderer-types'
export { type ShaderProgram } from './shader-program'

export class ZarrRenderer {
  readonly gl: WebGL2RenderingContext
  private fragmentShaderSource: string
  private shaderCache: Map<string, ShaderProgram> = new Map()

  constructor(gl: WebGL2RenderingContext, fragmentShaderSource: string) {
    this.gl = ZarrRenderer.resolveGl(gl)
    this.fragmentShaderSource = fragmentShaderSource
    // Shaders are created lazily in getProgram() when shaderData is available
  }

  private static resolveGl(gl: WebGL2RenderingContext): WebGL2RenderingContext {
    const hasWebGL2Methods =
      gl &&
      typeof gl.getUniformLocation === 'function' &&
      typeof gl.drawBuffers === 'function'
    if (hasWebGL2Methods) return gl
    throw new Error('Invalid WebGL2 context: missing required WebGL2 methods')
  }

  getProgram(
    shaderData?: ShaderData,
    customShaderConfig?: CustomShaderConfig,
    useMapbox: boolean = false,
    useDirectEcef: boolean = false
  ): ShaderProgram {
    const projectionMode = resolveProjectionMode(useMapbox, useDirectEcef)
    const variantName = makeShaderVariantKey({
      projectionMode,
      shaderData,
      customShaderConfig,
    })

    const cached = this.shaderCache.get(variantName)
    if (cached) {
      return cached
    }

    const { shaderProgram } = createShaderProgram(this.gl, {
      fragmentShaderSource: this.fragmentShaderSource,
      shaderData,
      customShaderConfig,
      projectionMode,
      variantName,
    })

    this.shaderCache.set(variantName, shaderProgram)
    return shaderProgram
  }

  applyCommonUniforms(
    shaderProgram: ShaderProgram,
    colormapTexture: WebGLTexture,
    uniforms: RendererUniforms,
    customShaderConfig?: CustomShaderConfig,
    projectionData?: ProjectionData,
    mapbox?: MapboxParams,
    matrix?: number[] | Float32Array | Float64Array,
    isGlobeTileRender: boolean = false
  ): void {
    const gl = this.gl

    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)

    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, colormapTexture)
    if (shaderProgram.cmapLoc) {
      gl.uniform1i(shaderProgram.cmapLoc, 1)
    }
    if (shaderProgram.colormapLoc) {
      gl.uniform1i(shaderProgram.colormapLoc, 1)
    }

    if (shaderProgram.climLoc) {
      gl.uniform2f(shaderProgram.climLoc, uniforms.clim[0], uniforms.clim[1])
    }

    gl.uniform1f(shaderProgram.opacityLoc, uniforms.opacity)
    if (shaderProgram.dataScaleLoc) {
      gl.uniform1f(shaderProgram.dataScaleLoc, uniforms.fixedDataScale)
    }
    gl.uniform2f(shaderProgram.texScaleLoc, 1.0, 1.0)
    gl.uniform2f(shaderProgram.texOffsetLoc, 0.0, 0.0)

    if (customShaderConfig?.customUniforms) {
      for (const [name, value] of Object.entries(
        customShaderConfig.customUniforms
      )) {
        const loc = shaderProgram.customUniformLocs.get(name)
        if (!loc) continue
        if (typeof value === 'number') {
          gl.uniform1f(loc, value)
        } else {
          gl.uniform1fv(loc, value)
        }
      }
    }

    if (matrix) {
      applyProjectionUniforms(
        gl,
        shaderProgram,
        matrix,
        projectionData,
        mapbox,
        isGlobeTileRender
      )
    }
    // NOTE: the eye-coords uniforms (u_eye_matrix, u_anchor_clip) for the
    // source-projected flat path are uploaded PER REGION in renderRegion, where
    // the per-region mercator origin (shift_x, shift_y) is known. See
    // VERTEX_TO_WGS84_TO_MERCATOR.
  }

  dispose() {
    const gl = this.gl
    for (const [, shader] of this.shaderCache) {
      gl.deleteProgram(shader.program)
    }
    this.shaderCache.clear()
  }
}
