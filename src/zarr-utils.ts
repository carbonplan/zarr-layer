/**
 * @module zarr-utils
 *
 * Utility functions for reading, interpreting, and slicing Zarr datasets
 * adapted from zarr-cesium/src/zarr-utils.ts
 */

import * as zarr from 'zarrita'
import type { Readable } from '@zarrita/storage'
import {
  type SelectorSpec,
  type SelectorValue,
  type NormalizedSelector,
  type Selector,
  type SpatialDimensions,
  type DimIndicesProps,
} from './types'
import { SPATIAL_DIMENSION_ALIASES } from './constants'

export const resolveOpenFunc = (
  zarrVersion: 2 | 3 | null
): typeof zarr.open => {
  if (zarrVersion === 2) return zarr.open.v2 as typeof zarr.open
  if (zarrVersion === 3) return zarr.open.v3 as typeof zarr.open
  return zarr.open
}

/**
 * Sanitizes a string to be a valid GLSL identifier.
 * GLSL identifiers must start with a letter or underscore,
 * and contain only letters, digits, and underscores.
 *
 * @example
 * sanitizeGlslName('nir:B08') // returns 'nir_B08'
 * sanitizeGlslName('123abc') // returns '_123abc'
 * sanitizeGlslName('band-1') // returns 'band_1'
 */
function sanitizeGlslName(name: string): string {
  // Replace any non-alphanumeric character (except underscore) with underscore
  let sanitized = name.replace(/[^a-zA-Z0-9_]/g, '_')

  // If it starts with a digit, prefix with underscore
  if (/^[0-9]/.test(sanitized)) {
    sanitized = '_' + sanitized
  }

  return sanitized
}

/**
 * Identify the indices of spatial dimensions (lat, lon) in a Zarr array.
 *
 * Auto-detects common dimension names (lat, latitude, y, lon, longitude, x, lng).
 * Use spatialDimensions to override if your dataset uses non-standard names.
 *
 * @param dimNames - Names of the array dimensions.
 * @param spatialDimensions - Optional explicit mapping for non-standard dimension names.
 * @returns A {@link DimIndicesProps} object with lat/lon indices if found.
 */
export function identifyDimensionIndices(
  dimNames: string[],
  spatialDimensions?: SpatialDimensions
): DimIndicesProps {
  // Validate explicit overrides
  const lowerDimNames = dimNames.map((d) => d.toLowerCase())
  for (const axis of ['lat', 'lon'] as const) {
    const requested = spatialDimensions?.[axis]
    if (requested && !lowerDimNames.includes(requested.toLowerCase())) {
      throw new Error(
        `spatialDimensions.${axis} = '${requested}' does not match any store dimension. Available: [${dimNames.join(
          ', '
        )}]`
      )
    }
  }

  const aliases: Record<'lat' | 'lon', string[]> = {
    lat: [...SPATIAL_DIMENSION_ALIASES.lat],
    lon: [...SPATIAL_DIMENSION_ALIASES.lon],
  }

  // Apply explicit overrides from spatialDimensions
  if (spatialDimensions?.lat) {
    aliases.lat = [spatialDimensions.lat]
  }
  if (spatialDimensions?.lon) {
    aliases.lon = [spatialDimensions.lon]
  }

  const indices: DimIndicesProps = {}

  for (const [key, aliasList] of Object.entries(aliases)) {
    for (let i = 0; i < dimNames.length; i++) {
      const name = dimNames[i].toLowerCase()
      if (aliasList.map((a) => a.toLowerCase()).includes(name)) {
        indices[key] = {
          name: dimNames[i],
          index: i,
          array: null,
        }
        break
      }
    }
  }

  return indices
}

/**
 * Converts decoded coordinate data into a plain array: string arrays stay
 * strings, numeric values (including bigint) become numbers.
 */
export function toCoordinateValues(data: unknown): number[] | string[] {
  if (Array.isArray(data) && data.length > 0 && typeof data[0] === 'string') {
    return data as string[]
  }
  return Array.from(data as ArrayLike<number | bigint>, (v) =>
    typeof v === 'bigint' ? Number(v) : v
  )
}

/**
 * Loads the coordinate values for a specific dimension.
 *
 * Behavior:
 * - Uses cached values if available (does not reload unless the caller resets the cache).
 * - Resolves the correct multiscale level if `levelInfo` is provided.
 * - Converts Zarr buffers into plain JavaScript arrays (bigint becomes number).
 *
 * @param dimensionValues  Cache of already-loaded coordinate arrays.
 * @param levelInfo        Optional multiscale subpath.
 * @param dimIndices      Dimension index info. See {@link DimIndicesProps}.
 * @param root            Root Zarr group location.
 * @param zarrVersion     Zarr version (2 or 3).
 *
 * @returns The loaded coordinate array for the dimension.
 */
export async function loadDimensionValues(
  dimensionValues: Record<string, Float64Array | number[] | string[]>,
  levelInfo: string | null,
  dimIndices: DimIndicesProps[string],
  root: zarr.Location<Readable>,
  zarrVersion: 2 | 3 | null
): Promise<Float64Array | number[] | string[]> {
  if (dimensionValues[dimIndices.name]) return dimensionValues[dimIndices.name]
  const targetRoot = levelInfo ? root.resolve(levelInfo) : root
  const coordVar = targetRoot.resolve(dimIndices.name)
  const coordArr = await resolveOpenFunc(zarrVersion)(coordVar, {
    kind: 'array',
  })
  const coordData = await zarr.get(coordArr)
  return toCoordinateValues(coordData.data)
}

export function getBands(
  variable: string,
  selector: NormalizedSelector
): string[] {
  const bandNames = new Set<string>()

  for (const [key, value] of Object.entries(selector)) {
    const selected = value?.selected
    if (!Array.isArray(selected)) continue
    selected.forEach((v, idx) => {
      const bandValue = v as string | number
      const rawName =
        typeof bandValue === 'string' ? bandValue : `${key}_${bandValue}`
      let bandName = sanitizeGlslName(rawName)
      // Distinct band values can sanitize to the same GLSL identifier
      // (e.g. 'band-1' and 'band.1' both become 'band_1'); suffix the index
      // to keep every band addressable.
      if (bandNames.has(bandName)) {
        bandName = `${bandName}_${idx}`
      }
      bandNames.add(bandName)
    })
  }

  return bandNames.size === 0 ? [variable] : [...bandNames]
}

export function toSelectorProps(
  value: SelectorValue | SelectorSpec
): SelectorSpec {
  if (
    value &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    'selected' in value
  ) {
    const normalized = value as SelectorSpec
    return {
      selected: normalized.selected,
      type: normalized.type ?? 'value',
    }
  }

  return { selected: value as SelectorValue, type: 'value' }
}

export function normalizeSelector(selector: Selector): NormalizedSelector {
  return (
    Object.entries(selector) as [string, SelectorValue | SelectorSpec][]
  ).reduce((acc, [dimName, value]) => {
    acc[dimName] = toSelectorProps(value)
    return acc
  }, {} as NormalizedSelector)
}

/**
 * Canonical hash for a normalized selector. Sorts keys recursively so two
 * selectors with identical semantics but different key insertion order
 * produce the same hash — required for cache-hit comparisons across
 * render-side and query-side selectors.
 */
export function hashSelector(selector: NormalizedSelector): string {
  const sortKeys = (value: unknown): unknown => {
    if (Array.isArray(value) || value === null) return value
    if (typeof value !== 'object') return value
    const obj = value as Record<string, unknown>
    const sorted: Record<string, unknown> = {}
    for (const k of Object.keys(obj).sort()) {
      sorted[k] = sortKeys(obj[k])
    }
    return sorted
  }
  return JSON.stringify(sortKeys(selector))
}
