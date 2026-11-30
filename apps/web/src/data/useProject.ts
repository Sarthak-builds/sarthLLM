import raw from './project.json'
import type { ProjectData } from './types'

// Bundled at build time. Single access point so pages never import the JSON directly.
const project = raw as unknown as ProjectData

export function useProject(): ProjectData {
  return project
}
