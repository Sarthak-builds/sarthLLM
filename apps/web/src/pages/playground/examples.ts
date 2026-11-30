import type { ProjectData } from '@/data/types'
import type { Task } from './api'

export const TASKS: Task[] = ['punctuation', 'typos', 'spacing', 'combined', 'identity']

// Corrupted sample inputs per task; the SFT model is asked to restore the clean text.
export const EDITOR_EXAMPLES: Record<Task, string> = {
  punctuation: 'the museum opens at nine on weekdays however it closes early on sundays',
  typos: 'The qucik brown fox jmups over the lazy dgo near the rvier.',
  spacing: 'The commit tee will meet on Thurs day to dis cuss the bud get  for next year.',
  combined: 'teh  weather in paris is mild  in spring but evenings can be coool',
  identity: 'The library is open every day from nine in the morning until six in the evening.',
}

/** Instruction wording the server uses for a task (mirrors the SFT build config, first variant). */
export function instructionFor(project: ProjectData, task: Task): string {
  const instructions = project.sft.config.instructions as Record<string, string[]> | undefined
  // identity examples reuse the "combined" wording at build time
  return instructions?.[task === 'identity' ? 'combined' : task]?.[0] ?? ''
}

export function taskDescription(project: ProjectData, task: Task): string {
  return project.sft.tasks.find((entry) => entry.task === task)?.input ?? ''
}

export function basePrompts(project: ProjectData): string[] {
  return project.samples.samples.map((sample) => sample.prompt)
}
