export type StepStatus = 'done' | 'partial' | 'planned'

export interface StepExplanation {
  what: string
  why: string
  numbers: { label: string; value: string }[]
  files: string[]
  configKeys: string[]
  tradeoff: string
}

export interface WorkflowStep {
  id: string
  title: string
  caption: string
  lane: string
  status: StepStatus
  explanation: StepExplanation
}

export interface LaneDef {
  id: string
  label: string
  /** CSS color (a shadcn token such as var(--chart-2)) */
  color: string
}

export const STATUS_LABEL: Record<StepStatus, string> = {
  done: 'Done',
  partial: 'Partial',
  planned: 'Planned',
}
