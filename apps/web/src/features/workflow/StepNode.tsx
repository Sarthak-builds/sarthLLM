import { Handle, Position, type Node, type NodeProps } from '@xyflow/react'
import { memo } from 'react'
import { cn } from '@/lib/utils'
import { STATUS_LABEL, type StepStatus } from './types'

export interface StepNodeData extends Record<string, unknown> {
  index: number
  title: string
  caption: string
  status: StepStatus
  laneLabel: string
  laneColor: string
  selected: boolean
}
export type StepFlowNode = Node<StepNodeData, 'step'>

export const NODE_WIDTH = 232
export const NODE_HEIGHT = 112

const hidden = { opacity: 0, pointerEvents: 'none' } as const

function StepNodeImpl({ data }: NodeProps<StepFlowNode>) {
  return (
    <>
      <Handle id="t-left" type="target" position={Position.Left} style={hidden} isConnectable={false} />
      <Handle id="t-right" type="target" position={Position.Right} style={hidden} isConnectable={false} />
      <Handle id="t-top" type="target" position={Position.Top} style={hidden} isConnectable={false} />
      <Handle id="s-left" type="source" position={Position.Left} style={hidden} isConnectable={false} />
      <Handle id="s-right" type="source" position={Position.Right} style={hidden} isConnectable={false} />
      <Handle id="s-bottom" type="source" position={Position.Bottom} style={hidden} isConnectable={false} />
      <button
        type="button"
        aria-pressed={data.selected}
        aria-label={`Step ${data.index + 1}: ${data.title}. ${data.laneLabel}. ${STATUS_LABEL[data.status]}.`}
        style={{
          width: NODE_WIDTH,
          height: NODE_HEIGHT,
          borderColor: data.selected ? undefined : `color-mix(in oklch, ${data.laneColor} 45%, var(--border))`,
        }}
        className={cn(
          'flex flex-col gap-1 rounded-xl border bg-card p-3 text-left text-card-foreground',
          'outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring',
          data.selected && 'border-primary bg-accent ring-1 ring-primary',
        )}
      >
        <span className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="size-2 shrink-0 rounded-full" style={{ background: data.laneColor }} aria-hidden="true" />
          <span className="truncate">{data.laneLabel}</span>
          <span
            className={cn(
              'ml-auto shrink-0 rounded-md border px-1.5 py-px text-[11px] leading-4',
              data.status === 'partial' && 'border-dashed',
              data.status === 'planned' && 'border-dotted',
            )}
          >
            {STATUS_LABEL[data.status]}
          </span>
        </span>
        <span className="text-sm leading-tight font-semibold"><span className="mr-1.5 font-mono text-xs font-normal text-muted-foreground tabular-nums">{String(data.index + 1).padStart(2, '0')}</span>{data.title}</span>
        <span className="line-clamp-2 text-[13px] leading-snug text-muted-foreground">{data.caption}</span>
      </button>
    </>
  )
}

export const StepNode = memo(StepNodeImpl)
