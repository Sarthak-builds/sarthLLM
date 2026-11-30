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

export const NODE_WIDTH = 210
export const NODE_HEIGHT = 96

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
        style={{ borderLeftColor: data.laneColor, width: NODE_WIDTH, height: NODE_HEIGHT }}
        className={cn(
          'flex flex-col gap-1 rounded-lg border border-l-[6px] bg-card p-2.5 text-left text-card-foreground shadow-xs',
          'outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring',
          data.selected && 'border-primary ring-2 ring-primary',
        )}
      >
        <span className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="font-mono font-semibold text-foreground">{data.index + 1}</span>
          <span className="truncate">{data.laneLabel}</span>
          <span
            className={cn(
              'ml-auto shrink-0 rounded-full border px-1.5 py-px text-[10px] leading-4',
              data.status === 'partial' && 'border-dashed',
              data.status === 'planned' && 'border-dotted',
            )}
          >
            {STATUS_LABEL[data.status]}
          </span>
        </span>
        <span className="text-sm leading-tight font-semibold">{data.title}</span>
        <span className="line-clamp-2 text-xs leading-snug text-muted-foreground">{data.caption}</span>
      </button>
    </>
  )
}

export const StepNode = memo(StepNodeImpl)
