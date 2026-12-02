import {
  Background,
  Controls,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { useEffect, useMemo, useState } from 'react'
import './workflow.css'
import { NODE_HEIGHT, NODE_WIDTH, StepNode, type StepFlowNode } from './StepNode'
import type { LaneDef, WorkflowStep } from './types'

const nodeTypes = { step: StepNode }
const GAP_X = 64
const GAP_Y = 56
const NARROW_QUERY = '(max-width: 639px)'

function useColumns() {
  const [narrow, setNarrow] = useState(
    () => typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia(NARROW_QUERY).matches,
  )
  useEffect(() => {
    if (typeof window.matchMedia !== 'function') return
    const mq = window.matchMedia(NARROW_QUERY)
    const onChange = () => setNarrow(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  return narrow ? 2 : 3
}

/** Serpentine grid: odd rows run right-to-left so consecutive steps are always neighbours. */
export function layoutSteps(count: number, columns: number) {
  return Array.from({ length: count }, (_, i) => {
    const row = Math.floor(i / columns)
    const col = i % columns
    const x = (row % 2 === 0 ? col : columns - 1 - col) * (NODE_WIDTH + GAP_X)
    return { x, y: row * (NODE_HEIGHT + GAP_Y), row }
  })
}

function buildGraph(
  steps: WorkflowStep[],
  lanes: Record<string, LaneDef>,
  selectedId: string,
  columns: number,
  animate: boolean,
) {
  const pos = layoutSteps(steps.length, columns)
  const selectedIndex = steps.findIndex((s) => s.id === selectedId)
  const nodes: StepFlowNode[] = steps.map((s, i) => ({
    id: s.id,
    type: 'step',
    position: { x: pos[i].x, y: pos[i].y },
    width: NODE_WIDTH,
    height: NODE_HEIGHT,
    draggable: false,
    connectable: false,
    focusable: false,
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
    data: {
      index: i,
      title: s.title,
      caption: s.caption,
      status: s.status,
      laneLabel: lanes[s.lane]?.label ?? s.lane,
      laneColor: lanes[s.lane]?.color ?? 'var(--muted-foreground)',
      selected: s.id === selectedId,
    },
  }))
  const edges: Edge[] = steps.slice(1).map((s, i) => {
    const a = pos[i]
    const b = pos[i + 1]
    const down = b.row > a.row
    const rtl = b.x < a.x
    const touchesSelected = i === selectedIndex - 1 || i === selectedIndex
    const traveled = i < selectedIndex - 1
    return {
      id: `${steps[i].id}->${s.id}`,
      source: steps[i].id,
      target: s.id,
      sourceHandle: down ? 's-bottom' : rtl ? 's-left' : 's-right',
      targetHandle: down ? 't-top' : rtl ? 't-right' : 't-left',
      type: 'smoothstep',
      animated: animate && touchesSelected,
      className: touchesSelected ? 'workflow-edge-active' : traveled ? 'workflow-edge-done' : undefined,
      focusable: false,
      markerEnd: { type: 'arrowclosed' as const },
    }
  })
  return { nodes, edges }
}

interface Props {
  steps: WorkflowStep[]
  lanes: Record<string, LaneDef>
  selectedId: string
  onSelect: (id: string) => void
  reducedMotion: boolean
  label: string
}

function Inner({ steps, lanes, selectedId, onSelect, reducedMotion, label }: Props) {
  const columns = useColumns()
  const { nodes, edges } = useMemo(
    () => buildGraph(steps, lanes, selectedId, columns, !reducedMotion),
    [steps, lanes, selectedId, columns, reducedMotion],
  )
  const { fitView } = useReactFlow()
  useEffect(() => {
    const id = requestAnimationFrame(() => fitView({ padding: 0.12, duration: 0 }))
    return () => cancelAnimationFrame(id)
  }, [columns, fitView])

  return (
    <ReactFlow
      className="workflow-flow"
      aria-label={label}
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      onNodeClick={(_, node) => onSelect(node.id)}
      fitView
      fitViewOptions={{ padding: 0.12 }}
      nodesDraggable={false}
      nodesConnectable={false}
      nodesFocusable={false}
      edgesFocusable={false}
      elementsSelectable={false}
      zoomOnScroll={false}
      preventScrolling={false}
      minZoom={0.3}
      maxZoom={1.5}
      proOptions={{ hideAttribution: true }}
    >
      <Background gap={20} />
      <Controls showInteractive={false} position="bottom-right" />
    </ReactFlow>
  )
}

export function WorkflowDiagram(props: Props) {
  return (
    <ReactFlowProvider>
      <Inner {...props} />
    </ReactFlowProvider>
  )
}
