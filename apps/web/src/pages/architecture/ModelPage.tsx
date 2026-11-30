import { useCallback, useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { PageHeader } from '@/components/layout/PageHeader'
import { useProject } from '@/data/useProject'
import { CausalMask } from './model/CausalMask'
import { Diagram } from './model/Diagram'
import { ParamBreakdown } from './model/ParamBreakdown'
import { ShapeStepper } from './model/ShapeStepper'
import { StagePanel } from './model/StagePanel'
import { buildStages, countParams, toModelConfig, type StageId } from './model/stages'

export default function ModelPage() {
  const { model } = useProject()
  const cfg = useMemo(() => toModelConfig(model.config), [model.config])
  const params = useMemo(() => countParams(cfg), [cfg])
  const stages = useMemo(() => buildStages(cfg, params), [cfg, params])

  const { hash } = useLocation()
  const navigate = useNavigate()
  const selected = stages.find((s) => s.id === hash.slice(1)) ?? stages[0]
  const [expanded, setExpanded] = useState(selected.parent === 'block')
  const blockOpen = expanded || selected.parent === 'block'
  const [t, setT] = useState(128)

  const select = useCallback(
    (id: StageId) => {
      if (id === 'block') setExpanded(!blockOpen)
      else if (stages.find((s) => s.id === id)?.parent) setExpanded(true)
      navigate({ hash: id }, { replace: true, preventScrollReset: true })
      if (window.matchMedia?.('(max-width: 1023px)').matches) {
        document.getElementById('stage-panel')?.scrollIntoView?.({ block: 'start', behavior: 'smooth' })
      }
    },
    [navigate, blockOpen, stages],
  )

  return (
    <div className="flex flex-col gap-8">
      <PageHeader
        title="Model architecture"
        description={`The GPT-2 style transformer we trained: ${params.total.toLocaleString('en-US')} parameters. Click any stage to see what it does and why.`}
      />
      <div className="grid gap-6 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
        <Diagram stages={stages} selected={selected.id} blockOpen={blockOpen} onSelect={select} />
        <StagePanel stage={selected} t={t} />
      </div>
      <ShapeStepper stages={stages} t={t} max={cfg.ctx} onT={setT} selected={selected.id} onSelect={select} />
      <div className="grid gap-6 lg:grid-cols-2">
        <ParamBreakdown c={cfg} p={params} reported={model.parameters.total} />
        <CausalMask />
      </div>
    </div>
  )
}
