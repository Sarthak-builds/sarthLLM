import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { vi } from 'vitest'
import { useProject } from '@/data/useProject'
import { fmtInt } from '@/lib/format'
import { layoutSteps } from '@/features/workflow'
import { LANES, buildSteps } from './steps'

// React Flow needs real layout (ResizeObserver, sizes); the diagram is covered by the Playwright spec.
vi.mock('@/features/workflow/WorkflowDiagram', async () => {
  const actual = await vi.importActual<typeof import('@/features/workflow/WorkflowDiagram')>(
    '@/features/workflow/WorkflowDiagram',
  )
  return {
    ...actual,
    WorkflowDiagram: ({ steps, onSelect }: { steps: { id: string; title: string }[]; onSelect: (id: string) => void }) => (
      <div>
        {steps.map((s) => (
          <button key={s.id} onClick={() => onSelect(s.id)}>
            node-{s.id}
          </button>
        ))}
      </div>
    ),
  }
})

import PipelinePage from '../PipelinePage'

describe('buildSteps', () => {
  const project = useProject()
  const steps = buildSteps(project)

  it('has the 13 pipeline steps with unique ids in valid lanes', () => {
    expect(steps).toHaveLength(13)
    expect(new Set(steps.map((s) => s.id)).size).toBe(13)
    for (const s of steps) expect(LANES[s.lane]).toBeDefined()
  })

  it('takes numbers from project data', () => {
    const shard = steps.find((s) => s.id === 'shard')!
    expect(shard.explanation.numbers.map((n) => n.value)).toContain(fmtInt(project.data.total_tokens_built))
    const model = steps.find((s) => s.id === 'model')!
    expect(model.explanation.numbers[0].value).toBe(fmtInt(project.model.parameter_total))
  })

  it('never renders NaN or undefined from missing data', () => {
    expect(JSON.stringify(steps)).not.toMatch(/NaN|undefined/)
  })

  it('marks SFT fine-tuning done only when a full run is recorded', () => {
    const expected = project.sft.run?.is_full ? 'done' : 'partial'
    expect(steps.find((s) => s.id === 'sft-train')!.status).toBe(expected)
  })
})

describe('layoutSteps', () => {
  it('snakes so consecutive steps are neighbours', () => {
    const p = layoutSteps(8, 4)
    expect(p[3].x).toBe(p[4].x)
    expect(p[3].y).toBeLessThan(p[4].y)
    expect(p[7].x).toBe(p[0].x)
  })
})

describe('PipelinePage', () => {
  beforeEach(() => window.history.replaceState(null, '', '/architecture'))

  it('updates the explanation on select, next/prev and arrow keys', () => {
    render(
      <MemoryRouter>
        <PipelinePage />
      </MemoryRouter>,
    )
    expect(screen.getByRole('heading', { level: 1 })).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('Download raw data')
    fireEvent.click(screen.getByText('node-shard'))
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('Shard to .bin')
    expect(window.location.hash).toBe('#step-shard')
    fireEvent.click(screen.getByRole('button', { name: /next/i }))
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('Publish to HF Hub')
    fireEvent.click(screen.getByRole('button', { name: /previous/i }))
    fireEvent.keyDown(screen.getByText('node-shard'), { key: 'ArrowLeft' })
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('Tokenize')
  })

  it('restores the step from the URL hash', () => {
    window.history.replaceState(null, '', '/architecture#step-serve')
    render(
      <MemoryRouter>
        <PipelinePage />
      </MemoryRouter>,
    )
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('Serve + playground')
  })
})
