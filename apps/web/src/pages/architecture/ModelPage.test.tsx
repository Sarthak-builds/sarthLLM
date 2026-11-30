import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { useProject } from '@/data/useProject'
import ModelPage from './ModelPage'
import { buildStages, countParams, toModelConfig } from './model/stages'

const nav = () => within(screen.getByRole('navigation', { name: 'Model stages' }))

function renderPage(entry = '/architecture/model') {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <ModelPage />
    </MemoryRouter>,
  )
}

describe('model params', () => {
  it('computes counts that match project.json', () => {
    const { model } = useProject()
    const p = countParams(toModelConfig(model.config))
    expect(p.total).toBe(model.parameters.total)
    expect(p.tokenEmbedding).toBe(model.parameters.token_embedding)
    expect(p.attention).toBe(model.parameters.attention_per_block)
    expect(p.feedForward).toBe(model.parameters.feed_forward_per_block)
    expect(p.block).toBe(model.parameters.block)
    expect(p.untiedExtra).toBe(model.parameters.tied_savings)
  })

  it('block params equal the sum of its inner stages', () => {
    const c = toModelConfig(useProject().model.config)
    const stages = buildStages(c, countParams(c))
    const inner = stages.filter((s) => s.parent === 'block').reduce((a, s) => a + (s.params ?? 0), 0)
    expect(inner).toBe(stages.find((s) => s.id === 'block')?.params)
  })
})

describe('ModelPage', () => {
  it('has one h1 and selects a stage on click', async () => {
    renderPage()
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
    await userEvent.click(nav().getByRole('button', { name: /Token embedding/ }))
    expect(screen.getByRole('heading', { level: 2, name: 'Token embedding' })).toBeInTheDocument()
    expect(screen.getByTestId('panel-params')).toHaveTextContent('38,597,376')
  })

  it('expands the block and selects an inner stage', async () => {
    renderPage()
    const block = nav().getByRole('button', { name: /Transformer block/ })
    expect(block).toHaveAttribute('aria-expanded', 'false')
    await userEvent.click(block)
    expect(block).toHaveAttribute('aria-expanded', 'true')
    await userEvent.click(nav().getByRole('button', { name: /Feed-forward \(MLP\)/ }))
    expect(screen.getByTestId('panel-params')).toHaveTextContent('4,722,432')
  })

  it('opens a stage from the URL hash and expands its block', () => {
    renderPage('/architecture/model#attn')
    expect(screen.getByRole('heading', { level: 2, name: 'Multi-head causal attention' })).toBeInTheDocument()
    expect(nav().getByRole('button', { name: /Transformer block/ })).toHaveAttribute('aria-expanded', 'true')
  })

  it('updates shapes with the T slider', () => {
    renderPage()
    expect(screen.getByTestId('shape-head')).toHaveTextContent('(1, 128, 50257)')
    fireEvent.change(screen.getByLabelText(/T =/, { selector: 'input' }), { target: { value: '1024' } })
    expect(screen.getByTestId('shape-head')).toHaveTextContent('(1, 1024, 50257)')
  })

  it('reports the parameter cross-check and highlights causal visibility', async () => {
    renderPage()
    expect(screen.getByTestId('param-check')).toHaveTextContent('matches project.json')
    await userEvent.hover(screen.getByTestId('mask-row-1'))
    expect(within(screen.getByTestId('mask-caption')).getByText(/can see: The, cat\./)).toBeInTheDocument()
  })
})
