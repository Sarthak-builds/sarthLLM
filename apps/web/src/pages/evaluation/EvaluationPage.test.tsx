import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { BaseTab } from './BaseTab'
import EvaluationPage from './EvaluationPage'
import { SamplesTab } from './SamplesTab'

describe('EvaluationPage', () => {
  it('shows one h1 and base metrics', () => {
    render(<EvaluationPage />)
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
    expect(screen.getAllByText('3.628').length).toBeGreaterThan(0)
    expect(screen.getAllByText('37.6').length).toBeGreaterThan(0)
  })

  it('compares run 1 with run 2 on the same held-out text', () => {
    render(<EvaluationPage />)
    expect(screen.getByText('Run 1 against run 2')).toBeInTheDocument()
    expect(screen.getByText('3.891')).toBeInTheDocument()
  })

  it('switches to SFT tab and shows the evaluation banner', async () => {
    render(<EvaluationPage />)
    await userEvent.click(screen.getByRole('tab', { name: 'SFT editor' }))
    expect(await screen.findByText(/Smoke evaluation only|Small-sample evaluation/)).toBeInTheDocument()
  })

  it('handles empty data', () => {
    render(<BaseTab evaluation={undefined} />)
    expect(screen.getByText(/No base-model evaluation/)).toBeInTheDocument()
    render(<SamplesTab samples={undefined} />)
    expect(screen.getByText(/No generation samples/)).toBeInTheDocument()
  })

  it('selects samples', async () => {
    render(
      <SamplesTab
        samples={{
          weights: '',
          temperature: 0.8,
          top_k: 50,
          seed: 1,
          samples: [
            { prompt: 'A', greedy: 'ga', sampled: 'sa' },
            { prompt: 'B', greedy: 'gb', sampled: 'sb' },
          ],
        }}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: 'B' }))
    expect(screen.getByText('gb')).toBeInTheDocument()
  })
})
