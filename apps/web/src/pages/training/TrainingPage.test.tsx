import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import TrainingPage from './TrainingPage'

describe('TrainingPage', () => {
  it('has a tab for each pretraining run and for SFT', () => {
    render(<TrainingPage />)
    expect(screen.getByRole('tab', { name: 'Pretraining (run 1)' })).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'Continued pretraining (run 2)' })).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'Instruction tuning (SFT)' })).toBeInTheDocument()
  })

  it('shows run 2 against the same held-out text as run 1', async () => {
    render(<TrainingPage />)
    await userEvent.click(screen.getByRole('tab', { name: 'Continued pretraining (run 2)' }))
    expect(await screen.findByText(/after run 1, same held-out text/)).toBeInTheDocument()
    expect(screen.getByText(/with run 1/)).toBeInTheDocument()
  })
})
