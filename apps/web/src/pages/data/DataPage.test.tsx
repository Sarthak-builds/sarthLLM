import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import DataPage from './DataPage'
import { diffTarget, shardUsage } from './lib'

describe('shardUsage', () => {
  it('fills shards in order until the budget runs out', () => {
    const u = shardUsage([{ file: 'a', tokens: 10 }, { file: 'b', tokens: 10 }, { file: 'c', tokens: 10 }], 15)
    expect(u.map((s) => s.state)).toEqual(['full', 'partial', 'unused'])
    expect(u[1].used).toBe(5)
  })
})

describe('diffTarget', () => {
  it('flags only changed words', () => {
    const d = diffTarget('nede water', 'need water')
    expect(d.filter((p) => p.changed).map((p) => p.text)).toEqual(['need'])
  })
})

describe('DataPage', () => {
  it('renders pretraining then SFT tab', async () => {
    render(<DataPage />)
    expect(screen.getAllByRole('heading', { level: 1 })).toHaveLength(1)
    expect(screen.getByText('972,003')).toBeInTheDocument()
    expect(screen.getByText(/read by run 2/)).toBeInTheDocument()
    expect(screen.getByText(/trained on in total/)).toBeInTheDocument()
    expect(screen.getByText('shard_000.bin', { selector: 'td' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('tab', { name: 'SFT data' }))
    expect(await screen.findByText('Prompt template')).toBeInTheDocument()
    expect(screen.getByText(/smoke-test sized|match the config targets/)).toBeInTheDocument()
  })
})
