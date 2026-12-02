import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { expect, it } from 'vitest'
import HomePage from './HomePage'

it('renders hero, stats, status and links', () => {
  render(<MemoryRouter><HomePage /></MemoryRouter>)
  expect(screen.getByRole('heading', { level: 1, name: 'SarthLLM' })).toBeTruthy()
  expect(screen.getAllByTestId('stat-card')).toHaveLength(5)
  expect(screen.getByText('124,439,808')).toBeTruthy()
  expect(screen.getAllByText('Pending').length).toBeGreaterThan(0)
  expect(screen.getByText('Smoke-tested')).toBeTruthy()
  expect(screen.getByRole('link', { name: /^Architecture/ }).getAttribute('href')).toBe('/architecture')
  expect(screen.getByRole('link', { name: /GitHub repository/ })).toBeTruthy()
})
