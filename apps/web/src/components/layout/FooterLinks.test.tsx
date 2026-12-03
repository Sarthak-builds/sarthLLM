import { render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import { FooterLinks } from './ExternalLinks'

it('lists the maintainer profiles under "Built by"', () => {
  render(<FooterLinks />)
  expect(screen.getByRole('heading', { name: 'Built by' })).toBeInTheDocument()
  expect(screen.getByRole('link', { name: /Portfolio/ })).toHaveAttribute('href', 'https://sarthakbuilds.in')
  expect(screen.getByRole('link', { name: /^GitHub$/ })).toHaveAttribute('href', 'https://github.com/Sarthak-builds')
  expect(screen.getByRole('link', { name: /Twitter/ })).toHaveAttribute('href', 'https://x.com/sarthakhq')
})
