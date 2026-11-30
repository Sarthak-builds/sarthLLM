import { expect, test } from '@playwright/test'

const SHOTS = 'e2e/__screenshots__/model'

test('model page: stages, block expansion, shape stepper, mask', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 })
  await page.goto('/architecture/model')
  await expect(page.getByRole('heading', { level: 1, name: 'Model architecture' })).toBeVisible()

  const stageNames = ['Input token ids', 'Token embedding', 'Position embedding', 'Add . dropout', 'Final LayerNorm', 'Output head', 'Softmax']
  for (const name of stageNames) {
    await page.getByRole('navigation', { name: 'Model stages' }).getByRole('button', { name: new RegExp(name) }).click()
    await expect(page.getByRole('heading', { level: 2, name: new RegExp(name) })).toBeVisible()
  }

  const block = page.getByRole('button', { name: /Transformer block/ })
  await block.click()
  await expect(block).toHaveAttribute('aria-expanded', 'true')
  for (const name of ['LayerNorm 1', 'Multi-head causal attention', 'Residual add 1', 'LayerNorm 2', 'Feed-forward', 'Residual add 2']) {
    await page.getByRole('navigation', { name: 'Model stages' }).getByRole('button', { name: new RegExp(name) }).click()
    await expect(page.getByRole('heading', { level: 2, name: new RegExp(name) })).toBeVisible()
  }
  await expect(page).toHaveURL(/#res2$/)

  await page.getByRole('navigation', { name: 'Model stages' }).getByRole('button', { name: /Multi-head causal attention/ }).focus()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/#attn$/)
  await page.screenshot({ path: `${SHOTS}/desktop-top.png`, fullPage: false })

  await page.getByLabel(/T =/).fill('1024')
  await expect(page.getByTestId('shape-head')).toHaveText('(1, 1024, 50257)')

  await page.getByTestId('mask-row-2').hover()
  await expect(page.getByTestId('mask-caption')).toContainText('can see: The, cat, sat')
  await expect(page.getByTestId('param-check')).toHaveText('matches project.json')
  await page.screenshot({ path: `${SHOTS}/desktop-full.png`, fullPage: true })
})

test('model page: mobile has no horizontal scroll', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/architecture/model#block')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(0)
  await page.screenshot({ path: `${SHOTS}/mobile-full.png`, fullPage: true })
})
