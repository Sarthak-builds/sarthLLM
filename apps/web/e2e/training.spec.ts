import { expect, test } from '@playwright/test'

test.use({ actionTimeout: 15_000 })
expect.configure({ timeout: 15_000 })
const shots = 'e2e/__screenshots__/training'

test.describe('training page', () => {
  test('pretraining charts render and tooltip shows on hover', async ({ page }) => {
    await page.goto('/training')
    await expect(page.getByRole('heading', { level: 1, name: 'Training' })).toBeVisible()
    const loss = page.getByTestId('chart-loss')
    await expect(loss.locator('svg path.recharts-line-curve').first()).toBeVisible()
    await expect(page.getByTestId('chart-lr').locator('svg path.recharts-line-curve').first()).toBeVisible()
    await loss.scrollIntoViewIfNeeded()
    const box = await loss.locator('.recharts-wrapper').boundingBox()
    await page.mouse.move(box!.x + box!.width / 3, box!.y + box!.height / 2)
    await page.mouse.move(box!.x + box!.width / 2, box!.y + box!.height / 2, { steps: 8 })
    await expect(loss).toContainText(/Optimizer step \d+/)
    await expect(loss).toContainText('Train loss')
  })

  test('log scale toggle and config disclosure', async ({ page }) => {
    await page.goto('/training')
    const toggle = page.getByRole('button', { name: 'Linear scale' })
    await toggle.click()
    await expect(page.getByRole('button', { name: 'Log scale' })).toHaveAttribute('aria-pressed', 'true')
    await page.getByRole('button', { name: 'Show configuration' }).click()
    await expect(page.getByRole('cell', { name: 'peak_lr' })).toBeVisible()
  })

  test('SFT tab shows the run banner and chart', async ({ page }) => {
    await page.goto('/training')
    await page.getByRole('tab', { name: /Instruction tuning/ }).click()
    await expect(page.getByRole('status')).toContainText(/Completed on Kaggle|smoke run/)
    await expect(page.getByTestId('chart-sft').locator('svg').first()).toBeVisible()
    await expect(page.getByRole('cell', { name: 'batch_size' })).toBeVisible()
  })

  for (const [name, width, height] of [['desktop', 1280, 900], ['mobile', 390, 844]] as const) {
    test(`screenshots and no horizontal scroll at ${name}`, async ({ page }) => {
      await page.setViewportSize({ width, height })
      await page.goto('/training')
      await expect(page.getByTestId('chart-loss').locator('svg path.recharts-line-curve').first()).toBeVisible()
      await page.getByRole('button', { name: 'Show configuration' }).click()
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
      expect(overflow).toBeLessThanOrEqual(0)
      await page.screenshot({ path: `${shots}/pretraining-${name}.png`, fullPage: true })
      await page.getByRole('tab', { name: /Instruction tuning/ }).click()
      await expect(page.getByTestId('chart-sft').locator('svg').first()).toBeVisible()
      await page.screenshot({ path: `${shots}/sft-${name}.png`, fullPage: true })
    })
  }
})
