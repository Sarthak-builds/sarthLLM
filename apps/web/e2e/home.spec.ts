import { expect, test } from '@playwright/test'

for (const [name, width, height] of [
  ['desktop', 1280, 900],
  ['mobile', 390, 844],
] as const) {
  test(`home overview ${name}`, async ({ page }) => {
    await page.setViewportSize({ width, height })
    await page.goto('/')
    await expect(page.getByRole('heading', { level: 1, name: 'SarthLLM' })).toBeVisible()
    await expect(page.getByTestId('stat-card')).toHaveCount(5)
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)
    expect(overflow).toBe(false)
    await page.screenshot({ path: `e2e/__screenshots__/home/${name}.png`, fullPage: true })
  })
}

test('section card navigates to training', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('main').getByRole('link', { name: /^Training/ }).click()
  await expect(page).toHaveURL(/\/training$/)
})
