import { expect, test } from '@playwright/test'

const shots = 'e2e/__screenshots__/data'
const sizes = [
  { name: 'desktop', width: 1280, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
]

for (const s of sizes) {
  test(`data page at ${s.name}`, async ({ page }) => {
    await page.setViewportSize({ width: s.width, height: s.height })
    await page.goto('/data')
    await expect(page.getByRole('heading', { level: 1, name: 'Data' })).toBeVisible()
    await expect(page.getByText('972,003')).toBeVisible()
    await page.screenshot({ path: `${shots}/pretraining-${s.name}.png`, fullPage: true })
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)

    await page.getByRole('tab', { name: 'SFT data' }).click()
    await expect(page.getByText('Prompt template')).toBeVisible()
    await page.screenshot({ path: `${shots}/sft-${s.name}.png`, fullPage: true })
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  })
}
