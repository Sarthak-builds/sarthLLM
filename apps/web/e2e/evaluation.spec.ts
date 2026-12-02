import { expect, test } from '@playwright/test'

const shots = 'e2e/__screenshots__/evaluation'

for (const [name, width, height] of [['desktop', 1280, 900], ['mobile', 390, 844]] as const) {
  test(`evaluation page ${name}`, async ({ page }) => {
    await page.setViewportSize({ width, height })
    await page.goto('/evaluation')
    await expect(page.getByRole('heading', { level: 1, name: 'Evaluation' })).toBeVisible()
    await expect(page.getByText('3.891')).toBeVisible()
    await page.screenshot({ path: `${shots}/${name}-base.png`, fullPage: true })

    await page.getByRole('tab', { name: 'SFT editor' }).click()
    await expect(page.getByText(/Small-sample evaluation|Smoke evaluation only/)).toBeVisible()
    await page.screenshot({ path: `${shots}/${name}-sft.png`, fullPage: true })

    await page.getByRole('tab', { name: 'Samples' }).click()
    await page.getByRole('button', { name: /Photosynthesis/ }).click()
    await expect(page.getByText('Greedy', { exact: true })).toBeVisible()
    await page.screenshot({ path: `${shots}/${name}-samples.png`, fullPage: true })

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)
    expect(overflow).toBe(false)
  })
}
