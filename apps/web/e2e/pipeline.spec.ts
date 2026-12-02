import { expect, test } from '@playwright/test'

const SHOTS = 'e2e/__screenshots__/pipeline'
const panelTitle = (page: import('@playwright/test').Page) =>
  page.getByTestId('explanation-panel').getByRole('heading', { level: 2 })

test('clicking every node updates the explanation panel and the URL hash', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 })
  await page.goto('/architecture')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  const nodes = page.locator('.react-flow__node button')
  await expect(nodes).toHaveCount(13)

  const seen = new Set<string>()
  for (let i = 0; i < 13; i++) {
    await nodes.nth(i).click()
    await expect(page.getByTestId('explanation-panel')).toContainText(`Step ${i + 1} of 13`)
    seen.add((await panelTitle(page).textContent()) ?? '')
    await expect(nodes.nth(i)).toHaveAttribute('aria-pressed', 'true')
    expect(page.url()).toMatch(/#step-[a-z-]+$/)
  }
  expect(seen.size).toBe(13)
  await page.screenshot({ path: `${SHOTS}/desktop-1280.png`, fullPage: true })
})

test('prev/next buttons and arrow keys step through the pipeline', async ({ page }) => {
  await page.goto('/architecture#step-tokenize')
  await expect(panelTitle(page)).toHaveText('Tokenize')
  await page.getByRole('button', { name: /next/i }).click()
  await expect(panelTitle(page)).toHaveText('Shard to .bin')
  await page.getByRole('button', { name: /previous/i }).click()
  await expect(panelTitle(page)).toHaveText('Tokenize')

  // keyboard: focus a node, Enter selects, arrows move
  const node = page.getByRole('button', { name: /^Step 7:/ })
  await node.focus()
  await page.keyboard.press('Enter')
  await expect(panelTitle(page)).toHaveText('GPT-2 small model')
  await page.keyboard.press('ArrowRight')
  await expect(panelTitle(page)).toHaveText('Pretrain loop')
  await page.keyboard.press('ArrowLeft')
  await page.keyboard.press('ArrowLeft')
  await expect(panelTitle(page)).toHaveText('Train / test split')
})

test('hash deep link selects the step; reduce-motion toggle works', async ({ page }) => {
  await page.goto('/architecture#step-sft-train')
  await expect(panelTitle(page)).toHaveText('SFT fine-tune')
  await expect(page.getByTestId('explanation-panel')).toContainText(/Kaggle|smoke/)
  const toggle = page.getByRole('button', { name: /reduce motion/i })
  await toggle.click()
  await expect(toggle).toHaveAttribute('aria-pressed', 'true')
})

test('mobile 390px has no horizontal scroll', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/architecture#step-pretrain')
  await expect(panelTitle(page)).toHaveText('Pretrain loop')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(0)
  await page.screenshot({ path: `${SHOTS}/mobile-390.png`, fullPage: true })
})
