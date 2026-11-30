import { expect, test } from '@playwright/test'

const routes = [
  '/',
  '/architecture',
  '/architecture/model',
  '/data',
  '/training',
  '/evaluation',
  '/playground',
]

for (const route of routes) {
  test(`route ${route} renders a heading`, async ({ page }) => {
    await page.goto(route)
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  })
}
