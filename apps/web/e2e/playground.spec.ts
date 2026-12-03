import { expect, test, type Page } from '@playwright/test'

const shots = 'e2e/__screenshots__/playground'

async function mockApi(page: Page, options: { online?: boolean; delay?: number } = {}) {
  const { online = true, delay = 0 } = options
  const requests: Record<string, unknown>[] = []
  await page.route('**/api/health', (route) =>
    online
      ? route.fulfill({ json: { ok: true, loaded: [], local_weights: { pretrain: true, sft: true } } })
      : route.fulfill({ status: 404, contentType: 'text/html', body: '<html></html>' }),
  )
  await page.route('**/api/generate', async (route) => {
    const body = route.request().postDataJSON()
    requests.push(body)
    if (delay) await new Promise((resolve) => setTimeout(resolve, delay))
    if (body.prompt === 'boom') return route.fulfill({ status: 400, json: { error: 'prompt is empty' } })
    await route.fulfill({
      json: {
        mode: body.mode,
        completion: body.mode === 'sft' ? 'The weather in Paris is mild.' : ' the city of light.',
        new_tokens: 7,
        seconds: 0.35,
        tokens_per_sec: 20,
        device: 'cpu',
        step: 1200,
      },
    })
  })
  return requests
}

test('offline state explains how to start the server', async ({ page }) => {
  await mockApi(page, { online: false })
  await page.goto('/playground')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Playground')
  await expect(page.getByText(/nothing to connect to right now/)).toBeVisible()
  await expect(page.getByText('uv run python scripts/serve_frontend.py')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Generate' })).toBeDisabled()
  await page.screenshot({ path: `${shots}/offline.png`, fullPage: true })
})

test('base completion generates with stats and copy', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']).catch(() => {})
  const requests = await mockApi(page)
  await page.goto('/playground')
  await page.getByRole('button', { name: 'Generate' }).click()
  await expect(page.getByText('the city of light.')).toBeVisible()
  await expect(page.getByText('20.0 tok/s')).toBeVisible()
  await expect(page.getByText('cpu', { exact: true })).toBeVisible()
  expect(requests[0]).toMatchObject({ mode: 'pretrain', max_new_tokens: 24, top_k: 50, temperature: 0.8 })
  await page.getByRole('button', { name: 'Copy' }).click()
  await expect(page.getByRole('button', { name: 'Copied' })).toBeVisible()
  await page.screenshot({ path: `${shots}/base.png`, fullPage: true })
})

test('editor mode sends task and input', async ({ page }) => {
  const requests = await mockApi(page)
  await page.goto('/playground')
  await page.getByRole('tab', { name: 'Editor (SFT)' }).click()
  await page.getByRole('button', { name: 'typos', exact: true }).last().click()
  await page.getByRole('button', { name: 'Generate' }).click()
  await expect(page.getByText('The weather in Paris is mild.')).toBeVisible()
  expect(requests[0]).toMatchObject({ mode: 'sft', task: 'typos' })
  expect(String(requests[0].input)).toContain('qucik')
  await page.screenshot({ path: `${shots}/editor.png`, fullPage: true })
})

test('sliders are labelled and change the request', async ({ page }) => {
  const requests = await mockApi(page)
  await page.goto('/playground')
  const temperature = page.getByRole('slider', { name: 'Temperature' })
  await temperature.focus()
  await page.keyboard.press('End')
  await page.getByRole('button', { name: 'Generate' }).click()
  await expect(page.getByText('the city of light.')).toBeVisible()
  expect(requests[0].temperature).toBe(1.5)
})

test('stop aborts a slow request', async ({ page }) => {
  await mockApi(page, { delay: 3000 })
  await page.goto('/playground')
  await page.getByRole('button', { name: 'Generate' }).click()
  await expect(page.getByRole('button', { name: 'Generating…' })).toBeDisabled()
  await page.getByRole('button', { name: 'Stop' }).click()
  await expect(page.getByRole('button', { name: 'Generate' })).toBeEnabled()
  await expect(page.getByText('The generated text appears here.')).toBeVisible()
})

test('server errors are shown', async ({ page }) => {
  await mockApi(page)
  await page.goto('/playground')
  await page.getByLabel('Prompt', { exact: true }).fill('boom')
  await page.getByRole('button', { name: 'Generate' }).click()
  await expect(page.getByText('prompt is empty')).toBeVisible()
})

test('mobile layout has no horizontal scroll', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await mockApi(page)
  await page.goto('/playground')
  await page.getByRole('button', { name: 'Generate' }).click()
  await expect(page.getByText('the city of light.')).toBeVisible()
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  )
  expect(overflow).toBeLessThanOrEqual(0)
  await page.screenshot({ path: `${shots}/mobile.png`, fullPage: true })
})
