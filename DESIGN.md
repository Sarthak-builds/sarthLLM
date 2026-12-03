# Design: black and white lab console

A strictly monochrome instrument panel: black and white only for the theme itself (no tint, no accent hue).
Colour appears only inside data and status, where it carries meaning.

## Colour (OKLCH, chroma 0 for all chrome)
- Dark (default): background `0.13`, raised `0.17`, overlay `0.23`, border white at 9%, text `0.95`.
- Light: background `0.985`, raised white, text `0.2`, border `0.88`. A tuned equivalent of dark, not an inversion.
- Primary is white in dark and near-black in light. Selected state, links, focus and the primary action all use it.
- Data colour is the only colour: chart-1 follows the foreground (the main series), amber for the second series
  and warnings, green for verified, rose for failure, grey for neutral. Never colour alone: every status has a label.

## Logo
A white tile holding a 3x3 causal attention mask in green: the diagonal is each token's own position (solid),
the lower triangle is the past it can see (lighter), the upper triangle is the hidden future (outline). The
wordmark is white (dark theme) or near-black (light theme) with "LLM" in green. The logo is the one place
with a hue; the interface chrome stays black and white.

## Type
- Geist Variable for text and headings (weight 600, tracking -0.025em, balanced wrapping).
- Geist Mono only for data: numbers, file paths, config keys. Tabular figures everywhere numbers align.
- Scale: 13 / 14 / 16 body, 20 / 28 / 44 display. Body measure up to 70ch.

## Shape and depth
- Radius 8px for controls and 12px for panels. One elevation system: a 1px border, no shadow on panels.
  Overlays (menus) get a soft shadow.
- No side-bar accents, no glow, no glass, no gradients.

## Motion
One authored moment: the pipeline diagram's selected step and edges animate to the new step. Everything
else is a 150ms colour transition. `prefers-reduced-motion` removes the rest.

## Browser surfaces
Selection tinted with the foreground, thin custom scrollbars, a 2px neutral focus ring with offset, tabular
numerals in tables and charts, `color-scheme` set per theme.
