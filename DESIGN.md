# Design: dark lab console

A dark-first instrument panel. Surfaces are cool near-black, text is soft white, colour is reserved for
meaning: four phase hues and one signal accent. Everything else is neutral.

## Colour (OKLCH)
- Surface ladder (dark): background `0.15 0.012 255`, raised `0.19 0.014 255`, overlay `0.23 0.016 255`,
  border white at 9%. Light theme mirrors the ladder on a cool off-white; it is a tuned equivalent, not an inversion.
- Signal (primary): cyan `0.83 0.12 200`, used for the selected state, links, focus and the primary action.
- Phase hues, equal chroma and lightness so they read as one family: data cyan 215, training amber 80,
  evaluation green 155, serving violet 295, alert/negative rose 15. The chart tokens are these hues.
- Meaning: amber is "pay attention", rose is "this did not work", green is "verified". Never colour alone:
  every status also has a label.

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
Selection tinted with the signal hue, thin custom scrollbars, a 2px signal focus ring with offset, tabular
numerals in tables and charts, `color-scheme` set per theme.
