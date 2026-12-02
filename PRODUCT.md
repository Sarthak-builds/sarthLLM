# Product

## What it is
SarthLLM is a 124M-parameter GPT-2-style language model built from scratch in PyTorch (pretrained on
FineWeb-Edu on a free Kaggle T4, plus a text-cleanup "Editor" fine-tune). The website is its
dashboard: an explanation of how the whole thing was built and an honest report of the results.

## Audience
Both equally:
- **Interviewers and recruiters** who land on the Overview and decide in seconds whether this is a
  serious, honest engineering project.
- **Learners** studying how an LLM is built end to end, who need diagrams and numbers they can read.

## Mode
Operate/Read for Pipeline, Model, Data, Training, Evaluation and Playground (scanability, precision,
comprehension). Overview is Persuade-leaning: the first screen has to state what the project is and
what it proved.

## Tone
Precise, calm, candid. A lab instrument, not a marketing page. The project is proud of what works
(a real model trained from scratch) and plain about what does not (the Editor is worse than copying
the input). Failure is shown as a finding, never hidden and never dramatised.

## Anti-goals
- No hype, no "AI" gloss, no fake demos. The hosted site is static; say so.
- No decoration that is not data or structure (no gradient text, glass, glow, stripes, emoji).
- No identical card grids as page structure.
- Do not change factual numbers or claims; they come from `project.json`.

## Truth that must stay visible
Parameters 124,439,808; test loss 3.85 (ppl ~49); HellaSwag 31% (chance 25%); Editor CER 0.40 vs
copy baseline 0.04 on 20 examples; playground runs locally, not on the hosted site.
