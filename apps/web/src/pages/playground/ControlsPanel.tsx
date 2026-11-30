import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'

export interface Params {
  temperature: number
  topK: number
  maxTokens: number
}

interface SliderFieldProps {
  id: string
  label: string
  hint: string
  value: number
  min: number
  max: number
  step: number
  format?: (value: number) => string
  onChange: (value: number) => void
}

function SliderField({ id, label, hint, value, min, max, step, format, onChange }: SliderFieldProps) {
  return (
    <div className="grid gap-2">
      <div className="flex items-baseline justify-between gap-2">
        <Label id={`${id}-label`}>{label}</Label>
        <output htmlFor={id} className="text-sm tabular-nums">
          {format ? format(value) : value}
        </output>
      </div>
      <Slider
        id={id}
        aria-labelledby={`${id}-label`}
        aria-describedby={`${id}-hint`}
        value={[value]}
        min={min}
        max={max}
        step={step}
        onValueChange={(next) => onChange(Array.isArray(next) ? next[0] : next)}
      />
      <p id={`${id}-hint`} className="text-xs text-muted-foreground">
        {hint}
      </p>
    </div>
  )
}

export function ControlsPanel({ params, onChange }: { params: Params; onChange: (next: Params) => void }) {
  return (
    <div className="grid gap-5">
      <SliderField
        id="temperature"
        label="Temperature"
        hint="0 is greedy and repeatable; higher is more varied."
        value={params.temperature}
        min={0}
        max={1.5}
        step={0.05}
        format={(value) => value.toFixed(2)}
        onChange={(temperature) => onChange({ ...params, temperature })}
      />
      <SliderField
        id="top-k"
        label="Top-k"
        hint="Sample only from the k most likely tokens."
        value={params.topK}
        min={1}
        max={200}
        step={1}
        onChange={(topK) => onChange({ ...params, topK })}
      />
      <SliderField
        id="max-tokens"
        label="Max new tokens"
        hint="Generation stops earlier at the end-of-text token."
        value={params.maxTokens}
        min={1}
        max={64}
        step={1}
        onChange={(maxTokens) => onChange({ ...params, maxTokens })}
      />
    </div>
  )
}
