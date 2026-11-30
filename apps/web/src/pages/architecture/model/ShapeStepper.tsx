import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { formatShape, type Stage, type StageId } from './stages'

interface Props {
  stages: Stage[]
  t: number
  max: number
  onT: (t: number) => void
  selected: StageId
  onSelect: (id: StageId) => void
}

const PRESETS = [1, 8, 128, 1024]

export function ShapeStepper({ stages, t, max, onT, selected, onSelect }: Props) {
  const rows = stages.filter((s) => s.id !== 'block')
  return (
    <Card>
      <CardHeader>
        <CardTitle>
          <h2 className="text-lg font-semibold">Tensor-shape stepper</h2>
        </CardTitle>
        <CardDescription>
          Batch B = 1. Slide the sequence length T and watch every shape update.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="t-slider" className="text-sm font-medium">
            T = <output htmlFor="t-slider" data-testid="t-value">{t}</output>
          </label>
          <input
            id="t-slider"
            type="range"
            min={1}
            max={max}
            value={t}
            onChange={(e) => onT(Number(e.target.value))}
            className="min-w-40 flex-1 accent-primary"
          />
          <div className="flex gap-1" role="group" aria-label="Sequence length presets">
            {PRESETS.filter((v) => v <= max).map((v) => (
              <button
                key={v}
                type="button"
                onClick={() => onT(v)}
                aria-pressed={t === v}
                className="rounded-md border px-2 py-1 text-xs hover:bg-muted aria-pressed:bg-primary aria-pressed:text-primary-foreground"
              >
                {v}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Stage</TableHead>
                <TableHead>Output shape</TableHead>
                <TableHead className="text-right">Elements</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((s) => {
                const dims = s.output.dims(t)
                return (
                  <TableRow key={s.id} data-state={selected === s.id ? 'selected' : undefined}>
                    <TableCell>
                      <button
                        type="button"
                        onClick={() => onSelect(s.id)}
                        className="text-left underline-offset-4 hover:underline focus-visible:underline"
                      >
                        {s.label}
                      </button>
                    </TableCell>
                    <TableCell>
                      <code data-testid={`shape-${s.id}`}>{formatShape(s.output, t)}</code>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {dims.reduce((a, b) => a * b, 1).toLocaleString('en-US')}
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </div>
      </CardContent>
    </Card>
  )
}
