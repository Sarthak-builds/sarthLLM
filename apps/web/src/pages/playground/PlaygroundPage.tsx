import { useState, type FormEvent, type KeyboardEvent } from 'react'
import { Loader2Icon, PlayIcon, ServerOffIcon, SquareIcon } from 'lucide-react'
import { PageHeader } from '@/components/layout/PageHeader'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Textarea } from '@/components/ui/textarea'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useProject } from '@/data/useProject'
import { MAX_INPUT_CHARS, type GenerateRequest, type Mode, type Task } from './api'
import { ControlsPanel, type Params } from './ControlsPanel'
import { basePrompts, EDITOR_EXAMPLES, instructionFor, taskDescription, TASKS } from './examples'
import { OutputPanel } from './OutputPanel'
import { usePlayground } from './usePlayground'

const START_COMMAND = 'uv run python scripts/serve_frontend.py'

export default function PlaygroundPage() {
  const project = useProject()
  const editorScores = (project.evaluation.sft_final ?? {}) as { model?: { cer?: number }; baseline_copy?: { cer?: number }; n?: number }
  const editorWorse =
    typeof editorScores.model?.cer === 'number' &&
    typeof editorScores.baseline_copy?.cer === 'number' &&
    editorScores.model.cer > editorScores.baseline_copy.cer
  const { status, health, result, error, loading, generate, cancel, recheck, reset } = usePlayground()
  const [mode, setMode] = useState<Mode>('pretrain')
  const [task, setTask] = useState<Task>('combined')
  const [prompt, setPrompt] = useState(() => basePrompts(project)[0] ?? '')
  const [input, setInput] = useState(EDITOR_EXAMPLES.combined)
  const [params, setParams] = useState<Params>({ temperature: 0.8, topK: 50, maxTokens: 24 })

  const isEditor = mode === 'sft'
  const text = isEditor ? input : prompt
  const canSubmit = status === 'online' && !loading && text.trim().length > 0
  const sftMissing = isEditor && health?.local_weights?.sft === false

  function submit(event?: FormEvent) {
    event?.preventDefault()
    if (!canSubmit) return
    const shared = { max_new_tokens: params.maxTokens, temperature: params.temperature, top_k: params.topK }
    const request: GenerateRequest = isEditor
      ? { mode, task, input, ...shared }
      : { mode, prompt, ...shared }
    void generate(request)
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) submit()
  }

  return (
    <>
      <PageHeader
        title="Playground"
        description="Continue a prompt with the base model, or ask the fine-tuned editor to repair noisy text. It works whenever the header says Model online."
      />

      {status === 'checking' && (
        <p className="mb-4 text-sm text-muted-foreground" role="status">
          Checking for the local API…
        </p>
      )}

      {status === 'offline' && (
        <Alert className="mb-6">
          <ServerOffIcon />
          <AlertTitle>Model offline</AlertTitle>
          <AlertDescription>
            <p>
              The model runs on the maintainer&apos;s computer and is online only during live sessions, so there is
              nothing to connect to right now. Come back later, or run your own copy: start it with{' '}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">docker compose up</code> (or{' '}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">{START_COMMAND}</code>) and open{' '}
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">http://localhost:8000/playground</code>.
            </p>
            <Button variant="outline" size="sm" className="mt-2" onClick={recheck}>
              Check again
            </Button>
          </AlertDescription>
        </Alert>
      )}

      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <Card>
          <CardHeader>
            <CardTitle><h2>Prompt</h2></CardTitle>
            <CardDescription>
              {isEditor
                ? 'The editor gets an instruction plus your text, in the format it was fine-tuned on.'
                : 'The base model simply continues your text.'}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={submit} className="grid gap-5">
              <Tabs value={mode} onValueChange={(value) => {
                  cancel()
                  reset()
                  setMode(value as Mode)
                }}>
                <TabsList aria-label="Mode">
                  <TabsTrigger value="pretrain">Base completion</TabsTrigger>
                  <TabsTrigger value="sft">Editor (SFT)</TabsTrigger>
                </TabsList>
              </Tabs>

              {isEditor && (
                <div className="grid gap-2">
                  <Label id="task-label">Task</Label>
                  <ToggleGroup
                    aria-labelledby="task-label"
                    value={[task]}
                    onValueChange={(value) => {
                      if (value[0]) setTask(value[0] as Task)
                    }}
                    variant="outline"
                    className="flex-wrap"
                  >
                    {TASKS.map((name) => (
                      <ToggleGroupItem key={name} value={name} className="capitalize">
                        {name}
                      </ToggleGroupItem>
                    ))}
                  </ToggleGroup>
                  <p className="text-xs text-muted-foreground">
                    Instruction: “{instructionFor(project, task)}”
                    {taskDescription(project, task) && <> · trained on: {taskDescription(project, task)}</>}
                  </p>
                </div>
              )}

              <div className="grid gap-2">
                <Label htmlFor="playground-text">{isEditor ? 'Text to edit' : 'Prompt'}</Label>
                <Textarea
                  id="playground-text"
                  value={text}
                  onChange={(event) => (isEditor ? setInput : setPrompt)(event.target.value)}
                  onKeyDown={onKeyDown}
                  maxLength={MAX_INPUT_CHARS}
                  rows={5}
                  spellCheck={false}
                />
                <p className="text-right text-xs text-muted-foreground tabular-nums">
                  {text.length}/{MAX_INPUT_CHARS} · Ctrl/⌘ + Enter to run
                </p>
              </div>

              <div className="grid gap-2">
                <p className="text-sm font-medium">Examples</p>
                <div className="flex flex-wrap gap-2">
                  {isEditor
                    ? TASKS.map((name) => (
                        <Button
                          key={name}
                          type="button"
                          variant="outline"
                          size="sm"
                          className="capitalize"
                          onClick={() => {
                            setTask(name)
                            setInput(EDITOR_EXAMPLES[name])
                          }}
                        >
                          {name}
                        </Button>
                      ))
                    : basePrompts(project).map((sample) => (
                        <Button key={sample} type="button" variant="outline" size="sm" className="h-auto min-h-7 max-w-full whitespace-normal py-1 text-left" onClick={() => setPrompt(sample)}>
                          {sample}
                        </Button>
                      ))}
                </div>
              </div>

              {isEditor && (
                <Alert>
                  <AlertTitle>Experimental</AlertTitle>
                  <AlertDescription>
                    {editorWorse
                      ? 'The Editor is a weak result: on a small test it is worse than copying the input, so expect missed fixes and invented words.'
                      : 'The Editor is a small model. On the test set it ends up closer to the clean text than the unedited input, but it still misses typos and sometimes changes words. If its draft looks unreliable, your input is returned unchanged.'}{' '}
                    See the Evaluation page for the numbers.
                  </AlertDescription>
                </Alert>
              )}

              {sftMissing && (
                <Alert>
                  <AlertDescription>
                    The Editor weights are not loaded on this server
                    (<code className="font-mono text-xs">artifacts/runs/sft2/best.pt</code>), so Editor requests
                    will fail here. Run the project locally with the SFT checkpoint to try it.
                  </AlertDescription>
                </Alert>
              )}

              <div className="flex flex-wrap items-center gap-2">
                <Button type="submit" disabled={!canSubmit}>
                  {loading ? (
                    <Loader2Icon className="animate-spin" data-icon="inline-start" />
                  ) : (
                    <PlayIcon data-icon="inline-start" />
                  )}
                  {loading ? 'Generating…' : 'Generate'}
                </Button>
                {loading && (
                  <Button type="button" variant="outline" onClick={cancel}>
                    <SquareIcon data-icon="inline-start" />
                    Stop
                  </Button>
                )}
                {health && (
                  <Badge variant="outline" className="ml-auto">
                    loaded: {health.loaded.length ? health.loaded.join(', ') : 'none yet'}
                  </Badge>
                )}
              </div>
              <p className="text-xs text-muted-foreground">The first request loads the model and can take a few seconds.</p>
            </form>
          </CardContent>
        </Card>

        <Card className="self-start">
          <CardHeader>
            <CardTitle><h2>Sampling</h2></CardTitle>
          </CardHeader>
          <CardContent>
            <ControlsPanel params={params} onChange={setParams} />
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardContent>
            <OutputPanel result={result} loading={loading} error={error} />
          </CardContent>
        </Card>
      </div>
    </>
  )
}
