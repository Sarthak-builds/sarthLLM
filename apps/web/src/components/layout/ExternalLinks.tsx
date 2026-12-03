import { ExternalLink } from 'lucide-react'
import { useProject } from '@/data/useProject'

/** Every outside link the project has, built from project.json so there is one source of truth. */
export function useExternalLinks() {
  const { links } = useProject().project
  return [
    { label: 'GitHub repository', href: links.github, note: 'Source code, docs, ADRs' },
    { label: 'Run the playground locally', href: links.run_locally, note: 'docker compose up, then open localhost:8000' },
    { label: 'Hugging Face Space', href: links.hf_space, note: 'Project page on Hugging Face' },
    { label: 'Pretraining runs on Hugging Face', href: links.hf_runs, note: 'Checkpoints and metrics' },
    { label: 'SFT runs on Hugging Face', href: links.hf_sft_runs, note: 'Editor checkpoints and metrics' },
    { label: 'Dataset on Hugging Face', href: links.hf_data, note: '1B-token uint16 shards' },
    { label: 'This dashboard', href: links.live_site, note: 'This static site on Vercel' },
  ].filter((l): l is { label: string; href: string; note: string } => Boolean(l.href))
}

/** The maintainer's own profiles, shown in the footer only. */
export function useAuthorLinks() {
  const { links } = useProject().project
  return [
    { label: 'Portfolio', href: links.author_portfolio },
    { label: 'GitHub', href: links.author_github },
    { label: 'Twitter / X', href: links.author_twitter },
  ].filter((l): l is { label: string; href: string } => Boolean(l.href))
}

const GROUPS: { title: string; match: RegExp }[] = [
  { title: 'Project', match: /GitHub|dashboard/i },
  { title: 'Run it', match: /locally|Space/i },
  { title: 'Weights and data', match: /Hugging Face$/ },
]

export function FooterLinks() {
  const links = useExternalLinks()
  const author = useAuthorLinks()
  const used = new Set<string>()
  const groups = GROUPS.map((g) => {
    const items = links.filter((l) => !used.has(l.href) && g.match.test(l.label))
    items.forEach((l) => used.add(l.href))
    return { title: g.title, items }
  }).filter((g) => g.items.length)
  if (author.length) groups.push({ title: 'Built by', items: author.map((l) => ({ ...l, note: '' })) })
  return (
    <nav aria-label="Project links" className="grid gap-8 text-sm sm:grid-cols-2 lg:grid-cols-4">
      {groups.map((g) => (
        <div key={g.title}>
          <h2 className="mb-3 text-xs font-medium tracking-wide text-muted-foreground uppercase">{g.title}</h2>
          <ul className="space-y-2">
            {g.items.map((l) => (
              <li key={l.href}>
                <a
                  className="inline-flex items-center gap-1 underline-offset-4 hover:text-primary hover:underline"
                  href={l.href}
                  target="_blank"
                  rel="noreferrer"
                >
                  {l.label}
                  <ExternalLink className="size-3 text-muted-foreground" aria-hidden="true" />
                </a>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  )
}
