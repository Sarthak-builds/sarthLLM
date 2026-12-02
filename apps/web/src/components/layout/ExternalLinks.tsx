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

export function FooterLinks() {
  const links = useExternalLinks()
  return (
    <nav aria-label="Project links" className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
      {links.map((l) => (
        <a
          key={l.href}
          className="inline-flex items-center gap-1 underline-offset-4 hover:underline"
          href={l.href}
          target="_blank"
          rel="noreferrer"
        >
          {l.label}
          <ExternalLink className="size-3" aria-hidden="true" />
        </a>
      ))}
    </nav>
  )
}
