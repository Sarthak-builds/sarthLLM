export function PageHeader({ title, description }: { title: string; description?: string }) {
  return (
    <div className="mb-10">
      <h1 className="text-4xl font-semibold">{title}</h1>
      {description && <p className="mt-3 max-w-3xl text-lg text-muted-foreground text-pretty">{description}</p>}
    </div>
  )
}
