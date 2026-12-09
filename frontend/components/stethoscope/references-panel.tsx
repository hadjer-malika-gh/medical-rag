'use client'

import { BookOpen, FileText, FlaskConical, Library, ScrollText, X } from 'lucide-react'
import type { Reference } from '@/lib/mock-data'
import { cn } from '@/lib/utils'

const TYPE_ICON = {
  Textbook: BookOpen,
  'Clinical guideline': ScrollText,
  'Review article': FlaskConical,
} as const

interface ReferencesPanelProps {
  references: Reference[]
  selectedId: string | null
  onSelect: (id: string) => void
  onClose: () => void
}

function DemoBadge() {
  return (
    <span className="rounded-full border border-dashed border-primary/40 px-2 py-0.5 text-[10px] font-medium tracking-wide text-primary uppercase">
      Demo data
    </span>
  )
}

function ReferenceCard({
  reference,
  selected,
  onSelect,
}: {
  reference: Reference
  selected: boolean
  onSelect: () => void
}) {
  const Icon = TYPE_ICON[reference.type]
  return (
    <button
      type="button"
      onClick={onSelect}
      aria-pressed={selected}
      className={cn(
        'flex w-full gap-3 rounded-xl border p-3 text-left transition-colors',
        selected
          ? 'border-primary/50 bg-accent/60 ring-1 ring-primary/30'
          : 'border-border bg-card hover:border-primary/30',
      )}
    >
      <span
        className={cn(
          'flex size-6 shrink-0 items-center justify-center rounded-md font-mono text-xs font-semibold',
          selected ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground',
        )}
      >
        {reference.index}
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-1">
        <span className="text-sm leading-snug font-medium text-pretty">{reference.title}</span>
        <span className="text-xs text-muted-foreground">
          {reference.authors} · {reference.year}
        </span>
        <span className="mt-1 flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 rounded-md bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
            <Icon className="size-3" aria-hidden="true" />
            {reference.type}
          </span>
          <span className="rounded-md bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">
            {reference.category}
          </span>
          <span className="ml-auto font-mono text-[11px] text-primary">
            {Math.round(reference.relevance * 100)}% match
          </span>
        </span>
      </span>
    </button>
  )
}

function DocumentPreview({ reference }: { reference: Reference }) {
  return (
    <section aria-label="Document preview" className="flex flex-col">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-medium tracking-wider text-muted-foreground uppercase">
          Document preview
        </h3>
        <span className="font-mono text-xs text-muted-foreground">
          Page {reference.page} / {reference.totalPages}
        </span>
      </div>

      <div className="mt-3 overflow-hidden rounded-xl border border-border bg-card">
        <div className="flex items-center gap-2 border-b border-border bg-muted/50 px-4 py-2.5">
          <FileText className="size-4 shrink-0 text-primary" aria-hidden="true" />
          <span className="truncate text-xs font-medium">{reference.title}</span>
        </div>
        <div className="px-5 py-5">
          <p className="text-[11px] font-medium tracking-wider text-primary uppercase">
            {reference.section}
          </p>
          <div className="mt-3 flex flex-col gap-3 font-serif text-[13.5px] leading-relaxed text-card-foreground/85">
            {reference.preview.map((para, i) =>
              para.highlight ? (
                <p key={i} className="-mx-2 rounded-md border-l-2 border-primary bg-highlight px-3 py-2">
                  <mark className="bg-transparent text-highlight-foreground">{para.text}</mark>
                </p>
              ) : (
                <p key={i}>{para.text}</p>
              ),
            )}
          </div>
          <div className="mt-5 flex items-center justify-between border-t border-border pt-3 font-mono text-[11px] text-muted-foreground">
            <span>{reference.preview.filter((p) => p.highlight).length} relevant passages</span>
            <span>p. {reference.page}</span>
          </div>
        </div>
      </div>
      <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
        Illustrative sample document for interface demonstration. Not a verified scientific
        source.
      </p>
    </section>
  )
}

export function ReferencesPanel({ references, selectedId, onSelect, onClose }: ReferencesPanelProps) {
  const selected = references.find((r) => r.id === selectedId) ?? references[0]

  return (
    <aside
      aria-label="References"
      className="absolute inset-y-0 right-0 z-20 flex w-[400px] max-w-full shrink-0 flex-col border-l border-border bg-background shadow-2xl xl:static xl:shadow-none"
    >
      <div className="flex h-16 shrink-0 items-center justify-between gap-2 border-b border-border px-5">
        <div className="flex items-center gap-2">
          <Library className="size-4 text-primary" aria-hidden="true" />
          <h2 className="text-sm font-semibold">References</h2>
          <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
            {references.length}
          </span>
          <DemoBadge />
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close references panel"
          className="rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <X className="size-4" />
        </button>
      </div>

      {references.length === 0 ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-3 px-8 text-center">
          <div className="flex size-12 items-center justify-center rounded-xl bg-muted">
            <Library className="size-5 text-muted-foreground" aria-hidden="true" />
          </div>
          <p className="text-sm font-medium">No references yet</p>
          <p className="text-xs leading-relaxed text-muted-foreground">
            Retrieved documents will appear here after you ask a question.
          </p>
        </div>
      ) : (
        <div className="flex flex-1 flex-col gap-6 overflow-y-auto p-5">
          <section aria-label="Retrieved documents">
            <h3 className="mb-3 text-xs font-medium tracking-wider text-muted-foreground uppercase">
              Retrieved documents
            </h3>
            <ul className="flex flex-col gap-2">
              {references.map((r) => (
                <li key={r.id}>
                  <ReferenceCard
                    reference={r}
                    selected={r.id === selected?.id}
                    onSelect={() => onSelect(r.id)}
                  />
                </li>
              ))}
            </ul>
          </section>
          {selected && <DocumentPreview reference={selected} />}
        </div>
      )}
    </aside>
  )
}
