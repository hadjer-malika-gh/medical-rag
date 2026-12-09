'use client'

import { FileText, Library, X } from 'lucide-react'
import type { Reference } from '@/lib/types'
import { cn } from '@/lib/utils'

interface ReferencesPanelProps {
  references: Reference[]
  selectedId: string | null
  onSelect: (id: string) => void
  onClose: () => void
}

function Tag({ children }: { children: React.ReactNode }) {
  return <span className="rounded-md bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">{children}</span>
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
          'flex h-6 min-w-6 shrink-0 items-center justify-center rounded-md px-1 font-mono text-xs font-semibold',
          selected ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground',
        )}
      >
        {reference.evidence_id}
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-1">
        <span className="text-sm leading-snug font-medium break-words">
          {reference.document ?? 'Unknown document'}
        </span>
        {reference.page != null && <span className="text-xs text-muted-foreground">Page {reference.page}</span>}
        <span className="mt-1 flex flex-wrap items-center gap-1.5">
          {reference.source_type && <Tag>{reference.source_type}</Tag>}
          {reference.disease && <Tag>{reference.disease}</Tag>}
          {reference.category && <Tag>{reference.category}</Tag>}
        </span>
      </span>
    </button>
  )
}

function PassagePreview({ reference }: { reference: Reference }) {
  return (
    <section aria-label="Cited passage" className="flex flex-col">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-medium tracking-wider text-muted-foreground uppercase">Cited passage</h3>
        {reference.page != null && (
          <span className="font-mono text-xs text-muted-foreground">Page {reference.page}</span>
        )}
      </div>

      <div className="mt-3 overflow-hidden rounded-xl border border-border bg-card">
        <div className="flex items-center gap-2 border-b border-border bg-muted/50 px-4 py-2.5">
          <FileText className="size-4 shrink-0 text-primary" aria-hidden="true" />
          <span className="truncate text-xs font-medium">{reference.document ?? 'Unknown document'}</span>
        </div>
        <div className="px-5 py-5">
          {reference.text ? (
            <p className="-mx-2 rounded-md border-l-2 border-primary bg-highlight px-3 py-2 font-serif text-[13.5px] leading-relaxed whitespace-pre-wrap text-highlight-foreground">
              {reference.text}
            </p>
          ) : (
            <p className="text-sm text-muted-foreground">The passage text is not available.</p>
          )}
          {reference.chunk_id && (
            <div className="mt-5 border-t border-border pt-3 font-mono text-[11px] break-all text-muted-foreground">
              {reference.chunk_id}
            </div>
          )}
        </div>
      </div>
      <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
        This is the exact passage given to the model for citation [{reference.evidence_id}].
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
          <p className="text-sm font-medium">No cited sources</p>
          <p className="text-xs leading-relaxed text-muted-foreground">
            The documents cited in the latest answer of this conversation appear here.
          </p>
        </div>
      ) : (
        <div className="flex flex-1 flex-col gap-6 overflow-y-auto p-5">
          <section aria-label="Cited documents">
            <h3 className="mb-3 text-xs font-medium tracking-wider text-muted-foreground uppercase">
              Cited documents
            </h3>
            <ul className="flex flex-col gap-2">
              {references.map((r) => (
                <li key={r.id}>
                  <ReferenceCard reference={r} selected={r.id === selected?.id} onSelect={() => onSelect(r.id)} />
                </li>
              ))}
            </ul>
          </section>
          {selected && <PassagePreview reference={selected} />}
        </div>
      )}
    </aside>
  )
}
