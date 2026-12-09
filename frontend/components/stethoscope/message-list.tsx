'use client'

import { Copy, FileText, Stethoscope, ThumbsDown, ThumbsUp } from 'lucide-react'
import { REFERENCES, type Message } from '@/lib/mock-data'
import { cn } from '@/lib/utils'

interface MessageListProps {
  messages: Message[]
  thinking: boolean
  selectedRefId: string | null
  onCite: (refId: string) => void
}

function CitedText({
  text,
  selectedRefId,
  onCite,
}: {
  text: string
  selectedRefId: string | null
  onCite: (refId: string) => void
}) {
  const parts = text.split(/(\[\d+\])/g)
  return (
    <>
      {parts.map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/)
        if (!match) return <span key={i}>{part}</span>
        const ref = REFERENCES.find((r) => r.index === Number(match[1]))
        if (!ref) return <span key={i}>{part}</span>
        const active = ref.id === selectedRefId
        return (
          <button
            key={i}
            type="button"
            onClick={() => onCite(ref.id)}
            aria-label={`Open reference ${ref.index}: ${ref.title}`}
            title={ref.title}
            className={cn(
              'mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-md px-1 align-middle font-mono text-[11px] font-semibold transition-colors',
              active
                ? 'bg-primary text-primary-foreground'
                : 'bg-accent text-accent-foreground hover:bg-primary hover:text-primary-foreground',
            )}
          >
            {ref.index}
          </button>
        )
      })}
    </>
  )
}

function AssistantMessage({
  message,
  selectedRefId,
  onCite,
}: {
  message: Message
  selectedRefId: string | null
  onCite: (refId: string) => void
}) {
  const paragraphs = message.content.split('\n').filter(Boolean)
  const refs = REFERENCES.filter((r) => message.referenceIds?.includes(r.id))

  return (
    <article className="flex gap-4" aria-label="STETHOSCOPE response">
      <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground">
        <Stethoscope className="size-4" aria-hidden="true" />
      </div>
      <div className="min-w-0 flex-1">
        <div className="mb-1.5 flex items-center gap-2 text-sm">
          <span className="font-semibold">STETHOSCOPE</span>
          <span className="text-xs text-muted-foreground">{message.createdAt}</span>
        </div>
        <div className="flex flex-col gap-2 text-[15px] leading-relaxed">
          {paragraphs.map((p, i) => {
            const isBullet = p.startsWith('•')
            const isDisclaimer = p.startsWith('This is ')
            return (
              <p
                key={i}
                className={cn(
                  isBullet && 'relative pl-5',
                  isDisclaimer && 'mt-2 text-xs text-muted-foreground italic',
                )}
              >
                {isBullet && (
                  <span
                    className="absolute top-[0.6em] left-1.5 size-1.5 rounded-full bg-primary"
                    aria-hidden="true"
                  />
                )}
                <CitedText
                  text={isBullet ? p.slice(1).trim() : p}
                  selectedRefId={selectedRefId}
                  onCite={onCite}
                />
              </p>
            )
          })}
        </div>

        {refs.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {refs.map((r) => (
              <button
                key={r.id}
                type="button"
                onClick={() => onCite(r.id)}
                className={cn(
                  'flex max-w-xs items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition-colors',
                  r.id === selectedRefId
                    ? 'border-primary/50 bg-accent text-accent-foreground'
                    : 'border-border bg-card hover:border-primary/40',
                )}
              >
                <span className="font-mono font-semibold text-primary">{r.index}</span>
                <FileText className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                <span className="truncate">{r.title}</span>
                <span className="shrink-0 text-muted-foreground">p. {r.page}</span>
              </button>
            ))}
          </div>
        )}

        <div className="mt-3 flex items-center gap-1 text-muted-foreground">
          {[
            { icon: Copy, label: 'Copy response' },
            { icon: ThumbsUp, label: 'Helpful' },
            { icon: ThumbsDown, label: 'Not helpful' },
          ].map(({ icon: Icon, label }) => (
            <button
              key={label}
              type="button"
              aria-label={label}
              className="rounded-md p-1.5 transition-colors hover:bg-muted hover:text-foreground"
            >
              <Icon className="size-3.5" />
            </button>
          ))}
        </div>
      </div>
    </article>
  )
}

export function MessageList({ messages, thinking, selectedRefId, onCite }: MessageListProps) {
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-8 px-6 py-8" aria-live="polite">
      {messages.map((m) =>
        m.role === 'user' ? (
          <div key={m.id} className="flex justify-end">
            <div className="max-w-[80%] rounded-2xl rounded-br-md bg-primary px-4 py-3 text-[15px] leading-relaxed text-primary-foreground">
              {m.content}
            </div>
          </div>
        ) : (
          <AssistantMessage key={m.id} message={m} selectedRefId={selectedRefId} onCite={onCite} />
        ),
      )}

      {thinking && (
        <div className="flex gap-4" role="status">
          <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <Stethoscope className="size-4" aria-hidden="true" />
          </div>
          <div className="flex flex-col gap-2">
            <span className="text-sm font-semibold">STETHOSCOPE</span>
            <div className="flex items-center gap-2 text-sm text-muted-foreground">
              <span className="flex gap-1" aria-hidden="true">
                <span className="size-1.5 animate-bounce rounded-full bg-primary [animation-delay:-0.3s]" />
                <span className="size-1.5 animate-bounce rounded-full bg-primary [animation-delay:-0.15s]" />
                <span className="size-1.5 animate-bounce rounded-full bg-primary" />
              </span>
              Retrieving relevant passages&hellip;
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
