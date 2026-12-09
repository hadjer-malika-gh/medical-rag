'use client'

import { useEffect, useState } from 'react'
import { AlertTriangle, Check, CircleAlert, Copy, FileText, ShieldAlert, Stethoscope } from 'lucide-react'
import { DISCLAIMER } from '@/lib/content'
import type { Message, Source } from '@/lib/types'
import { cn } from '@/lib/utils'

interface MessageListProps {
  messages: Message[]
  thinking: boolean
  thinkingSince: number | null
  selectedRefId: string | null
  onCite: (refId: string) => void
}

// "[S1]" or a group such as "[S1, S3]" / "[S1; S2]" (same pattern as the backend).
const CITATION_GROUP = /(\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\])/g
const CITATION_GROUP_EXACT = /^\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]$/
const GAP_PREFIX = 'Not answered from the available documents:'

function sourceLabel(source: Source) {
  return [source.document, source.page != null ? `p. ${source.page}` : null].filter(Boolean).join(', ')
}

function CitedText({
  text,
  message,
  selectedRefId,
  onCite,
}: {
  text: string
  message: Message
  selectedRefId: string | null
  onCite: (refId: string) => void
}) {
  const sources = message.response?.sources ?? []
  const parts = text.replace(/\*\*/g, '').split(CITATION_GROUP)
  return (
    <>
      {parts.map((part, i) => {
        const match = part.match(CITATION_GROUP_EXACT)
        if (!match) return <span key={i}>{part}</span>
        const ids = match[1].split(/[,;]/).map((id) => id.trim())
        return (
          <span key={i} className="whitespace-nowrap">
            {ids.map((evidenceId) => {
              const source = sources.find((s) => s.evidence_id === evidenceId)
              // Never show a clickable citation without a real source behind it.
              if (!source) return <span key={evidenceId}>[{evidenceId}]</span>
              const refId = `${message.id}:${evidenceId}`
              const active = refId === selectedRefId
              return (
                <button
                  key={evidenceId}
                  type="button"
                  onClick={() => onCite(refId)}
                  aria-label={`Open source ${evidenceId}: ${sourceLabel(source)}`}
                  title={sourceLabel(source)}
                  className={cn(
                    'mx-0.5 inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-md px-1 align-middle font-mono text-[11px] font-semibold transition-colors',
                    active
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-accent text-accent-foreground hover:bg-primary hover:text-primary-foreground',
                  )}
                >
                  {evidenceId}
                </button>
              )
            })}
          </span>
        )
      })}
    </>
  )
}

/** Badge and notice describing how the answer relates to the documents. */
function StatusNotice({ message }: { message: Message }) {
  const response = message.response
  if (message.requestError) {
    return (
      <Notice tone="error" icon={CircleAlert} title="Request failed">
        {message.requestError}
      </Notice>
    )
  }
  if (!response) return null

  if (response.status === 'error') {
    return (
      <Notice tone="error" icon={CircleAlert} title="System error">
        The pipeline failed during the <strong>{response.stage.replace('_', ' ')}</strong> stage. This is a technical
        problem, not a statement about the medical documents.
      </Notice>
    )
  }
  if (response.status === 'refused') {
    if (response.refusal_reason === 'personal_diagnosis' || response.refusal_reason === 'personal_dosing') {
      return (
        <Notice tone="warning" icon={ShieldAlert} title="Safety refusal">
          STETHOSCOPE does not answer personal{' '}
          {response.refusal_reason === 'personal_dosing' ? 'medication-dose' : 'diagnosis'} questions. Please consult a
          qualified healthcare professional.
        </Notice>
      )
    }
    return (
      <Notice tone="warning" icon={AlertTriangle} title="Insufficient evidence">
        The indexed WHO and PubMed documents do not contain enough relevant evidence to answer this question.
      </Notice>
    )
  }
  if (response.evidence_status === 'PARTIAL') {
    const missing = response.aspect_validation?.missing ?? []
    return (
      <Notice tone="warning" icon={AlertTriangle} title="Partial evidence">
        Only part of the question is supported by the documents
        {missing.length > 0 ? <> — not covered: {missing.join(', ')}.</> : '.'}
      </Notice>
    )
  }
  return null
}

function Notice({
  tone,
  icon: Icon,
  title,
  children,
}: {
  tone: 'warning' | 'error'
  icon: React.ComponentType<{ className?: string }>
  title: string
  children: React.ReactNode
}) {
  return (
    <div
      role={tone === 'error' ? 'alert' : 'note'}
      className={cn(
        'mb-3 flex gap-2.5 rounded-lg border px-3 py-2.5 text-sm leading-relaxed',
        tone === 'error'
          ? 'border-destructive/40 bg-destructive/10'
          : 'border-amber-500/40 bg-amber-500/10',
      )}
    >
      <Icon
        className={cn('mt-0.5 size-4 shrink-0', tone === 'error' ? 'text-destructive' : 'text-amber-600 dark:text-amber-400')}
      />
      <div>
        <span className="font-semibold">{title}. </span>
        {children}
      </div>
    </div>
  )
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <button
      type="button"
      aria-label="Copy response"
      onClick={() => {
        navigator.clipboard?.writeText(text).then(
          () => {
            setCopied(true)
            setTimeout(() => setCopied(false), 1500)
          },
          () => undefined,
        )
      }}
      className="rounded-md p-1.5 transition-colors hover:bg-muted hover:text-foreground"
    >
      {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
    </button>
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
  const response = message.response
  const paragraphs = message.content.split('\n').filter((line) => line.trim())
  const sources = response?.sources ?? []
  const generated = response?.status === 'generated'

  return (
    <article className="flex gap-4" aria-label="STETHOSCOPE response">
      <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground">
        <Stethoscope className="size-4" aria-hidden="true" />
      </div>
      <div className="min-w-0 flex-1">
        <div className="mb-1.5 flex flex-wrap items-center gap-2 text-sm">
          <span className="font-semibold">STETHOSCOPE</span>
          <span className="text-xs text-muted-foreground">{message.createdAt}</span>
          {response?.evidence_status && response.status !== 'error' && (
            <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-[10px] tracking-wide text-muted-foreground uppercase">
              Evidence: {response.evidence_status}
            </span>
          )}
        </div>

        <StatusNotice message={message} />

        {paragraphs.length > 0 && (
          <div className="flex flex-col gap-2 text-[15px] leading-relaxed">
            {paragraphs.map((p, i) => {
              const trimmed = p.trim()
              const bullet = trimmed.match(/^(?:[-*•]|\d+\.)\s+/)
              const isGap = trimmed.startsWith(GAP_PREFIX)
              return (
                <p
                  key={i}
                  className={cn(
                    bullet && 'relative pl-5',
                    isGap && 'mt-1 text-sm text-muted-foreground italic',
                  )}
                >
                  {bullet && (
                    <span
                      className="absolute top-[0.6em] left-1.5 size-1.5 rounded-full bg-primary"
                      aria-hidden="true"
                    />
                  )}
                  <CitedText
                    text={bullet ? trimmed.slice(bullet[0].length) : trimmed}
                    message={message}
                    selectedRefId={selectedRefId}
                    onCite={onCite}
                  />
                </p>
              )
            })}
          </div>
        )}

        {sources.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {sources.map((s) => {
              const refId = `${message.id}:${s.evidence_id}`
              return (
                <button
                  key={refId}
                  type="button"
                  onClick={() => onCite(refId)}
                  className={cn(
                    'flex max-w-xs items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition-colors',
                    refId === selectedRefId
                      ? 'border-primary/50 bg-accent text-accent-foreground'
                      : 'border-border bg-card hover:border-primary/40',
                  )}
                >
                  <span className="font-mono font-semibold text-primary">{s.evidence_id}</span>
                  <FileText className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                  <span className="truncate">{s.document ?? 'Unknown document'}</span>
                  {s.page != null && <span className="shrink-0 text-muted-foreground">p. {s.page}</span>}
                </button>
              )
            })}
          </div>
        )}

        <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-muted-foreground">
          {message.content && <CopyButton text={message.content} />}
          {response && response.total_seconds > 0 && (
            <span className="font-mono text-[11px]">{Math.round(response.total_seconds)} s</span>
          )}
          {generated && <span className="text-[11px]">{DISCLAIMER}</span>}
        </div>
      </div>
    </article>
  )
}

function ThinkingIndicator({ since }: { since: number | null }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  const seconds = since ? Math.max(0, Math.floor((now - since) / 1000)) : 0
  const elapsed = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`

  return (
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
          Retrieving, validating and answering from the documents&hellip;
          <span className="font-mono text-xs">{elapsed}</span>
        </div>
        {seconds >= 20 && (
          <p className="max-w-md text-xs leading-relaxed text-muted-foreground">
            This can take several minutes: the models run locally on the backend computer, and the first question
            also loads them. Please keep this tab open.
          </p>
        )}
      </div>
    </div>
  )
}

export function MessageList({ messages, thinking, thinkingSince, selectedRefId, onCite }: MessageListProps) {
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-8 px-6 py-8" aria-live="polite">
      {messages.map((m) =>
        m.role === 'user' ? (
          <div key={m.id} className="flex justify-end">
            <div className="max-w-[80%] rounded-2xl rounded-br-md bg-primary px-4 py-3 text-[15px] leading-relaxed whitespace-pre-wrap text-primary-foreground">
              {m.content}
            </div>
          </div>
        ) : (
          <AssistantMessage key={m.id} message={m} selectedRefId={selectedRefId} onCite={onCite} />
        ),
      )}

      {thinking && <ThinkingIndicator since={thinkingSince} />}
    </div>
  )
}
