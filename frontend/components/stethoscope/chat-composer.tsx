'use client'

import { ArrowUp } from 'lucide-react'
import { DISCLAIMER } from '@/lib/content'
import { cn } from '@/lib/utils'
import type { BackendState } from './app-shell'

const MAX_QUESTION_LENGTH = 2000 // same limit as api/schemas.py

interface ChatComposerProps {
  value: string
  disabled: boolean
  busyElsewhere: boolean
  backend: BackendState
  onChange: (value: string) => void
  onSubmit: () => void
}

function BackendStatus({ backend }: { backend: BackendState }) {
  if (backend.kind === 'ok' || backend.kind === 'checking') return null
  return (
    <p
      role="status"
      className="mb-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs leading-relaxed"
    >
      <span className="font-semibold">
        {backend.kind === 'unreachable' ? 'Backend not reachable. ' : 'Backend not ready. '}
      </span>
      {backend.detail}
    </p>
  )
}

export function ChatComposer({ value, disabled, busyElsewhere, backend, onChange, onSubmit }: ChatComposerProps) {
  const tooLong = value.length > MAX_QUESTION_LENGTH
  const canSend = value.trim().length > 0 && !disabled && !tooLong

  return (
    <div className="shrink-0 px-6 pt-2 pb-5">
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (canSend) onSubmit()
        }}
        className="mx-auto w-full max-w-3xl"
      >
        <BackendStatus backend={backend} />
        {busyElsewhere && (
          <p role="status" className="mb-2 text-center text-xs text-muted-foreground">
            Another conversation is waiting for its answer. One question is processed at a time.
          </p>
        )}
        <div className="flex items-end gap-2 rounded-2xl border border-input bg-card p-2 shadow-sm transition-colors focus-within:border-ring focus-within:ring-2 focus-within:ring-ring/20">
          <label htmlFor="chat-input" className="sr-only">
            Ask a medical question
          </label>
          <textarea
            id="chat-input"
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                if (e.nativeEvent.isComposing || e.keyCode === 229) return
                e.preventDefault()
                if (canSend) onSubmit()
              }
            }}
            placeholder={disabled ? 'Waiting for the current answer…' : 'Ask a medical question in English…'}
            aria-invalid={tooLong}
            className="field-sizing-content max-h-40 min-h-9 flex-1 resize-none bg-transparent px-2 py-2 text-[15px] placeholder:text-muted-foreground focus:outline-none"
          />
          <button
            type="submit"
            disabled={!canSend}
            aria-label="Send message"
            className={cn(
              'flex size-9 shrink-0 items-center justify-center rounded-lg transition-colors',
              canSend
                ? 'bg-primary text-primary-foreground hover:bg-primary/90'
                : 'bg-muted text-muted-foreground',
            )}
          >
            <ArrowUp className="size-4" />
          </button>
        </div>
        {tooLong && (
          <p role="alert" className="mt-2 text-center text-xs text-destructive">
            The question is too long ({value.length} / {MAX_QUESTION_LENGTH} characters).
          </p>
        )}
        <p className="mt-2 text-center text-xs text-muted-foreground">{DISCLAIMER}</p>
      </form>
    </div>
  )
}
