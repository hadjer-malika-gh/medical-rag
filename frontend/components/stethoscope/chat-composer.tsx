'use client'

import { ArrowUp, Paperclip } from 'lucide-react'
import { cn } from '@/lib/utils'

interface ChatComposerProps {
  value: string
  disabled: boolean
  onChange: (value: string) => void
  onSubmit: () => void
}

export function ChatComposer({ value, disabled, onChange, onSubmit }: ChatComposerProps) {
  const canSend = value.trim().length > 0 && !disabled

  return (
    <div className="shrink-0 px-6 pt-2 pb-5">
      <form
        onSubmit={(e) => {
          e.preventDefault()
          if (canSend) onSubmit()
        }}
        className="mx-auto w-full max-w-3xl"
      >
        <div className="flex items-end gap-2 rounded-2xl border border-input bg-card p-2 shadow-sm transition-colors focus-within:border-ring focus-within:ring-2 focus-within:ring-ring/20">
          <button
            type="button"
            aria-label="Attach document (not available in prototype)"
            className="flex size-9 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <Paperclip className="size-4" />
          </button>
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
            placeholder="Ask a medical question…"
            className="field-sizing-content max-h-40 min-h-9 flex-1 resize-none bg-transparent py-2 text-[15px] placeholder:text-muted-foreground focus:outline-none"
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
        <p className="mt-2 text-center text-xs text-muted-foreground">
          Prototype with local mock responses. STETHOSCOPE supports research and does not replace
          clinical judgement.
        </p>
      </form>
    </div>
  )
}
