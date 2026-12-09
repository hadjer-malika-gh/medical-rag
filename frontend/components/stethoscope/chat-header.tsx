'use client'

import { useState } from 'react'
import {
  BookOpen,
  ChevronDown,
  CircleHelp,
  Globe,
  History,
  Moon,
  PanelRight,
  Plus,
  Sun,
} from 'lucide-react'
import { FAQ_ITEMS, LANGUAGES } from '@/lib/content'
import { cn } from '@/lib/utils'

interface ChatHeaderProps {
  title: string
  theme: 'light' | 'dark'
  language: string
  sidebarOpen: boolean
  referencesOpen: boolean
  onToggleSidebar: () => void
  onNewChat: () => void
  onToggleTheme: () => void
  onLanguageChange: (code: string) => void
  onToggleReferences: () => void
}

function ToolbarButton({
  active,
  className,
  ...props
}: React.ComponentProps<'button'> & { active?: boolean }) {
  return (
    <button
      type="button"
      className={cn(
        'inline-flex h-9 items-center gap-2 rounded-lg px-3 text-sm font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-2',
        active && 'bg-accent text-accent-foreground hover:bg-accent',
        className,
      )}
      {...props}
    />
  )
}

export function ChatHeader({
  title,
  theme,
  language,
  sidebarOpen,
  referencesOpen,
  onToggleSidebar,
  onNewChat,
  onToggleTheme,
  onLanguageChange,
  onToggleReferences,
}: ChatHeaderProps) {
  const [faqOpen, setFaqOpen] = useState(false)

  return (
    <header className="flex h-16 shrink-0 items-center gap-2 border-b border-border px-4">
      <div className="flex items-center gap-1">
        <ToolbarButton onClick={onToggleSidebar} active={sidebarOpen} aria-pressed={sidebarOpen}>
          <History className="size-4" aria-hidden="true" />
          <span className="hidden lg:inline">History</span>
        </ToolbarButton>
        <ToolbarButton onClick={onNewChat}>
          <Plus className="size-4" aria-hidden="true" />
          <span className="hidden lg:inline">New Chat</span>
        </ToolbarButton>
        <div className="relative">
          <ToolbarButton
            onClick={() => setFaqOpen((v) => !v)}
            active={faqOpen}
            aria-expanded={faqOpen}
            aria-controls="faq-popover"
          >
            <CircleHelp className="size-4" aria-hidden="true" />
            <span className="hidden lg:inline">FAQ</span>
          </ToolbarButton>
          {faqOpen && (
            <div
              id="faq-popover"
              role="dialog"
              aria-label="Frequently asked questions"
              className="absolute top-11 left-0 z-30 w-80 rounded-xl border border-border bg-popover p-4 text-popover-foreground shadow-xl"
            >
              <h2 className="mb-3 text-sm font-semibold">Frequently asked questions</h2>
              <dl className="flex flex-col gap-3">
                {FAQ_ITEMS.map((item) => (
                  <div key={item.q}>
                    <dt className="text-sm font-medium">{item.q}</dt>
                    <dd className="mt-0.5 text-sm leading-relaxed text-muted-foreground">{item.a}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </div>
      </div>

      <div className="mx-2 hidden h-6 w-px bg-border md:block" aria-hidden="true" />
      <h1 className="hidden min-w-0 flex-1 truncate text-sm font-medium md:block">{title}</h1>
      <div className="flex-1 md:hidden" />

      <div className="flex items-center gap-1">
        <div className="relative">
          <Globe
            className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <label htmlFor="language-select" className="sr-only">
            Response language (English only)
          </label>
          <select
            id="language-select"
            value={language}
            onChange={(e) => onLanguageChange(e.target.value)}
            disabled
            title="Answers are in English only"
            className="h-9 appearance-none rounded-lg border border-border bg-background pr-8 pl-9 text-sm font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/40 disabled:cursor-not-allowed disabled:opacity-80"
          >
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
          <ChevronDown
            className="pointer-events-none absolute top-1/2 right-2.5 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
        </div>

        <ToolbarButton
          onClick={onToggleTheme}
          aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          className="px-2.5"
        >
          {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </ToolbarButton>

        <ToolbarButton
          onClick={onToggleReferences}
          active={referencesOpen}
          aria-pressed={referencesOpen}
          aria-label={referencesOpen ? 'Close references panel' : 'Open references panel'}
        >
          {referencesOpen ? (
            <PanelRight className="size-4" aria-hidden="true" />
          ) : (
            <BookOpen className="size-4" aria-hidden="true" />
          )}
          <span className="hidden lg:inline">References</span>
        </ToolbarButton>
      </div>
    </header>
  )
}
