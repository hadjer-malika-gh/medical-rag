'use client'

import { MessageSquare, Plus, Search, Settings, X } from 'lucide-react'
import type { Conversation } from '@/lib/mock-data'
import { cn } from '@/lib/utils'
import { BrandLogo } from './brand-logo'

const GROUP_ORDER: Conversation['group'][] = ['Today', 'Yesterday', 'Previous 7 days', 'Older']

interface ConversationSidebarProps {
  conversations: Conversation[]
  activeId: string | null
  search: string
  onSearchChange: (value: string) => void
  onSelect: (id: string) => void
  onNewChat: () => void
}

export function ConversationSidebar({
  conversations,
  activeId,
  search,
  onSearchChange,
  onSelect,
  onNewChat,
}: ConversationSidebarProps) {
  const query = search.trim().toLowerCase()
  const filtered = query
    ? conversations.filter(
        (c) =>
          c.title.toLowerCase().includes(query) ||
          c.messages.some((m) => m.content.toLowerCase().includes(query)),
      )
    : conversations

  return (
    <aside
      aria-label="Conversation history"
      className="flex h-full w-72 shrink-0 flex-col border-r border-sidebar-border bg-sidebar text-sidebar-foreground"
    >
      <div className="flex h-16 items-center border-b border-sidebar-border px-4">
        <BrandLogo />
      </div>

      <div className="flex flex-col gap-3 p-4">
        <button
          type="button"
          onClick={onNewChat}
          className="flex h-10 items-center justify-center gap-2 rounded-lg bg-primary text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90 focus-visible:outline-2 focus-visible:outline-offset-2"
        >
          <Plus className="size-4" aria-hidden="true" />
          New Chat
        </button>

        <div className="relative">
          <Search
            className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
            aria-hidden="true"
          />
          <label htmlFor="conversation-search" className="sr-only">
            Search conversations
          </label>
          <input
            id="conversation-search"
            type="search"
            value={search}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search conversations"
            className="h-9 w-full rounded-lg border border-sidebar-border bg-background/60 pr-8 pl-9 text-sm placeholder:text-muted-foreground focus-visible:border-ring focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/30 [&::-webkit-search-cancel-button]:hidden"
          />
          {search && (
            <button
              type="button"
              onClick={() => onSearchChange('')}
              aria-label="Clear search"
              className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-0.5 text-muted-foreground hover:text-foreground"
            >
              <X className="size-3.5" />
            </button>
          )}
        </div>
      </div>

      <nav aria-label="Previous conversations" className="flex-1 overflow-y-auto px-2 pb-4">
        {filtered.length === 0 && (
          <p className="px-3 py-6 text-center text-sm text-muted-foreground">
            No conversations match &ldquo;{search}&rdquo;.
          </p>
        )}
        {GROUP_ORDER.map((group) => {
          const items = filtered.filter((c) => c.group === group)
          if (items.length === 0) return null
          return (
            <div key={group} className="mb-3">
              <h3 className="px-3 pt-2 pb-1.5 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                {group}
              </h3>
              <ul className="flex flex-col gap-0.5">
                {items.map((c) => {
                  const active = c.id === activeId
                  return (
                    <li key={c.id}>
                      <button
                        type="button"
                        onClick={() => onSelect(c.id)}
                        aria-current={active ? 'page' : undefined}
                        className={cn(
                          'group flex w-full items-start gap-2.5 rounded-lg px-3 py-2 text-left transition-colors',
                          active
                            ? 'bg-sidebar-accent text-sidebar-accent-foreground'
                            : 'hover:bg-sidebar-accent/60',
                        )}
                      >
                        <MessageSquare
                          className={cn(
                            'mt-0.5 size-4 shrink-0',
                            active ? 'text-primary' : 'text-muted-foreground',
                          )}
                          aria-hidden="true"
                        />
                        <span className="flex min-w-0 flex-col">
                          <span className="truncate text-sm font-medium">{c.title}</span>
                          <span className="text-xs text-muted-foreground">{c.date}</span>
                        </span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>
          )
        })}
      </nav>

      <div className="flex items-center gap-3 border-t border-sidebar-border p-4">
        <div className="flex size-8 items-center justify-center rounded-full bg-accent text-xs font-semibold text-accent-foreground">
          DR
        </div>
        <div className="flex min-w-0 flex-1 flex-col">
          <span className="truncate text-sm font-medium">Demo Researcher</span>
          <span className="text-xs text-muted-foreground">Prototype workspace</span>
        </div>
        <button
          type="button"
          aria-label="Settings"
          className="rounded-md p-1.5 text-muted-foreground hover:bg-sidebar-accent hover:text-foreground"
        >
          <Settings className="size-4" />
        </button>
      </div>
    </aside>
  )
}
