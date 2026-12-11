'use client'

import { useEffect, useRef, useState } from 'react'
import { ApiError, API_BASE_URL, askQuestion, getHealth } from '@/lib/api'
import { renumberCitations } from '@/lib/citations'
import type { Conversation, Message, Reference } from '@/lib/types'
import { ChatComposer } from './chat-composer'
import { ChatHeader } from './chat-header'
import { ConversationSidebar } from './conversation-sidebar'
import { MessageList } from './message-list'
import { ReferencesPanel } from './references-panel'
import { WelcomeScreen } from './welcome-screen'

function timeNow() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false })
}

function uid() {
  return Math.random().toString(36).slice(2, 10)
}

/** Cited sources of one assistant message, as references-panel entries. */
export function referencesOf(message: Message | undefined): Reference[] {
  if (!message?.response) return []
  return message.response.sources.map((source) => ({
    ...source,
    id: `${message.id}:${source.evidence_id}`,
    messageId: message.id,
  }))
}

export type BackendState =
  | { kind: 'checking' }
  | { kind: 'ok' }
  | { kind: 'degraded'; detail: string }
  | { kind: 'unreachable'; detail: string }

export function AppShell() {
  // Conversations live in browser memory for this tab only (no server storage).
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [input, setInput] = useState('')
  const [thinkingId, setThinkingId] = useState<string | null>(null)
  const [thinkingSince, setThinkingSince] = useState<number | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [referencesOpen, setReferencesOpen] = useState(true)
  const [selectedRefId, setSelectedRefId] = useState<string | null>(null)
  const [theme, setTheme] = useState<'light' | 'dark'>('dark')
  const [language, setLanguage] = useState('en')
  const [backend, setBackend] = useState<BackendState>({ kind: 'checking' })
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let cancelled = false
    getHealth()
      .then((health) => {
        if (cancelled) return
        if (health.status === 'ok') {
          setBackend({ kind: 'ok' })
        } else {
          const detail = health.database.ok
            ? health.llm.detail ?? 'The language model is not available.'
            : health.database.detail ?? 'The database is not configured.'
          setBackend({ kind: 'degraded', detail })
        }
      })
      .catch((error: unknown) => {
        if (cancelled) return
        setBackend({
          kind: 'unreachable',
          detail: error instanceof ApiError ? error.message : `Cannot reach the backend at ${API_BASE_URL}.`,
        })
      })
    return () => {
      cancelled = true
    }
  }, [])

  const active = conversations.find((c) => c.id === activeId) ?? null
  // The panel shows the sources of the message whose citation was clicked,
  // otherwise those of the latest answer.
  const selectedMessageId = selectedRefId?.split(':')[0]
  const referencedMessage =
    active?.messages.find((m) => m.id === selectedMessageId) ??
    active?.messages.findLast((m) => m.role === 'assistant')
  const activeReferences = referencesOf(referencedMessage)

  const scrollToBottom = () => {
    requestAnimationFrame(() => {
      scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
    })
  }

  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    document.documentElement.classList.toggle('dark', next === 'dark')
  }

  const startNewChat = () => {
    setActiveId(null)
    setInput('')
    setSelectedRefId(null)
  }

  const selectConversation = (id: string) => {
    setActiveId(id)
    const convo = conversations.find((c) => c.id === id)
    setSelectedRefId(referencesOf(convo?.messages.findLast((m) => m.role === 'assistant'))[0]?.id ?? null)
  }

  const openReference = (refId: string) => {
    setSelectedRefId(refId)
    setReferencesOpen(true)
  }

  const appendMessage = (convoId: string, message: Message) => {
    setConversations((prev) =>
      prev.map((c) => (c.id === convoId ? { ...c, messages: [...c.messages, message] } : c)),
    )
  }

  const sendMessage = async (text: string) => {
    const question = text.trim()
    // One question at a time: the backend processes a single question and
    // answers a second one with "busy".
    if (!question || thinkingId) return

    const userMessage: Message = { id: uid(), role: 'user', content: question, createdAt: timeNow() }
    let convoId = activeId

    if (!convoId) {
      convoId = `c-${uid()}`
      const newConvo: Conversation = {
        id: convoId,
        title: question.length > 42 ? `${question.slice(0, 42)}…` : question,
        date: `Today, ${timeNow()}`,
        group: 'Today',
        messages: [userMessage],
      }
      setConversations((prev) => [newConvo, ...prev])
      setActiveId(convoId)
    } else {
      appendMessage(convoId, userMessage)
    }

    setInput('')
    setThinkingId(convoId)
    setThinkingSince(Date.now())
    scrollToBottom()

    const targetId = convoId
    let assistantMessage: Message
    try {
      const response = renumberCitations(await askQuestion(question))
      assistantMessage = {
        id: uid(),
        role: 'assistant',
        content: response.answer,
        response,
        createdAt: timeNow(),
      }
      // Any structured answer, even a pipeline error, means the backend is reachable.
      setBackend({ kind: 'ok' })
    } catch (error) {
      assistantMessage = {
        id: uid(),
        role: 'assistant',
        content: '',
        requestError: error instanceof Error ? error.message : 'The request failed.',
        createdAt: timeNow(),
      }
    }
    appendMessage(targetId, assistantMessage)
    setSelectedRefId(referencesOf(assistantMessage)[0]?.id ?? null)
    setThinkingId(null)
    setThinkingSince(null)
    scrollToBottom()
  }

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-background text-foreground">
      {sidebarOpen && (
        <ConversationSidebar
          conversations={conversations}
          activeId={activeId}
          search={search}
          onSearchChange={setSearch}
          onSelect={selectConversation}
          onNewChat={startNewChat}
        />
      )}

      <div className="relative flex min-w-0 flex-1">
        <main className="flex min-w-0 flex-1 flex-col">
          <ChatHeader
            title={active?.title ?? 'New conversation'}
            theme={theme}
            language={language}
            sidebarOpen={sidebarOpen}
            referencesOpen={referencesOpen}
            onToggleSidebar={() => setSidebarOpen((v) => !v)}
            onNewChat={startNewChat}
            onToggleTheme={toggleTheme}
            onLanguageChange={setLanguage}
            onToggleReferences={() => setReferencesOpen((v) => !v)}
          />

          <div ref={scrollRef} className="flex flex-1 flex-col overflow-y-auto">
            {active && active.messages.length > 0 ? (
              <MessageList
                messages={active.messages}
                thinking={thinkingId === active.id}
                thinkingSince={thinkingSince}
                selectedRefId={selectedRefId}
                onCite={openReference}
              />
            ) : (
              <WelcomeScreen onPick={sendMessage} disabled={thinkingId !== null} />
            )}
          </div>

          <ChatComposer
            value={input}
            disabled={thinkingId !== null}
            busyElsewhere={thinkingId !== null && thinkingId !== activeId}
            backend={backend}
            onChange={setInput}
            onSubmit={() => sendMessage(input)}
          />
        </main>

        {referencesOpen && (
          <ReferencesPanel
            references={activeReferences}
            selectedId={selectedRefId}
            onSelect={setSelectedRefId}
            onClose={() => setReferencesOpen(false)}
          />
        )}
      </div>
    </div>
  )
}
