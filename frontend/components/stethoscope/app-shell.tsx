'use client'

import { useRef, useState } from 'react'
import {
  CONVERSATIONS,
  REFERENCES,
  buildMockAnswer,
  type Conversation,
  type Message,
} from '@/lib/mock-data'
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

export function AppShell() {
  const [conversations, setConversations] = useState<Conversation[]>(CONVERSATIONS)
  const [activeId, setActiveId] = useState<string | null>(CONVERSATIONS[0].id)
  const [search, setSearch] = useState('')
  const [input, setInput] = useState('')
  const [thinkingId, setThinkingId] = useState<string | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [referencesOpen, setReferencesOpen] = useState(true)
  const [selectedRefId, setSelectedRefId] = useState<string | null>(REFERENCES[0].id)
  const [theme, setTheme] = useState<'light' | 'dark'>('dark')
  const [language, setLanguage] = useState('en')
  const scrollRef = useRef<HTMLDivElement>(null)

  const active = conversations.find((c) => c.id === activeId) ?? null
  const lastAssistant = active?.messages.findLast((m) => m.role === 'assistant')
  const activeReferences = REFERENCES.filter((r) => lastAssistant?.referenceIds?.includes(r.id))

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
    const firstRef = convo?.messages.findLast((m) => m.role === 'assistant')?.referenceIds?.[0]
    setSelectedRefId(firstRef ?? null)
  }

  const openReference = (refId: string) => {
    setSelectedRefId(refId)
    setReferencesOpen(true)
  }

  const sendMessage = (text: string) => {
    const question = text.trim()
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
      const id = convoId
      setConversations((prev) =>
        prev.map((c) => (c.id === id ? { ...c, messages: [...c.messages, userMessage] } : c)),
      )
    }

    setInput('')
    setThinkingId(convoId)
    scrollToBottom()

    const targetId = convoId
    window.setTimeout(() => {
      const answer = buildMockAnswer(question)
      const assistantMessage: Message = {
        id: uid(),
        role: 'assistant',
        content: answer.content,
        referenceIds: answer.referenceIds,
        createdAt: timeNow(),
      }
      setConversations((prev) =>
        prev.map((c) =>
          c.id === targetId ? { ...c, messages: [...c.messages, assistantMessage] } : c,
        ),
      )
      setSelectedRefId(answer.referenceIds[0] ?? null)
      setThinkingId(null)
      scrollToBottom()
    }, 1200)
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
                selectedRefId={selectedRefId}
                onCite={openReference}
              />
            ) : (
              <WelcomeScreen onPick={sendMessage} />
            )}
          </div>

          <ChatComposer
            value={input}
            disabled={thinkingId !== null}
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
