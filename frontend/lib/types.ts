// Types shared by the chat interface. The API types mirror api/schemas.py.

export type EvidenceStatus = 'SUFFICIENT' | 'PARTIAL' | 'INSUFFICIENT'
export type PipelineStatus = 'generated' | 'refused' | 'error'
export type RefusalReason = 'personal_diagnosis' | 'personal_dosing' | 'insufficient_evidence'

/** One evidence passage cited in an answer, with its real index metadata. */
export interface Source {
  evidence_id: string
  document: string | null
  source_type: string | null
  page: number | string | null
  disease: string | null
  category: string | null
  chunk_id: string | null
  text: string | null
}

export interface AspectValidation {
  outcome: string
  requested: string[]
  covered: string[]
  missing: string[]
}

/** Response of POST /api/chat. */
export interface ChatResponse {
  question: string
  answer: string
  status: PipelineStatus
  evidence_status: EvidenceStatus | null
  stage: string
  refusal_reason: RefusalReason | null
  citations: string[]
  sources: Source[]
  aspect_validation: AspectValidation | null
  timings: Record<string, number>
  total_seconds: number
  generation_attempts: number | null
}

/** Response of GET /api/health. */
export interface HealthResponse {
  status: 'ok' | 'degraded'
  database: { ok: boolean; path: string | null; detail: string | null }
  llm: { provider: string; model: string; reachable: boolean | null; detail: string | null }
}

export type Role = 'user' | 'assistant'

export interface Message {
  id: string
  role: Role
  content: string
  createdAt: string
  /** The backend result for assistant messages that reached the pipeline. */
  response?: ChatResponse
  /** Set when the request itself failed (network, timeout, busy, invalid input). */
  requestError?: string
}

export interface Conversation {
  id: string
  title: string
  date: string
  group: 'Today' | 'Yesterday' | 'Previous 7 days' | 'Older'
  messages: Message[]
}

/** A cited source as shown in the references panel (unique per message). */
export interface Reference extends Source {
  id: string
  messageId: string
}
