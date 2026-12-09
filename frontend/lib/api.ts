// Client for the STETHOSCOPE FastAPI backend (api/main.py).
// The base URL comes from NEXT_PUBLIC_API_BASE_URL (see .env.example).

import type { ChatResponse, HealthResponse } from './types'

const DEFAULT_API_BASE_URL = 'http://localhost:8000'

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL || DEFAULT_API_BASE_URL).replace(/\/+$/, '')

// A CPU answer takes several minutes (first question also loads the models),
// so the browser waits up to 15 minutes before giving up.
const CHAT_TIMEOUT_MS = 15 * 60 * 1000
const HEALTH_TIMEOUT_MS = 15000

/** A request that produced no pipeline result (network, timeout, busy, invalid input). */
export class ApiError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    return await fetch(url, { ...init, signal: controller.signal })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      const waited =
        timeoutMs >= 60000 ? `${Math.round(timeoutMs / 60000)} minutes` : `${Math.round(timeoutMs / 1000)} seconds`
      throw new ApiError(
        `No response from the backend after ${waited}. It may still be busy; check the backend console.`,
      )
    }
    throw new ApiError(
      `Cannot reach the STETHOSCOPE backend at ${API_BASE_URL}. Check that the FastAPI server is running.`,
    )
  } finally {
    clearTimeout(timer)
  }
}

function detailOf(body: unknown): string | null {
  if (body && typeof body === 'object' && 'detail' in body) {
    const detail = (body as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown }
      if (typeof first?.msg === 'string') return first.msg.replace(/^Value error, /, '')
    }
  }
  return null
}

/**
 * Send one question to POST /api/chat.
 * Resolves with the pipeline result for generated answers, refusals and pipeline
 * system errors (HTTP 503 carries a structured result); throws ApiError otherwise.
 */
export async function askQuestion(question: string): Promise<ChatResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/api/chat`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    },
    CHAT_TIMEOUT_MS,
  )

  let body: unknown = null
  try {
    body = await response.json()
  } catch {
    // Non-JSON body; handled below.
  }

  if (response.ok || response.status === 503) {
    if (body && typeof body === 'object' && 'status' in body && 'answer' in body) {
      return body as ChatResponse
    }
    throw new ApiError(`Unexpected response from the backend (HTTP ${response.status}).`)
  }
  if (response.status === 422) {
    throw new ApiError(detailOf(body) ?? 'The question is empty or invalid.')
  }
  if (response.status === 429) {
    throw new ApiError(detailOf(body) ?? 'The backend is busy with another question. Please wait and try again.')
  }
  throw new ApiError(detailOf(body) ?? `The backend returned HTTP ${response.status}.`)
}

/** Read GET /api/health; throws ApiError when the backend cannot be reached. */
export async function getHealth(): Promise<HealthResponse> {
  const response = await fetchWithTimeout(`${API_BASE_URL}/api/health`, { method: 'GET' }, HEALTH_TIMEOUT_MS)
  if (!response.ok) throw new ApiError(`Health check failed (HTTP ${response.status}).`)
  return (await response.json()) as HealthResponse
}
