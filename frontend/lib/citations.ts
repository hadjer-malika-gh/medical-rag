import type { ChatResponse } from './types'

// "[S1]" or a group such as "[S1, S3]" / "[S1; S2]" (same pattern as the backend).
const CITATION_GROUP = /\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]/g
const CITATION_ID = /S\d+/g

/**
 * Renumber citations in order of first appearance in the answer (S1, S2, S3...).
 *
 * The backend numbers passages by retrieval rank, so an answer can cite [S1]
 * and [S3] with no [S2]. This only changes the labels shown to the reader:
 * every citation still points to the same passage, and the sources are listed
 * in the new order.
 */
export function renumberCitations(response: ChatResponse): ChatResponse {
  const newId = new Map<string, string>()
  const assign = (id: string) => {
    if (!newId.has(id)) newId.set(id, `S${newId.size + 1}`)
    return newId.get(id)!
  }

  for (const group of response.answer.match(CITATION_GROUP) ?? []) {
    for (const id of group.match(CITATION_ID) ?? []) assign(id)
  }
  // Sources the answer does not cite keep a number too, after the cited ones.
  for (const source of response.sources) assign(source.evidence_id)
  for (const id of response.citations) assign(id)

  const answer = response.answer.replace(CITATION_GROUP, (group) =>
    group.replace(CITATION_ID, (id) => newId.get(id) ?? id),
  )
  const order = (id: string) => Number(id.slice(1))
  const sources = response.sources
    .map((source) => ({ ...source, evidence_id: newId.get(source.evidence_id) ?? source.evidence_id }))
    .sort((a, b) => order(a.evidence_id) - order(b.evidence_id))
  const citations = response.citations.map((id) => newId.get(id) ?? id)

  return { ...response, answer, sources, citations }
}
