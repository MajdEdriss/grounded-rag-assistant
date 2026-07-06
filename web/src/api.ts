// Thin client for the Grounded RAG API. The API runs separately (uvicorn on
// :8000) and allows this origin via CORS.

// Configurable for preview / LAN / deployment; defaults to the local API.
const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

export interface Citation {
  citation_id: number
  document_name: string
  page: number | null
  char_start: number
  char_end: number
  content: string
  similarity: number
}

export interface DocumentInfo {
  id: number
  name: string
  type: string
  chunks: number
  created_at: string
}

export interface AskOptions {
  documentIds?: number[]
}

export interface QueryResponse {
  answer: string
  found: boolean
  faithfulness_score: number
  faithfulness_evaluated: boolean
  unsupported: string[]
  sources: Citation[]
}

export interface IngestResponse {
  document: string
  chunks: number
  already_existed: boolean
}

export async function askQuestion(question: string, opts?: AskOptions): Promise<QueryResponse> {
  const body: Record<string, unknown> = { question }
  if (opts?.documentIds && opts.documentIds.length > 0) body.document_ids = opts.documentIds
  const res = await fetch(`${API_BASE}/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    // The API returns { detail: "..." } on errors; surface it.
    const detail = await res.json().catch(() => null)
    throw new Error(detail?.detail ?? `Request failed (${res.status})`)
  }
  return res.json()
}

// Uses XMLHttpRequest (not fetch) so we can report upload progress. `onProgress`
// receives a fraction in [0, 1] during the file transfer. After it reaches 1 the
// server is still embedding + storing, so the caller shows a "processing" state.
export function uploadDocument(
  file: File,
  onProgress?: (fraction: number) => void,
): Promise<IngestResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/ingest`)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText))
        } catch {
          reject(new Error('Unexpected response from server'))
        }
      } else {
        let message = `Upload failed (${xhr.status})`
        try {
          message = JSON.parse(xhr.responseText).detail ?? message
        } catch {
          // keep the default message
        }
        reject(new Error(message))
      }
    }
    xhr.onerror = () => reject(new Error('Network error during upload'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export interface Health {
  status: string
  provider: string
  embedding_model: string
  chat_model: string
}

export async function getHealth(): Promise<Health> {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) throw new Error(`Health check failed (${res.status})`)
  return res.json()
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch(`${API_BASE}/documents`)
  if (!res.ok) throw new Error(`Could not load documents (${res.status})`)
  return res.json()
}

export async function deleteDocument(id: number): Promise<void> {
  const res = await fetch(`${API_BASE}/documents/${id}`, { method: 'DELETE' })
  if (!res.ok) {
    const detail = await res.json().catch(() => null)
    throw new Error(detail?.detail ?? `Delete failed (${res.status})`)
  }
}
