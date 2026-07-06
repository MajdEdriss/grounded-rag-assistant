import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  askQuestion,
  deleteDocument,
  getHealth,
  listDocuments,
  uploadDocument,
  type Citation,
  type DocumentInfo,
  type Health,
  type QueryResponse,
} from './api'

const EXAMPLES = [
  'What is this document about?',
  'Summarize the key points.',
  'What are the main figures or dates?',
]

type Theme = 'light' | 'dark'
type Turn = {
  id: number
  question: string
  status: 'loading' | 'done' | 'error'
  result?: QueryResponse
  error?: string
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem('theme') as Theme) || 'light')
  const [docs, setDocs] = useState<DocumentInfo[]>([])
  const [docsReady, setDocsReady] = useState(false)
  const [scope, setScope] = useState<Set<number>>(new Set())
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const [health, setHealth] = useState<Health | null>(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('theme', theme)
  }, [theme])

  const reloadDocs = () => {
    listDocuments()
      .then(setDocs)
      .catch(() => {})
      .finally(() => setDocsReady(true))
  }
  useEffect(reloadDocs, [])
  useEffect(() => {
    getHealth().then(setHealth).catch(() => {})
  }, [])

  useEffect(() => {
    const el = document.getElementById('conversation')
    if (el) el.scrollTop = el.scrollHeight
  }, [turns])

  const toggleScope = (id: number) =>
    setScope((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  const askOpts = () => ({
    documentIds: scope.size ? [...scope] : undefined,
  })

  const runQuery = async (q: string) => {
    const query = q.trim()
    if (!query || busy) return
    const id = Date.now()
    setTurns((t) => [...t, { id, question: query, status: 'loading' }])
    setQuestion('')
    setBusy(true)
    try {
      const result = await askQuestion(query, askOpts())
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, status: 'done', result } : x)))
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, status: 'error', error: message } : x)))
    } finally {
      setBusy(false)
    }
  }

  const regenerate = async (turn: Turn) => {
    if (busy) return
    setBusy(true)
    setTurns((t) =>
      t.map((x) => (x.id === turn.id ? { ...x, status: 'loading', result: undefined, error: undefined } : x)),
    )
    try {
      const result = await askQuestion(turn.question, askOpts())
      setTurns((t) => t.map((x) => (x.id === turn.id ? { ...x, status: 'done', result } : x)))
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      setTurns((t) => t.map((x) => (x.id === turn.id ? { ...x, status: 'error', error: message } : x)))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="app">
      <Sidebar
        docs={docs}
        ready={docsReady}
        scope={scope}
        onToggle={toggleScope}
        onUploaded={reloadDocs}
        onNewChat={() => setTurns([])}
        theme={theme}
        onTheme={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
        health={health}
      />
      <main className="main">
        <div className="conversation" id="conversation">
          {turns.length === 0 ? (
            <EmptyState hasDocs={docs.length > 0} ready={docsReady} onExample={runQuery} />
          ) : (
            turns.map((t) => <TurnView key={t.id} turn={t} onRegenerate={regenerate} />)
          )}
        </div>

        <Composer
          question={question}
          setQuestion={setQuestion}
          onSubmit={() => runQuery(question)}
          busy={busy}
          scopeCount={scope.size}
          totalDocs={docs.length}
          onClearScope={() => setScope(new Set())}
        />
      </main>
    </div>
  )
}

function Sidebar({
  docs,
  ready,
  scope,
  onToggle,
  onUploaded,
  onNewChat,
  theme,
  onTheme,
  health,
}: {
  docs: DocumentInfo[]
  ready: boolean
  scope: Set<number>
  onToggle: (id: number) => void
  onUploaded: () => void
  onNewChat: () => void
  theme: Theme
  onTheme: () => void
  health: Health | null
}) {
  const [phase, setPhase] = useState<'idle' | 'uploading' | 'processing'>('idle')
  const [progress, setProgress] = useState(0)
  const [err, setErr] = useState<string | null>(null)
  const busy = phase !== 'idle'

  const onFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setErr(null)
    setProgress(0)
    setPhase('uploading')
    try {
      await uploadDocument(file, (fraction) => {
        setProgress(fraction)
        if (fraction >= 1) setPhase('processing')
      })
      onUploaded()
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setPhase('idle')
      setProgress(0)
    }
  }

  const remove = async (id: number, name: string) => {
    if (!window.confirm(`Remove "${name}"? This deletes the document and its chunks.`)) return
    setErr(null)
    try {
      await deleteDocument(id)
      onUploaded()
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    }
  }

  return (
    <aside className="sidebar">
      <div className="side__brand">
        <span className="logo" aria-hidden="true" />
        <span className="side__brandtext">
          <span className="wordmark">G.R.A</span>
          <span className="side__sub">Grounded RAG Assistant</span>
        </span>
      </div>

      <div className="side__actions">
        <label className={busy ? 'btn-primary btn-primary--busy' : 'btn-primary'}>
          <input type="file" accept=".txt,.md,.pdf" onChange={onFile} disabled={busy} hidden />
          {busy ? <span className="spinner" aria-hidden="true" /> : <UploadIcon />}
          {phase === 'processing' ? 'Processing…' : phase === 'uploading' ? 'Uploading…' : 'Upload'}
        </label>
        <button className="btn-round" onClick={onNewChat} title="New chat (clear conversation)" aria-label="New chat">
          <NewChatIcon />
        </button>
      </div>
      {busy && (
        <div className={phase === 'processing' ? 'uprogress uprogress--indet' : 'uprogress'}>
          <div
            className="uprogress__fill"
            style={phase === 'uploading' ? { width: `${Math.round(progress * 100)}%` } : undefined}
          />
        </div>
      )}
      {err && <p className="docs__err">{err}</p>}

      <div className="side__label">
        <span>Documents</span>
        {docs.length > 0 && <span className="side__count">{docs.length}</span>}
      </div>

      <ul className="doclist">
        {docs.map((d) => (
          <li key={d.id} className={scope.has(d.id) ? 'doc doc--sel' : 'doc'}>
            <button
              type="button"
              className="doc__pick"
              onClick={() => onToggle(d.id)}
              aria-pressed={scope.has(d.id)}
              title="Search only the selected documents"
            >
              <span className="doc__icon" aria-hidden="true">
                {scope.has(d.id) ? <CheckIcon /> : <FileIcon />}
              </span>
              <span className="doc__main">
                <span className="doc__name">{d.name}</span>
                <span className="doc__meta">
                  {d.type.toUpperCase()} · {d.chunks} chunk{d.chunks === 1 ? '' : 's'} · {fmtDate(d.created_at)}
                </span>
              </span>
            </button>
            <button className="doc__x" onClick={() => remove(d.id, d.name)} aria-label={`Remove ${d.name}`}>
              <TrashIcon />
            </button>
          </li>
        ))}
      </ul>
      {ready && docs.length === 0 && <p className="side__empty">No documents yet</p>}
      {docs.length > 0 && <p className="side__hint">Click documents to search only those.</p>}

      <div className="side__foot">
        <button className="foot__theme" onClick={onTheme}>
          {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
          <span>{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
        </button>
        {health && (
          <div className="foot__provider" title="Active provider and model">
            <span className="foot__dot" aria-hidden="true" />
            {health.provider} · {health.chat_model}
          </div>
        )}
      </div>
    </aside>
  )
}

function Composer({
  question,
  setQuestion,
  onSubmit,
  busy,
  scopeCount,
  totalDocs,
  onClearScope,
}: {
  question: string
  setQuestion: (v: string) => void
  onSubmit: () => void
  busy: boolean
  scopeCount: number
  totalDocs: number
  onClearScope: () => void
}) {
  const taRef = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    const el = taRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight + 2, 180)}px`
  }, [question])

  return (
    <div className="composer">
      <div className="composer__opts">
        <span className="scope">
          {scopeCount === 0 ? (
            `Searching all ${totalDocs} document${totalDocs === 1 ? '' : 's'}`
          ) : (
            <>
              Searching {scopeCount} selected
              <button className="scope__clear" onClick={onClearScope}>
                clear
              </button>
            </>
          )}
        </span>
      </div>
      <form
        className="pill"
        onSubmit={(e) => {
          e.preventDefault()
          onSubmit()
        }}
      >
        <textarea
          ref={taRef}
          className="pill__input"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              onSubmit()
            }
          }}
          placeholder="What's in your mind?…"
          rows={1}
          aria-label="Question"
        />
        <button className="pill__send" type="submit" disabled={busy || !question.trim()} aria-label="Send">
          {busy ? <span className="spinner spinner--on-accent" aria-hidden="true" /> : <SendIcon />}
        </button>
      </form>
    </div>
  )
}

function TurnView({ turn, onRegenerate }: { turn: Turn; onRegenerate: (t: Turn) => void }) {
  return (
    <div className="turn">
      <Message role="user" name="You">
        <p className="msg__text">{turn.question}</p>
      </Message>
      <Message role="assistant" name="G.R.A">
        {turn.status === 'loading' && <AnswerSkeleton />}
        {turn.status === 'error' && (
          <div className="alert" role="alert">
            {turn.error}
          </div>
        )}
        {turn.status === 'done' && turn.result && (
          <AnswerContent result={turn.result} onRegenerate={() => onRegenerate(turn)} />
        )}
      </Message>
    </div>
  )
}

function Message({
  role,
  name,
  children,
}: {
  role: 'user' | 'assistant'
  name: string
  children: ReactNode
}) {
  return (
    <div className={`msg msg--${role}`}>
      <div className="msg__avatar" aria-hidden="true">
        {role === 'user' ? <UserIcon /> : <span className="logo logo--sm" />}
      </div>
      <div className="msg__body">
        <div className="msg__name">{name}</div>
        {children}
      </div>
    </div>
  )
}

function AnswerContent({ result, onRegenerate }: { result: QueryResponse; onRegenerate: () => void }) {
  const refused = !result.found
  return (
    <>
      <FaithfulnessBadge
        score={result.faithfulness_score}
        refused={refused}
        evaluated={result.faithfulness_evaluated}
      />
      <p className={refused ? 'msg__text msg__text--muted' : 'msg__text'}>
        {refused ? result.answer : renderCitations(result.answer)}
      </p>
      {result.unsupported.length > 0 && (
        <div className="unsupported">
          <span className="unsupported__label">Not backed by the sources:</span>
          <ul>
            {result.unsupported.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ul>
        </div>
      )}
      <SourcesInline result={result} />
      <div className="actions">
        <CopyButton text={result.answer} />
        <button className="act" onClick={onRegenerate}>
          <RegenIcon />
          Regenerate
        </button>
      </div>
    </>
  )
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      // clipboard blocked; ignore
    }
  }
  return (
    <button className="act" onClick={copy}>
      {copied ? <CheckIcon /> : <CopyIcon />}
      {copied ? 'Copied' : 'Copy'}
    </button>
  )
}

function FaithfulnessBadge({
  score,
  refused,
  evaluated,
}: {
  score: number
  refused: boolean
  evaluated: boolean
}) {
  if (refused) {
    return (
      <div className="faith faith--muted">
        <span className="faith__dot" aria-hidden="true" />
        <span className="faith__label">Not in documents</span>
      </div>
    )
  }
  if (!evaluated) {
    return (
      <div className="faith faith--muted" title="The faithfulness check could not run for this answer">
        <span className="faith__dot" aria-hidden="true" />
        <span className="faith__label">Not verified</span>
      </div>
    )
  }
  const tier = score >= 0.999 ? 'good' : score >= 0.5 ? 'warn' : 'bad'
  const label = tier === 'good' ? 'Grounded' : tier === 'warn' ? 'Partly grounded' : 'Weak grounding'
  return (
    <div className={`faith faith--${tier}`}>
      <span className="faith__dot" aria-hidden="true" />
      <span className="faith__label">{label}</span>
      <span className="faith__score">{Math.round(score * 100)}%</span>
    </div>
  )
}

function SourcesInline({ result }: { result: QueryResponse }) {
  const cited = citedIds(result.answer)
  const shown = result.sources.filter((s) => cited.has(s.citation_id))
  if (shown.length === 0) return null
  return (
    <div className="srclist">
      <span className="srclist__title">Sources</span>
      {shown.map((s) => (
        <SourceRow key={s.citation_id} source={s} />
      ))}
    </div>
  )
}

const SOURCE_PREVIEW_MAX = 160

function SourceRow({ source }: { source: Citation }) {
  const [open, setOpen] = useState(false)
  const text = source.content.replace(/\s+/g, ' ').trim()
  const isLong = text.length > SOURCE_PREVIEW_MAX
  const body = open || !isLong ? text : text.slice(0, SOURCE_PREVIEW_MAX).trimEnd() + '…'
  return (
    <div className={open ? 'src src--open' : 'src'}>
      <div className="src__head">
        <span className="src__id">[{source.citation_id}]</span>
        <span className="src__doc">{source.document_name}</span>
        {source.page != null && <span className="src__page">p. {source.page}</span>}
        <span className="src__match" title="Similarity of this passage to your question">
          {Math.round(source.similarity * 100)}% match
        </span>
      </div>
      <p className="src__text">{body}</p>
      {isLong && (
        <button className="src__more" onClick={() => setOpen((v) => !v)}>
          {open ? 'Show less' : 'Show more'}
        </button>
      )}
    </div>
  )
}

function AnswerSkeleton() {
  return (
    <div aria-hidden="true">
      <div className="skel skel--badge" />
      <div className="skel skel--line" />
      <div className="skel skel--line" style={{ width: '86%' }} />
      <div className="skel skel--line" style={{ width: '62%' }} />
    </div>
  )
}

function EmptyState({
  hasDocs,
  ready,
  onExample,
}: {
  hasDocs: boolean
  ready: boolean
  onExample: (q: string) => void
}) {
  if (!ready) return null
  if (!hasDocs) {
    return (
      <div className="empty">
        <span className="empty__logo logo" aria-hidden="true" />
        <p className="empty__title">Upload a document to get started</p>
        <p className="empty__hint">
          Add a .txt, .md, or .pdf in the sidebar, then ask a question. Answers come only from what
          you upload, with citations you can verify.
        </p>
      </div>
    )
  }
  return (
    <div className="empty">
      <span className="empty__logo logo" aria-hidden="true" />
      <p className="empty__title">Ask a question about your documents</p>
      <div className="examples">
        {EXAMPLES.map((ex) => (
          <button className="example" key={ex} onClick={() => onExample(ex)}>
            {ex}
          </button>
        ))}
      </div>
    </div>
  )
}

function citedIds(answer: string): Set<number> {
  const ids = new Set<number>()
  for (const match of answer.matchAll(/\[(\d+)\]/g)) ids.add(Number(match[1]))
  return ids
}

function renderCitations(text: string): ReactNode[] {
  return text.split(/(\[\d+\])/g).map((part, i) =>
    /^\[\d+\]$/.test(part) ? (
      <span key={i} className="cite">
        {part}
      </span>
    ) : (
      <span key={i}>{part}</span>
    ),
  )
}

function fmtDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

/* --- inline icons --- */

function MoonIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
    </svg>
  )
}
function SunIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M19 5l-1.5 1.5M6.5 17.5 5 19" />
    </svg>
  )
}
function UploadIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M12 16V4M8 8l4-4 4 4M4 20h16" />
    </svg>
  )
}
function NewChatIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9">
      <path d="M12 20h9" />
      <path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z" />
    </svg>
  )
}
function FileIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <path d="M14 2v6h6" />
    </svg>
  )
}
function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
      <path d="M5 12l5 5L20 6" />
    </svg>
  )
}
function TrashIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14" />
    </svg>
  )
}
function SendIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M4 12l16-8-6 16-3-7-7-1z" />
    </svg>
  )
}
function UserIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="8" r="4" />
      <path d="M4 21c0-4 4-6 8-6s8 2 8 6" />
    </svg>
  )
}
function CopyIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15V5a2 2 0 0 1 2-2h10" />
    </svg>
  )
}
function RegenIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
      <path d="M21 12a9 9 0 1 1-3-6.7M21 4v4h-4" />
    </svg>
  )
}
