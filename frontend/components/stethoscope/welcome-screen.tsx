import { ArrowUpRight, BookMarked, Quote, ShieldCheck, Stethoscope } from 'lucide-react'
import { SUGGESTED_QUESTIONS } from '@/lib/mock-data'

const FEATURES = [
  { icon: BookMarked, title: 'Grounded answers', text: 'Responses built from your indexed medical library.' },
  { icon: Quote, title: 'Every claim cited', text: 'Inline markers link to the exact source passage.' },
  { icon: ShieldCheck, title: 'Verify at a glance', text: 'Highlighted excerpts with page and section.' },
]

export function WelcomeScreen({ onPick }: { onPick: (question: string) => void }) {
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col items-center justify-center px-6 py-12 text-center">
      <div className="flex size-14 items-center justify-center rounded-2xl bg-accent text-accent-foreground ring-1 ring-primary/20">
        <Stethoscope className="size-7" aria-hidden="true" />
      </div>
      <h2 className="mt-6 text-balance text-3xl font-semibold tracking-tight">
        How can I help with your medical research?
      </h2>
      <p className="mt-3 max-w-xl text-pretty leading-relaxed text-muted-foreground">
        Ask a clinical question and STETHOSCOPE will answer using retrieved passages from your
        document library, with citations you can inspect.
      </p>

      <div className="mt-10 grid w-full gap-3 sm:grid-cols-2">
        {SUGGESTED_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => onPick(q)}
            className="group flex items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3.5 text-left text-sm transition-colors hover:border-primary/40 hover:bg-accent/50"
          >
            <span>{q}</span>
            <ArrowUpRight
              className="size-4 shrink-0 text-muted-foreground transition-colors group-hover:text-primary"
              aria-hidden="true"
            />
          </button>
        ))}
      </div>

      <ul className="mt-10 grid w-full gap-6 border-t border-border pt-8 sm:grid-cols-3">
        {FEATURES.map((f) => (
          <li key={f.title} className="flex flex-col items-center gap-2">
            <f.icon className="size-5 text-primary" aria-hidden="true" />
            <span className="text-sm font-medium">{f.title}</span>
            <span className="text-xs leading-relaxed text-muted-foreground">{f.text}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
