import { Stethoscope } from 'lucide-react'
import { cn } from '@/lib/utils'

export function BrandLogo({ className, compact = false }: { className?: string; compact?: boolean }) {
  return (
    <div className={cn('flex items-center gap-2.5', className)}>
      <div className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm shadow-primary/30">
        <Stethoscope className="size-5" aria-hidden="true" />
      </div>
      {!compact && (
        <div className="flex flex-col leading-none">
          <span className="text-sm font-semibold tracking-[0.18em]">STETHOSCOPE</span>
          <span className="mt-1 text-[11px] text-muted-foreground">Medical AI RAG Assistant</span>
        </div>
      )}
    </div>
  )
}
