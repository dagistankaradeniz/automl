import { useEffect, type ReactNode } from 'react'

type Size = 'sm' | 'md' | 'lg' | 'xl' | '2xl' | '3xl'

const SIZES: Record<Size, string> = {
  sm: 'max-w-sm',
  md: 'max-w-md',
  lg: 'max-w-lg',
  xl: 'max-w-2xl',
  '2xl': 'max-w-4xl',
  '3xl': 'max-w-5xl',
}

interface DialogProps {
  open: boolean
  onClose: () => void
  title?: string
  subtitle?: string
  icon?: ReactNode
  size?: Size
  children: ReactNode
  footer?: ReactNode
  closeOnBackdrop?: boolean
}

/**
 * Shared modal shell: backdrop, ESC-to-close, scroll lock, consistent header
 * (icon + title + close button) and an optional pinned footer for actions.
 * Used for both "configure & submit" forms (Training, Predictions, Drift,
 * API Keys, Schedules, Projects) and confirmation prompts.
 */
export default function Dialog({
  open, onClose, title, subtitle, icon, size = 'md', children, footer, closeOnBackdrop = true,
}: DialogProps) {
  useEffect(() => {
    if (!open) return
    document.body.style.overflow = 'hidden'
    const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', handler)
    return () => {
      document.body.style.overflow = ''
      window.removeEventListener('keydown', handler)
    }
  }, [open, onClose])

  if (!open) return null

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/50 backdrop-blur-sm animate-in fade-in duration-150"
      onClick={closeOnBackdrop ? onClose : undefined}
    >
      <div
        className={`bg-white dark:bg-slate-800 rounded-xl shadow-2xl border border-slate-200 dark:border-slate-700 w-full ${SIZES[size]} max-h-[90vh] flex flex-col overflow-hidden transition-colors animate-in zoom-in-95 slide-in-from-bottom-2 duration-200`}
        onClick={e => e.stopPropagation()}
      >
        {(title || icon) && (
          <div className="flex items-start justify-between gap-3 px-6 py-4 border-b border-slate-100 dark:border-slate-700 flex-shrink-0">
            <div className="flex items-center gap-3 min-w-0">
              {icon && (
                <div className="w-9 h-9 rounded-lg bg-brand-50 dark:bg-brand-900/30 flex items-center justify-center flex-shrink-0 text-brand-600 dark:text-brand-400">
                  {icon}
                </div>
              )}
              <div className="min-w-0">
                {title && <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100 truncate">{title}</h2>}
                {subtitle && <p className="text-xs text-slate-400 dark:text-slate-500 truncate">{subtitle}</p>}
              </div>
            </div>
            <button
              onClick={onClose}
              className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 dark:hover:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 transition-colors flex-shrink-0"
              aria-label="Close"
            >
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
        )}
        <div className="flex-1 overflow-y-auto px-6 py-5">
          {children}
        </div>
        {footer && (
          <div className="flex justify-end gap-3 px-6 py-4 border-t border-slate-100 dark:border-slate-700 flex-shrink-0">
            {footer}
          </div>
        )}
      </div>
    </div>
  )
}
