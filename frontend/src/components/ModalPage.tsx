import { useEffect, useCallback } from 'react'
import { useNavigate, useLocation } from 'react-router-dom'
import { useBackgroundNavigate } from '../useBackgroundNavigate'

const LABELS: Record<string, string> = {
  projects: 'Projects',
  datasets: 'Dataset',
  eda: 'EDA',
  training: 'Training',
  leaderboard: 'Leaderboard',
  predictions: 'Predictions',
  drift: 'Drift Monitoring',
  'api-keys': 'API Keys',
  schedules: 'Scheduled Retraining',
}

interface Crumb {
  label: string
  to?: string
}

function getCrumbs(pathname: string): Crumb[] {
  const segments = pathname.split('/').filter(Boolean)
  const crumbs: Crumb[] = [{ label: 'Projects', to: '/' }]

  if (segments[0] === 'projects' && segments[1]) {
    crumbs.push({ label: 'Project', to: `/projects/${segments[1]}` })
  }
  if (segments.length >= 4 && segments[2] === 'datasets' && segments[3]) {
    crumbs.push({ label: 'Dataset', to: `/projects/${segments[1]}/datasets/${segments[3]}` })
    if (segments[4]) {
      crumbs.push({ label: LABELS[segments[4]] || segments[4] })
    }
  }
  if (segments.length >= 3 && segments[2] === 'leaderboard') {
    crumbs.push({ label: 'Leaderboard' })
  }
  if (segments.length >= 5 && segments[2] === 'models' && segments[3]) {
    crumbs.push({ label: 'Model' })
    if (segments[4]) {
      crumbs.push({ label: LABELS[segments[4]] || segments[4] })
    }
  }
  if (segments.length >= 3 && segments[2] === 'api-keys') {
    crumbs.push({ label: 'API Keys' })
  }
  if (segments.length >= 3 && segments[2] === 'schedules') {
    crumbs.push({ label: 'Scheduled Retraining' })
  }
  return crumbs
}

export default function ModalPage({ children }: { children: React.ReactNode }) {
  const navigate = useNavigate()
  const location = useLocation()
  const bgNavigate = useBackgroundNavigate()
  const crumbs = getCrumbs(location.pathname)

  const close = useCallback(() => navigate(-1), [navigate])

  useEffect(() => {
    document.body.style.overflow = 'hidden'
    const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') close() }
    window.addEventListener('keydown', handler)
    return () => {
      document.body.style.overflow = ''
      window.removeEventListener('keydown', handler)
    }
  }, [close])

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center pt-16 sm:pt-24 animate-in fade-in duration-200">
      <div className="fixed inset-0 bg-black/50 backdrop-blur-sm" onClick={close} />
      <div className="relative bg-white dark:bg-slate-800 rounded-t-xl sm:rounded-xl shadow-2xl w-full max-w-5xl mx-0 sm:mx-4 max-h-[85vh] flex flex-col overflow-hidden transition-colors animate-in slide-in-from-bottom-4 duration-200">
        <div className="flex items-center justify-between px-6 py-3 border-b border-slate-200 dark:border-slate-700 flex-shrink-0 min-h-[52px]">
          <nav className="flex items-center gap-1.5 text-sm">
            {crumbs.map((crumb, i) => (
              <span key={i} className="flex items-center gap-1.5">
                {i > 0 && (
                  <svg className="w-3.5 h-3.5 text-slate-400 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M8.25 4.5l7.5 7.5-7.5 7.5" />
                  </svg>
                )}
                {(() => { const to = crumb.to; return to ? (
                  <button
                    onClick={(e) => {
                      e.stopPropagation()
                      if (to === '/') {
                        navigate('/', { replace: true, state: {} })
                      } else {
                        bgNavigate(to)
                      }
                    }}
                    className="text-slate-500 dark:text-slate-400 hover:text-brand-600 dark:hover:text-brand-400 transition-colors px-1.5 py-0.5 rounded hover:bg-slate-100 dark:hover:bg-slate-700"
                  >
                    {crumb.label}
                  </button>
                ) : (
                  <span className="text-slate-900 dark:text-slate-100 font-medium px-1">{crumb.label}</span>
                ); })()}
              </span>
            ))}
          </nav>
          <button
            onClick={close}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 dark:hover:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 transition-colors flex-shrink-0"
            aria-label="Close"
          >
            <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-6">
          {children}
        </div>
      </div>
    </div>
  )
}
