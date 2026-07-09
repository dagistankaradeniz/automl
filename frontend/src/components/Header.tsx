import { Link } from 'react-router-dom'
import { useTheme } from '../ThemeContext'

interface HeaderProject {
  name: string
  training_in_progress?: boolean
}

interface DatasetStats {
  total: number
  ready: number
  processing: number
}

interface HeaderProps {
  project?: HeaderProject | null
  datasetStats?: DatasetStats | null
}

function initials(name: string) {
  const words = name.trim().split(/\s+/).filter(Boolean)
  if (words.length === 0) return '?'
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase()
  return (words[0][0] + words[1][0]).toUpperCase()
}

export default function Header({ project, datasetStats }: HeaderProps) {
  const { theme, toggleTheme } = useTheme()

  return (
    <header className="bg-white/90 dark:bg-slate-900/90 backdrop-blur-md border-b border-slate-200 dark:border-slate-800 flex-shrink-0 z-20">
      <div className="flex items-center h-16 px-4 sm:px-6 gap-3 sm:gap-4">
        <Link to="/" className="flex items-center gap-2.5 flex-shrink-0 group">
          <span className="brand-tile w-9 h-9 group-hover:scale-105 transition-transform">
            <svg className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z" />
              <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z" />
              <path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4" />
              <path d="M17.599 6.5a3 3 0 0 0 .399-1.375M6.003 5.125A3 3 0 0 0 6.401 6.5M3.477 10.896a4 4 0 0 1 .585-.396m15.876 0a4 4 0 0 1 .585.396M6 18a4 4 0 0 1-1.967-.516m15.934 0A4 4 0 0 1 18 18" />
            </svg>
          </span>
          <span className="hidden sm:flex flex-col leading-none">
            <span className="text-[15px] font-bold text-slate-900 dark:text-slate-100 tracking-tight">Sight2Insight</span>
            <span className="text-[10px] font-medium text-slate-400 dark:text-slate-500 mt-0.5">Automated EDA &amp; Predictive Leaderboard</span>
          </span>
        </Link>

        {project && (
          <>
            <div className="hidden md:block w-px h-8 bg-slate-200 dark:bg-slate-700 flex-shrink-0" />
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="hidden md:grid w-9 h-9 flex-shrink-0 place-items-center rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400 text-xs font-bold tracking-wide">
                {initials(project.name)}
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-semibold text-slate-800 dark:text-slate-100 truncate">{project.name}</span>
                  {project.training_in_progress && (
                    <span className="badge-blue !px-2 !py-0.5 flex-shrink-0">
                      <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" />
                      Training
                    </span>
                  )}
                </div>
                {datasetStats && (
                  <div className="hidden sm:flex items-center gap-1.5 text-[11px] text-slate-400 dark:text-slate-500 mt-0.5 tabular-nums">
                    <span>{datasetStats.total} dataset{datasetStats.total === 1 ? '' : 's'}</span>
                    {datasetStats.ready > 0 && (
                      <>
                        <span className="text-slate-300 dark:text-slate-600">&middot;</span>
                        <span className="text-emerald-600 dark:text-emerald-400">{datasetStats.ready} ready</span>
                      </>
                    )}
                    {datasetStats.processing > 0 && (
                      <>
                        <span className="text-slate-300 dark:text-slate-600">&middot;</span>
                        <span className="text-blue-600 dark:text-blue-400">{datasetStats.processing} processing</span>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        <div className="ml-auto flex items-center gap-1 flex-shrink-0">
          <button
            onClick={toggleTheme}
            className="p-2 rounded-lg text-slate-500 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            aria-label="Toggle theme"
          >
            {theme === 'light' ? (
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z" /></svg>
            ) : (
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z" /></svg>
            )}
          </button>
        </div>
      </div>
    </header>
  )
}
