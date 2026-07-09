import { useState, useEffect, useMemo } from 'react'
import { Link, Outlet, useParams, useLocation } from 'react-router-dom'
import { projects, datasets } from '../api'
import Header from './Header'
import Footer from './Footer'

const LABELS: Record<string, string> = {
  datasets: 'Dataset',
  eda: 'EDA',
  training: 'Training',
  leaderboard: 'Leaderboard',
  predictions: 'Predictions',
  drift: 'Drift Monitoring',
  'api-keys': 'API Keys',
  schedules: 'Scheduled Retraining',
}

export default function ProjectLayout() {
  const { projectId } = useParams()
  const location = useLocation()
  const [project, setProject] = useState<any>(null)
  const [dsList, setDsList] = useState<any[]>([])
  const [datasetsExpanded, setDatasetsExpanded] = useState(true)

  useEffect(() => {
    if (!projectId) return
    let active = true
    const load = () => {
      projects.get(projectId).then(p => { if (active) setProject(p) }).catch(() => {})
      datasets.list(projectId).then(d => { if (active) setDsList(d) }).catch(() => {})
    }
    load()
    // Poll so newly uploaded datasets and status changes (processing → ready)
    // appear in the sidebar without a manual page refresh.
    const timer = setInterval(load, 5000)
    return () => { active = false; clearInterval(timer) }
  }, [projectId])

  const segments = location.pathname.split('/').filter(Boolean)

  const crumbs: { label: string; to?: string }[] = [{ label: 'Projects', to: '/' }]
  if (segments[0] === 'projects' && segments[1]) {
    crumbs.push({ label: project?.name || 'Project', to: `/projects/${segments[1]}` })
    if (segments.length === 2) {
      crumbs.push({ label: 'Dashboard' })
    }
  }
  if (segments.length >= 4 && segments[2] === 'datasets' && segments[3]) {
    const dsName = dsList.find(d => d.id === segments[3])?.filename || 'Dataset'
    crumbs.push({ label: dsName, to: `/projects/${segments[1]}/datasets/${segments[3]}` })
    if (segments[4]) {
      crumbs.push({ label: LABELS[segments[4]] || segments[4] })
    }
  }
  if (segments[2] === 'leaderboard') crumbs.push({ label: 'Leaderboard' })
  if (segments[2] === 'predictions') crumbs.push({ label: 'Predictions' })
  if (segments[2] === 'drift') crumbs.push({ label: 'Drift Monitoring' })
  if (segments[2] === 'api-keys') crumbs.push({ label: 'API Keys' })
  if (segments[2] === 'schedules') crumbs.push({ label: 'Scheduled Retraining' })

  const currentDsId = segments[2] === 'datasets' && segments[3] ? segments[3] : null

  const datasetStats = useMemo(() => ({
    total: dsList.length,
    ready: dsList.filter(d => d.status === 'ready').length,
    processing: dsList.filter(d => d.status === 'processing').length,
  }), [dsList])

  const navItem = (path: string, icon: React.ReactNode, label: string) => {
    const active = location.pathname === path || location.pathname.startsWith(path + '/')
    return (
      <Link
        to={path}
        className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-all ${
          active
            ? 'bg-brand-50 dark:bg-brand-900/30 text-brand-700 dark:text-brand-300'
            : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-700/50 hover:text-slate-900 dark:hover:text-slate-200'
        }`}
      >
        {icon}
        {label}
      </Link>
    )
  }

  const subNav = (path: string, icon: React.ReactNode, label: string) => {
    const active = location.pathname === path
    return (
      <Link
        to={path}
        className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-all ${
          active
            ? 'bg-brand-50/50 dark:bg-brand-900/20 text-brand-600 dark:text-brand-400'
            : 'text-slate-500 dark:text-slate-500 hover:text-slate-700 dark:hover:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700/30'
        }`}
      >
        {icon}
        {label}
      </Link>
    )
  }

  if (!projectId) return null

  return (
    <div className="h-screen flex flex-col bg-slate-50 dark:bg-slate-950">
      <Header project={project} datasetStats={project ? datasetStats : null} />

      <div className="flex flex-1 overflow-hidden">
        <aside className="w-56 lg:w-64 flex-shrink-0 bg-white dark:bg-slate-900 border-r border-slate-200 dark:border-slate-800 overflow-y-auto">
          <nav className="p-3 space-y-0.5">
            {navItem(
              `/projects/${projectId}`,
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 6A2.25 2.25 0 016 3.75h2.25A2.25 2.25 0 0110.5 6v2.25a2.25 2.25 0 01-2.25 2.25H6a2.25 2.25 0 01-2.25-2.25V6zM3.75 15.75A2.25 2.25 0 016 13.5h2.25a2.25 2.25 0 012.25 2.25V18a2.25 2.25 0 01-2.25 2.25H6A2.25 2.25 0 013.75 18v-2.25zM13.5 6a2.25 2.25 0 012.25-2.25H18A2.25 2.25 0 0120.25 6v2.25A2.25 2.25 0 0118 10.5h-2.25a2.25 2.25 0 01-2.25-2.25V6zM13.5 15.75a2.25 2.25 0 012.25-2.25H18a2.25 2.25 0 012.25 2.25V18A2.25 2.25 0 0118 20.25h-2.25A2.25 2.25 0 0113.5 18v-2.25z" />
              </svg>,
              'Dashboard'
            )}

            <div>
              <button
                onClick={() => setDatasetsExpanded(!datasetsExpanded)}
                className="flex items-center justify-between w-full px-3 py-2 rounded-lg text-sm font-medium text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-700/50 hover:text-slate-900 dark:hover:text-slate-200 transition-all"
              >
                <span className="flex items-center gap-2.5">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5m8.25 3v6.75m0 0l-3-3m3 3l3-3M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" />
                  </svg>
                  Datasets
                </span>
                <svg className={`w-3.5 h-3.5 transition-transform ${datasetsExpanded ? 'rotate-90' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M8.25 4.5l7.5 7.5-7.5 7.5" />
                </svg>
              </button>
              {datasetsExpanded && (
                <div className="ml-2 mt-0.5 space-y-0.5 border-l-2 border-slate-100 dark:border-slate-700 pl-2">
                  {dsList.length === 0 && (
                    <p className="text-xs text-slate-400 dark:text-slate-500 px-3 py-2">No datasets yet</p>
                  )}
                  {dsList.map(ds => {
                    const dsActive = currentDsId === ds.id
                    const dsPath = `/projects/${projectId}/datasets/${ds.id}`
                    return (
                      <div key={ds.id}>
                        <Link
                          to={dsPath}
                          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-all ${
                            dsActive && segments.length === 4
                              ? 'bg-brand-50/50 dark:bg-brand-900/20 text-brand-600 dark:text-brand-400'
                              : 'text-slate-500 dark:text-slate-500 hover:text-slate-700 dark:hover:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700/30'
                          }`}
                        >
                          <span className="truncate flex-1">{ds.filename}</span>
                          <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                            ds.status === 'ready' ? 'bg-green-400' :
                            ds.status === 'processing' ? 'bg-blue-400 animate-pulse' : 'bg-slate-400'
                          }`} />
                        </Link>
                        {dsActive && (
                          <div className="ml-3 space-y-0.5">
                            {subNav(
                              `/projects/${projectId}/datasets/${ds.id}/eda`,
                              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                                <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
                              </svg>,
                              'EDA'
                            )}
                            {subNav(
                              `/projects/${projectId}/datasets/${ds.id}/training`,
                              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                                <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12a7.5 7.5 0 0015 0m-15 0a7.5 7.5 0 1115 0m-15 0H3m16.5 0H21m-1.5 0H12m-8.457 0a5.583 5.583 0 0110.914 0" />
                              </svg>,
                              'Training'
                            )}
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>

            {navItem(
              `/projects/${projectId}/leaderboard`,
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 18.75h-9m9 0a3 3 0 013 3h-15a3 3 0 013-3m9 0v-3.375c0-.621-.503-1.125-1.125-1.125h-.871M7.5 18.75v-3.375c0-.621.504-1.125 1.125-1.125h.872m5.007 0H9.497m5.007 0a7.454 7.454 0 01-.982-3.172M9.497 14.25a7.454 7.454 0 00.981-3.172M5.25 4.236c-.982.143-1.954.317-2.916.52A6.003 6.003 0 007.73 9.728M5.25 4.236V4.5c0 2.108.966 3.99 2.48 5.228M5.25 4.236V2.721C7.456 2.41 9.71 2.25 12 2.25c2.291 0 4.545.16 6.75.47v1.516M18.75 4.236c.982.143 1.954.317 2.916.52A6.003 6.003 0 0016.27 9.728M18.75 4.236V4.5c0 2.108-.966 3.99-2.48 5.228m0 0a6.023 6.023 0 01-2.77.896m0 0a6 6 0 01-3-.001" />
              </svg>,
              'Leaderboard'
            )}

            {navItem(
              `/projects/${projectId}/predictions`,
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09zM18.259 8.715L18 9.75l-.259-1.035a3.375 3.375 0 00-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 002.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 002.455 2.456L21.75 6l-1.036.259a3.375 3.375 0 00-2.455 2.456zM16.894 20.567L16.5 21.75l-.394-1.183a2.25 2.25 0 00-1.423-1.423L13.5 18.75l1.183-.394a2.25 2.25 0 001.423-1.423l.394-1.183.394 1.183a2.25 2.25 0 001.423 1.423l1.183.394-1.183.394a2.25 2.25 0 00-1.423 1.423z" />
              </svg>,
              'Predictions'
            )}

            {navItem(
              `/projects/${projectId}/drift`,
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 18L9 11.25l4.306 4.307a11.95 11.95 0 015.814-5.519l2.74-1.22m0 0l-5.94-2.28m5.94 2.28l-2.28 5.941" />
              </svg>,
              'Drift Monitoring'
            )}

            <div className="border-t border-slate-100 dark:border-slate-700 my-2" />

            {navItem(
              `/projects/${projectId}/api-keys`,
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 5.25a3 3 0 013 3m3 0a6 6 0 01-7.029 5.912c-.563-.097-1.159.026-1.563.43L10.5 17.25H8.25v2.25H6v2.25H2.25v-2.818c0-.597.237-1.17.659-1.591l6.499-6.499c.404-.404.527-1 .43-1.563A6 6 0 1121.75 8.25z" />
              </svg>,
              'API Keys'
            )}

            {navItem(
              `/projects/${projectId}/schedules`,
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>,
              'Schedules'
            )}
          </nav>
        </aside>

        <main className="flex-1 flex flex-col overflow-hidden">
          <div className="px-6 pt-4 pb-0 flex-shrink-0">
            <nav className="flex items-center gap-1.5 text-sm">
              {crumbs.map((crumb, i) => (
                <span key={i} className="flex items-center gap-1.5">
                  {i > 0 && (
                    <svg className="w-3.5 h-3.5 text-slate-400 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M8.25 4.5l7.5 7.5-7.5 7.5" />
                    </svg>
                  )}
                  {crumb.to ? (
                    <Link to={crumb.to} className="text-slate-500 dark:text-slate-400 hover:text-brand-600 dark:hover:text-brand-400 transition-colors px-1.5 py-0.5 rounded hover:bg-slate-100 dark:hover:bg-slate-700">
                      {crumb.label}
                    </Link>
                  ) : (
                    <span className="text-slate-900 dark:text-slate-100 font-medium px-1">{crumb.label}</span>
                  )}
                </span>
              ))}
            </nav>
          </div>
          <div className="flex-1 overflow-y-auto flex flex-col">
            <div className="flex-1 p-6">
              <Outlet />
            </div>
            <Footer />
          </div>
        </main>
      </div>
    </div>
  )
}
