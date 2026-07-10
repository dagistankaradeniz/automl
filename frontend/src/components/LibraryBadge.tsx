// Small colored pill identifying a project's AutoML library. One color per
// library so projects are visually distinguishable at a glance across the app.
const LIBRARY_STYLES: Record<string, { label: string; cls: string }> = {
  autogluon: { label: 'AutoGluon', cls: 'text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-900/30 border-amber-200 dark:border-amber-800' },
  h2o: { label: 'H2O', cls: 'text-sky-700 dark:text-sky-300 bg-sky-50 dark:bg-sky-900/30 border-sky-200 dark:border-sky-800' },
  flaml: { label: 'FLAML', cls: 'text-violet-700 dark:text-violet-300 bg-violet-50 dark:bg-violet-900/30 border-violet-200 dark:border-violet-800' },
  tpot: { label: 'TPOT', cls: 'text-emerald-700 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-900/30 border-emerald-200 dark:border-emerald-800' },
  pycaret: { label: 'PyCaret', cls: 'text-rose-700 dark:text-rose-300 bg-rose-50 dark:bg-rose-900/30 border-rose-200 dark:border-rose-800' },
}

interface Props {
  library?: string | null
  version?: string | null
  className?: string
}

export default function LibraryBadge({ library, version, className = '' }: Props) {
  if (!library) return null
  const style = LIBRARY_STYLES[library] || {
    label: library,
    cls: 'text-slate-600 dark:text-slate-300 bg-slate-100 dark:bg-slate-700 border-slate-200 dark:border-slate-600',
  }
  return (
    <span
      title={version ? `${style.label} ${version}` : style.label}
      className={`inline-flex items-center gap-1 text-xs font-medium px-1.5 py-0.5 rounded-full border flex-shrink-0 ${style.cls} ${className}`}
    >
      <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M9.75 3.104v5.714a2.25 2.25 0 01-.659 1.591L5 14.5M9.75 3.104c-.251.023-.501.05-.75.082m.75-.082a24.301 24.301 0 014.5 0m0 0v5.714c0 .597.237 1.17.659 1.591L19.8 15.3M14.25 3.104c.251.023.501.05.75.082M19.8 15.3l-1.57.393A9.065 9.065 0 0112 15a9.065 9.065 0 00-6.23-.693L5 14.5m14.8.8l1.402 1.402c1.232 1.232.65 3.318-1.067 3.611A48.309 48.309 0 0112 21c-2.773 0-5.491-.235-8.135-.687-1.718-.293-2.3-2.379-1.067-3.61L5 14.5" />
      </svg>
      {style.label}{version ? ` ${version}` : ''}
    </span>
  )
}
