import CreatorCredit from './CreatorCredit'
import LicenseBadge from './LicenseBadge'

export default function Footer() {
  return (
    <footer className="border-t border-slate-200 dark:border-slate-800 px-6 py-2.5 flex-shrink-0">
      <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5">
        <p className="text-xs text-slate-400 dark:text-slate-600">Sight2Insight &middot; v1.0</p>
        <span className="hidden sm:inline text-slate-300 dark:text-slate-700">&middot;</span>
        <CreatorCredit />
        <LicenseBadge />
      </div>
    </footer>
  )
}
