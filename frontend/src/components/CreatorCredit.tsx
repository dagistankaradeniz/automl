interface CreatorCreditProps {
  className?: string
}

export default function CreatorCredit({ className = '' }: CreatorCreditProps) {
  return (
    <a
      href="https://www.dagistankaradeniz.com"
      target="_blank"
      rel="noopener noreferrer"
      title="Visit dagistankaradeniz.com"
      className={`group inline-flex items-center gap-1 text-[11px] text-slate-400 dark:text-slate-500 transition-colors hover:text-brand-600 dark:hover:text-brand-400 ${className}`}
    >
      <svg className="w-2.5 h-2.5 shrink-0 fill-current text-slate-400 transition-colors duration-200 group-hover:text-pink-400" viewBox="0 0 24 24">
        <path d="M4.318 6.318a4.5 4.5 0 000 6.364L12 20.364l7.682-7.682a4.5 4.5 0 00-6.364-6.364L12 7.636l-1.318-1.318a4.5 4.5 0 00-6.364 0z" />
      </svg>
      <span className="relative">
        Made by dagistankaradeniz
        <span className="absolute bottom-0 left-0 h-px w-0 bg-current transition-all duration-300 ease-out group-hover:w-full" />
      </span>
      <svg className="w-2.5 h-2.5 shrink-0 transition-transform duration-200 group-hover:-translate-y-0.5 group-hover:translate-x-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 19.5l15-15m0 0H8.25m11.25 0v11.25" />
      </svg>
    </a>
  )
}
