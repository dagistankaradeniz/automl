type ActionStatusType = 'idle' | 'loading' | 'success' | 'error'

interface ActionStatusProps {
  status: ActionStatusType
  loadingText?: string
  successText?: string
  errorText?: string
  onDismissError?: () => void
  className?: string
}

export default function ActionStatus({ status, loadingText = 'Processing...', successText = 'Done', errorText = 'Something went wrong', onDismissError, className = '' }: ActionStatusProps) {
  if (status === 'idle') return null

  if (status === 'loading') {
    return (
      <div className={`inline-flex items-center gap-2 text-sm font-medium text-blue-700 dark:text-blue-300 ${className}`}>
        <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
        </svg>
        {loadingText}
      </div>
    )
  }

  if (status === 'success') {
    return (
      <div className={`inline-flex items-center gap-1.5 text-sm font-medium text-green-700 dark:text-green-300 ${className}`}>
        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
        {successText}
      </div>
    )
  }

  return (
    <div className={`inline-flex items-center gap-2 text-sm font-medium text-red-700 dark:text-red-300 ${className}`}>
      <svg className="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
        <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
      </svg>
      <span>{errorText}</span>
      {onDismissError && (
        <button onClick={onDismissError} className="ml-1 p-0.5 rounded hover:bg-red-100 dark:hover:bg-red-900/30 transition-colors" aria-label="Dismiss">
          <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>
      )}
    </div>
  )
}

export type { ActionStatusType }
