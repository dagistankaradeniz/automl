import { useState, useEffect } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { datasets, eda } from '../api'
import ActionStatus from '../components/ActionStatus'
import type { ActionStatusType } from '../components/ActionStatus'

export default function EDAPage() {
  const { projectId, datasetId } = useParams()
  const navigate = useNavigate()
  const [ds, setDs] = useState<any>(null)
  const [edaResults, setEdaResults] = useState<any>(null)
  const [edaStatus, setEdaStatus] = useState<ActionStatusType>('idle')
  const [target, setTarget] = useState('')
  const [problemType, setProblemType] = useState('')
  const [preprocessing, setPreprocessing] = useState<Record<string, string[]>>({})
  const [expandedCol, setExpandedCol] = useState<string | null>(null)
  const [biasReport, setBiasReport] = useState<any>(null)
  const [excludedFeatures, setExcludedFeatures] = useState<string[]>([])

  useEffect(() => {
    if (!datasetId) return
    datasets.get(datasetId).then(setDs)
  }, [datasetId])

  const runEda = async () => {
    if (!datasetId) return
    setEdaStatus('loading')
    try {
      const res = await eda.get(datasetId)
      setEdaResults(res.results || res)
      setTarget(res.target_column || '')
      setProblemType(res.problem_type || '')
      const suggestions = res.results?.suggested_preprocessing || res.suggested_preprocessing
      if (suggestions) {
        setPreprocessing(suggestions)
      }
      setBiasReport(res.bias_report || null)
      setExcludedFeatures(res.excluded_features || [])
      setEdaStatus('success')
    } catch {
      setEdaStatus('error')
    }
  }

  const toggleMethod = (col: string, method: string) => {
    setPreprocessing(prev => {
      const current = prev[col] || []
      const exists = current.includes(method)
      return {
        ...prev,
        [col]: exists ? current.filter(m => m !== method) : [...current, method],
      }
    })
  }

  const saveConfig = async () => {
    if (!datasetId) return
    const selected: Record<string, string[]> = {}
    for (const [col, methods] of Object.entries(preprocessing)) {
      if (methods.length > 0) selected[col] = methods
    }
    // Preprocessing config is optional metadata; never let a save hiccup block
    // the user from continuing to training.
    try {
      await eda.updatePreprocessing({ dataset_id: datasetId, operations: selected })
    } catch {
      /* non-fatal */
    }
    navigate(`/projects/${projectId}/datasets/${datasetId}/training`)
  }

  if (!ds) return <div className="text-slate-500 dark:text-slate-400">Loading...</div>

  const btnClass = "text-sm font-medium px-4 py-2 rounded-lg transition-all duration-150 focus:outline-none focus:ring-2 focus:ring-offset-1 dark:focus:ring-offset-slate-800 inline-flex items-center gap-2"

  return (
    <div>
      <div className="flex flex-wrap items-start justify-between gap-3 mb-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100 mb-1">Exploratory Data Analysis</h1>
          <p className="text-slate-500 dark:text-slate-400">{ds.filename}</p>
        </div>
        {edaResults && (
          <div className="flex items-center gap-3">
            <button onClick={runEda} disabled={edaStatus === 'loading'} className={`${btnClass} bg-white dark:bg-slate-700 border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-600 focus:ring-slate-400 disabled:opacity-50`}>
              {edaStatus === 'loading' ? (
                <><svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" /></svg>Re-running…</>
              ) : (
                <><svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}><path strokeLinecap="round" strokeLinejoin="round" d="M16.023 9.348h4.992v-.001M2.985 19.644v-4.992m0 0h4.992m-4.993 0l3.181 3.183a8.25 8.25 0 0013.803-3.7M4.031 9.865a8.25 8.25 0 0113.803-3.7l3.181 3.182" /></svg>Re-run EDA</>
              )}
            </button>
            <button onClick={saveConfig} className={`${btnClass} bg-gradient-to-r from-brand-600 to-cyan-600 hover:from-brand-700 hover:to-cyan-700 text-white shadow-sm`}>
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12.75l6 6 9-13.5" />
              </svg>
              Save &amp; Continue to Training
            </button>
          </div>
        )}
      </div>

      {!edaResults ? (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-16 text-center transition-colors">
          <div className="w-14 h-14 mx-auto mb-4 rounded-full bg-blue-50 dark:bg-blue-900/30 flex items-center justify-center">
            <svg className="w-7 h-7 text-blue-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
            </svg>
          </div>
          <p className="text-slate-500 dark:text-slate-400 font-medium mb-4">Run EDA to analyze your dataset</p>
          <div className="flex flex-col items-center gap-3">
            <button onClick={runEda} disabled={edaStatus === 'loading'} className="bg-gradient-to-r from-blue-600 to-brand-600 hover:from-blue-700 hover:to-brand-700 text-white px-6 py-2.5 rounded-lg text-sm font-medium shadow-sm transition-all disabled:opacity-50 inline-flex items-center gap-2">
              {edaStatus === 'loading' ? (
                <><svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" /></svg>Running EDA...</>
              ) : (
                <><svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}><path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12a7.5 7.5 0 0015 0m-15 0a7.5 7.5 0 1115 0m-15 0H3m16.5 0H21m-1.5 0H12m-8.457 0a5.583 5.583 0 0110.914 0" /></svg>Run EDA</>
              )}
            </button>
            <ActionStatus status={edaStatus} errorText="EDA analysis failed. Check the dataset and try again." onDismissError={() => setEdaStatus('idle')} />
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 transition-colors">
            <div className="flex items-center gap-2.5 mb-4 pb-3 border-b border-slate-100 dark:border-slate-700">
              <div className="w-8 h-8 rounded-lg bg-blue-50 dark:bg-blue-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-blue-600 dark:text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M10.5 6h9.75M10.5 6a1.5 1.5 0 11-3 0m3 0a1.5 1.5 0 10-3 0M3.75 6H7.5m3 12h9.75m-9.75 0a1.5 1.5 0 01-3 0m3 0a1.5 1.5 0 00-3 0m-3.75 0H7.5m9-6h3.75m-3.75 0a1.5 1.5 0 01-3 0m3 0a1.5 1.5 0 00-3 0m-9.75 0h9.75" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Target Selection</h2>
            </div>
            <div className="flex gap-4 items-end">
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Target Column</label>
                <select value={target} onChange={e => setTarget(e.target.value)} className="border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
                  <option value="">Select target...</option>
                  {Object.keys(edaResults.data_types).map(col => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Problem Type</label>
                <select value={problemType} onChange={e => setProblemType(e.target.value)} className="border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
                  <option value="">Auto-detect</option>
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </div>
            </div>
          </div>

          <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 transition-colors">
            <div className="flex items-center gap-2.5 mb-4 pb-3 border-b border-slate-100 dark:border-slate-700">
              <div className="w-8 h-8 rounded-lg bg-red-50 dark:bg-red-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-red-600 dark:text-red-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Missing Values</h2>
            </div>
            {Object.keys(edaResults.missing_values).length > 0 && (
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-4 -mt-1">
                By default AutoGluon auto-imputes missing values during training. To override, expand a column
                under <span className="font-medium text-slate-600 dark:text-slate-300">Columns &amp; Preprocessing</span> below
                and pick a handling method — <span className="text-brand-600 dark:text-brand-400">imputation</span> (mean / median / mode / constant)
                or <span className="text-red-600 dark:text-red-400">deletion</span> (drop rows / drop column).
              </p>
            )}
            {Object.keys(edaResults.missing_values).length === 0 ? (
              <div className="flex items-center gap-2 text-green-600 dark:text-green-400 text-sm">
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
                No missing values found
              </div>
            ) : (
              <div className="space-y-2">
                {Object.entries(edaResults.missing_values).map(([col, count]) => (
                  <div key={col} className="flex items-center gap-3">
                    <span className="text-sm text-slate-700 dark:text-slate-300 w-48 truncate">{col}</span>
                    <div className="flex-1 bg-slate-100 dark:bg-slate-700 rounded-full h-2.5 overflow-hidden">
                      <div className="bg-gradient-to-r from-amber-400 to-red-500 h-2.5 rounded-full transition-all" style={{ width: `${Math.min(100, (count as number) / (ds.row_count || 1) * 100)}%` }} />
                    </div>
                    <span className="text-xs text-slate-500 dark:text-slate-400 font-mono w-20 text-right">{String(count)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {edaResults.timeseries && (
            <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 transition-colors">
              <div className="flex items-center gap-2.5 mb-1 pb-3 border-b border-slate-100 dark:border-slate-700">
                <div className="w-8 h-8 rounded-lg bg-cyan-50 dark:bg-cyan-900/30 flex items-center justify-center">
                  <svg className="w-4 h-4 text-cyan-600 dark:text-cyan-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                </div>
                <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Time Series Analysis</h2>
                <span className="text-xs font-mono bg-slate-100 dark:bg-slate-700 text-slate-500 dark:text-slate-400 px-2 py-0.5 rounded">
                  {edaResults.timeseries.timestamp_column}
                </span>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-4 mt-3">
                Detected a likely timestamp column and analyzed it — trend direction and lag-based seasonality
                (autocorrelation at natural periods for the detected frequency) per numeric column. This is a
                heuristic screen, not a formal decomposition — treat it as a pointer for which columns and periods
                to look at more closely, e.g. in <span className="font-medium text-slate-600 dark:text-slate-300">Time Series</span> training.
              </p>
              <div className="flex flex-wrap gap-2 mb-5">
                {edaResults.timeseries.date_range && (
                  <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300">
                    {edaResults.timeseries.date_range.start.slice(0, 10)} &rarr; {edaResults.timeseries.date_range.end.slice(0, 10)}
                  </span>
                )}
                <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300">
                  {edaResults.timeseries.n_rows} rows parsed
                  {edaResults.timeseries.parse_success_rate < 1 && ` (${Math.round(edaResults.timeseries.parse_success_rate * 100)}% of column)`}
                </span>
                <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300">
                  {edaResults.timeseries.inferred_freq
                    ? `frequency: ${edaResults.timeseries.inferred_freq}`
                    : edaResults.timeseries.typical_gap
                      ? `typical gap: ${edaResults.timeseries.typical_gap} (irregular)`
                      : 'frequency: irregular'}
                </span>
                {edaResults.timeseries.duplicate_timestamps > 0 && (
                  <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-amber-50 dark:bg-amber-900/30 text-amber-700 dark:text-amber-300">
                    {edaResults.timeseries.duplicate_timestamps} duplicate timestamps
                  </span>
                )}
                {edaResults.timeseries.missing_periods > 0 && (
                  <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-amber-50 dark:bg-amber-900/30 text-amber-700 dark:text-amber-300">
                    {edaResults.timeseries.missing_periods} gaps in the series
                  </span>
                )}
              </div>
              {Object.keys(edaResults.timeseries.columns).length > 0 && (
                <div className="overflow-x-auto">
                  <table className="min-w-full text-sm">
                    <thead>
                      <tr className="bg-slate-50 dark:bg-slate-700/50">
                        <th className="px-4 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Column</th>
                        <th className="px-4 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Trend</th>
                        <th className="px-4 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Seasonality</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                      {Object.entries(edaResults.timeseries.columns).map(([col, info]: [string, any]) => (
                        <tr key={col} className="hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                          <td className="px-4 py-3 font-medium text-slate-900 dark:text-slate-100">{col}</td>
                          <td className="px-4 py-3 text-slate-700 dark:text-slate-300">
                            <span className={`inline-flex items-center gap-1 text-xs font-medium px-2 py-0.5 rounded-full ${
                              info.trend.direction === 'increasing' ? 'bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300'
                                : info.trend.direction === 'decreasing' ? 'bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300'
                                : 'bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300'
                            }`}>
                              {info.trend.direction}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-slate-700 dark:text-slate-300">
                            {info.seasonality.detected ? (
                              <span className="text-xs">
                                <span className="font-medium text-cyan-700 dark:text-cyan-300">{info.seasonality.period_label}</span>
                                {' '}(lag {info.seasonality.period}, acf {info.seasonality.strength})
                              </span>
                            ) : (
                              <span className="text-xs text-slate-400 dark:text-slate-500">none detected</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {biasReport && (
            <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 transition-colors">
              <div className="flex items-center gap-2.5 mb-1 pb-3 border-b border-slate-100 dark:border-slate-700">
                <div className="w-8 h-8 rounded-lg bg-amber-50 dark:bg-amber-900/30 flex items-center justify-center">
                  <svg className="w-4 h-4 text-amber-600 dark:text-amber-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
                  </svg>
                </div>
                <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Bias Report</h2>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-4 mt-3">
                Heuristic screening — protected-attribute name matches, underrepresented subgroups, and (once a target is set) outcome
                disparity between groups. This flags columns worth a human look; it isn't a fairness certification.
                {' '}Choose which flagged fields to exclude from training in the <span className="font-medium text-slate-600 dark:text-slate-300">Training Configuration</span> dialog.
              </p>
              {biasReport.flagged_columns.length === 0 ? (
                <div className="flex items-center gap-2 text-green-600 dark:text-green-400 text-sm">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  No columns flagged
                </div>
              ) : (
                <div className="space-y-2">
                  {biasReport.flagged_columns.map((col: string) => {
                    const info = biasReport.columns[col]
                    const riskClass = info.risk_level === 'high'
                      ? 'bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border-red-200 dark:border-red-800'
                      : info.risk_level === 'medium'
                        ? 'bg-amber-50 dark:bg-amber-900/30 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800'
                        : 'bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-600'
                    const isExcluded = excludedFeatures.includes(col)
                    return (
                      <div key={col} className="px-3 py-2.5 rounded-lg border border-slate-100 dark:border-slate-700">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-medium text-slate-900 dark:text-slate-100">{col}</span>
                          <span className={`text-xs font-medium px-2 py-0.5 rounded-full border capitalize ${riskClass}`}>{info.risk_level} risk</span>
                          {isExcluded && (
                            <span className="text-xs font-medium px-2 py-0.5 rounded-full border bg-brand-50 dark:bg-brand-900/30 text-brand-700 dark:text-brand-300 border-brand-200 dark:border-brand-800">
                              Excluded from training
                            </span>
                          )}
                        </div>
                        {info.reasons.length > 0 && (
                          <ul className="mt-1.5 space-y-0.5">
                            {info.reasons.map((r: string, i: number) => (
                              <li key={i} className="text-xs text-slate-500 dark:text-slate-400">&bull; {r}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}

          <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 transition-colors">
            <div className="flex items-center gap-2.5 mb-4 pb-3 border-b border-slate-100 dark:border-slate-700">
              <div className="w-8 h-8 rounded-lg bg-purple-50 dark:bg-purple-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-purple-600 dark:text-purple-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9 17.25v1.007a3 3 0 01-.879 2.122L7.5 21h9l-.621-.621A3 3 0 0115 18.257V17.25m6-12V15a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 15V5.25m18 0A2.25 2.25 0 0018.75 3H5.25A2.25 2.25 0 003 5.25m18 0V12a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 12V5.25" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Columns &amp; Preprocessing</h2>
            </div>
            <div className="space-y-1">
              {Object.entries(edaResults.data_types).map(([col, dtype]) => {
                const unique = edaResults.unique_counts[col]
                const missing = edaResults.missing_values[col] || 0
                const suggestions = edaResults.suggested_preprocessing[col] || []
                const isExpanded = expandedCol === col
                return (
                  <div key={col}>
                    <div className="flex items-center justify-between px-3 py-2.5 rounded-lg hover:bg-slate-50 dark:hover:bg-slate-700/50 cursor-pointer transition-colors border border-transparent hover:border-slate-200 dark:hover:border-slate-600" onClick={() => setExpandedCol(isExpanded ? null : col)}>
                      <div className="flex items-center gap-3 min-w-0">
                        <svg className={`w-3.5 h-3.5 flex-shrink-0 transition-transform ${isExpanded ? 'rotate-90' : ''} text-slate-400`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M8.25 4.5l7.5 7.5-7.5 7.5" />
                        </svg>
                        <span className="text-sm font-medium text-slate-900 dark:text-slate-100 truncate">{col}</span>
                        <span className="text-xs bg-slate-100 dark:bg-slate-700 text-slate-500 dark:text-slate-400 px-2 py-0.5 rounded font-mono flex-shrink-0">{dtype as string}</span>
                        {missing > 0 && (
                          <span className="text-xs text-red-500 dark:text-red-400 font-medium flex-shrink-0">{String(missing)} missing</span>
                        )}
                      </div>
                      <span className="text-xs text-slate-400 dark:text-slate-500 flex-shrink-0">{unique} unique</span>
                    </div>
                    {isExpanded && suggestions.length > 0 && (
                      <div className="ml-8 pb-3 px-3 py-2 flex gap-2 flex-wrap">
                        {suggestions.map((method: string) => {
                          const checked = preprocessing[col]?.includes(method) || false
                          const isDeletion = method.startsWith('drop')
                          const checkedClass = isDeletion
                            ? 'bg-red-50 dark:bg-red-900/30 border-red-300 dark:border-red-700 text-red-700 dark:text-red-300'
                            : 'bg-brand-50 dark:bg-brand-900/30 border-brand-300 dark:border-brand-700 text-brand-700 dark:text-brand-300'
                          return (
                            <button
                              key={method}
                              onClick={() => toggleMethod(col, method)}
                              title={isDeletion ? 'Deletion' : 'Imputation'}
                              className={`text-xs font-medium px-2.5 py-1.5 rounded-lg border transition-all ${
                                checked
                                  ? checkedClass
                                  : 'bg-white dark:bg-slate-700 border-slate-200 dark:border-slate-600 text-slate-600 dark:text-slate-400 hover:border-slate-300 dark:hover:border-slate-500'
                              }`}
                            >
                              {method.replace(/_/g, ' ')}
                            </button>
                          )
                        })}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>

          {edaResults.numeric_stats && (
            <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden transition-colors">
              <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-green-50 dark:bg-green-900/30 flex items-center justify-center">
                    <svg className="w-4 h-4 text-green-600 dark:text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
                    </svg>
                  </div>
                  <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Numeric Statistics</h2>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full text-sm">
                  <thead>
                    <tr className="bg-slate-50 dark:bg-slate-700/50">
                      <th className="px-4 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Column</th>
                      <th className="px-4 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Min</th>
                      <th className="px-4 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Max</th>
                      <th className="px-4 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Mean</th>
                      <th className="px-4 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Std</th>
                      <th className="px-4 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Skew</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                    {Object.entries(edaResults.numeric_stats).map(([col, stats]: [string, any]) => (
                      <tr key={col} className="hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                        <td className="px-4 py-3 font-medium text-slate-900 dark:text-slate-100">{col}</td>
                        <td className="px-4 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{stats.min?.toFixed(3)}</td>
                        <td className="px-4 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{stats.max?.toFixed(3)}</td>
                        <td className="px-4 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{stats.mean?.toFixed(3)}</td>
                        <td className="px-4 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{stats.std?.toFixed(3)}</td>
                        <td className="px-4 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{stats.skew?.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="flex items-center pt-2">
            <ActionStatus status={edaStatus} successText="EDA completed" errorText="EDA failed" onDismissError={() => setEdaStatus('idle')} />
          </div>
        </div>
      )}
    </div>
  )
}
