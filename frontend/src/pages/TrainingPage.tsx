import { useState, useEffect, useRef } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { datasets, training, eda, projects, timeseries as timeseriesApi } from '../api'
import ActionStatus from '../components/ActionStatus'
import type { ActionStatusType } from '../components/ActionStatus'
import Dialog from '../components/Dialog'
import LibraryBadge from '../components/LibraryBadge'

export default function TrainingPage() {
  const { projectId, datasetId } = useParams()
  const navigate = useNavigate()
  const [project, setProject] = useState<any>(null)
  const [ds, setDs] = useState<any>(null)
  const [dsLoading, setDsLoading] = useState(true)
  const [target, setTarget] = useState('')
  const [problemType, setProblemType] = useState('')
  const [timeLimit, setTimeLimit] = useState(3600)
  const [metric, setMetric] = useState('auto')
  const [presets, setPresets] = useState('medium_quality')
  const [starting, setStarting] = useState(false)
  const [trainStatus, setTrainStatus] = useState<ActionStatusType>('idle')
  const [jobs, setJobs] = useState<any[]>([])
  const pollRef = useRef(false)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [configOpen, setConfigOpen] = useState(false)
  const [hyperparamsText, setHyperparamsText] = useState('')
  const [notes, setNotes] = useState('')
  const [tagsText, setTagsText] = useState('')
  const [version, setVersion] = useState('')
  const [confirmMissing, setConfirmMissing] = useState<{ count: number; total: number | null } | null>(null)
  const [excludedFeatures, setExcludedFeatures] = useState<string[]>([])
  const [timestampColumn, setTimestampColumn] = useState('')
  const [itemIdColumn, setItemIdColumn] = useState('')
  const [forecastHorizon, setForecastHorizon] = useState(7)
  const [freq, setFreq] = useState('')
  const [supportsTimeseries, setSupportsTimeseries] = useState(true)

  // The project's AutoML library (fixed) determines whether time-series is offered.
  useEffect(() => {
    if (!projectId) return
    Promise.all([projects.get(projectId), projects.automlLibraries()])
      .then(([p, libs]: [any, any]) => {
        setProject(p)
        const meta = (libs as any[]).find(l => l.id === p.automl_library)
        setSupportsTimeseries(meta ? !!meta.supports_timeseries : true)
      })
      .catch(() => {})
  }, [projectId])

  const hasActive = jobs.some(j => j.status === 'pending' || j.status === 'running') || ds?.status === 'processing'

  const metricsByProblem: Record<string, { value: string; label: string }[]> = {
    classification: [
      { value: 'accuracy', label: 'Accuracy' },
      { value: 'f1', label: 'F1' },
      { value: 'roc_auc', label: 'ROC AUC' },
      { value: 'log_loss', label: 'Log Loss' },
    ],
    regression: [
      { value: 'r2', label: 'R²' },
      { value: 'rmse', label: 'RMSE' },
      { value: 'mae', label: 'MAE' },
    ],
    timeseries: [
      { value: 'WQL', label: 'WQL (Weighted Quantile Loss)' },
      { value: 'MASE', label: 'MASE' },
      { value: 'MAPE', label: 'MAPE' },
      { value: 'SMAPE', label: 'SMAPE' },
      { value: 'RMSE', label: 'RMSE' },
      { value: 'WAPE', label: 'WAPE' },
    ],
  }
  const commonMetrics = [{ value: 'auto', label: 'Auto' }]
  const isTimeseries = problemType === 'timeseries'
  const availableMetrics = problemType
    ? [...commonMetrics, ...(metricsByProblem[problemType] || [])]
    : [...commonMetrics, ...metricsByProblem.classification, ...metricsByProblem.regression]

  const loadJobs = async () => {
    if (!datasetId) return
    const [updated, dsUpdated] = await Promise.all([
      training.listJobs(datasetId) as Promise<any[]>,
      datasets.get(datasetId) as Promise<any>,
    ])
    setJobs(updated)
    setDs(dsUpdated)
    return updated
  }

  const loadAll = async () => {
    if (!datasetId) return
    const [dsResult, jobsResult, prepResult] = await Promise.all([
      datasets.get(datasetId),
      training.listJobs(datasetId),
      training.getPreprocessing(datasetId).catch(() => ({})),
    ])
    setDs(dsResult)
    setJobs(jobsResult)
    setExcludedFeatures(dsResult.excluded_features || [])
    if (prepResult.target_column) setTarget(prepResult.target_column)
    if (prepResult.problem_type) setProblemType(prepResult.problem_type)
  }

  // Persisted immediately on toggle (not just on Start Training) so the
  // choice survives across sessions and is what predictions use too.
  const toggleExcluded = (col: string) => {
    if (!datasetId) return
    const next = excludedFeatures.includes(col)
      ? excludedFeatures.filter(c => c !== col)
      : [...excludedFeatures, col]
    setExcludedFeatures(next)
    eda.saveExcludedFeatures(datasetId, next).catch(() => {
      // Non-fatal — worst case the next dialog open reloads the last saved state.
    })
  }

  useEffect(() => {
    if (!datasetId) return
    setDsLoading(true)
    loadAll().finally(() => setDsLoading(false))
  }, [datasetId])

  useEffect(() => {
    setMetric('auto')
  }, [problemType])

  useEffect(() => {
    if (!hasActive) return
    pollRef.current = true
    const timer = setInterval(async () => {
      if (!datasetId) return
      const [updated, freshDs] = await Promise.all([
        training.listJobs(datasetId) as Promise<any[]>,
        datasets.get(datasetId) as Promise<any>,
      ])
      setJobs(updated)
      setDs(freshDs)
      const stillActive = updated.some(j => j.status === 'pending' || j.status === 'running') || freshDs?.status === 'processing'
      if (!stillActive) {
        clearInterval(timer)
        pollRef.current = false
      }
    }, 2000)
    return () => { clearInterval(timer); pollRef.current = false }
  }, [hasActive, datasetId])

  const parseHyperparams = () => {
    if (!hyperparamsText.trim()) return undefined
    try {
      return JSON.parse(hyperparamsText)
    } catch {
      return undefined
    }
  }

  const parseTags = () => {
    if (!tagsText.trim()) return undefined
    return tagsText.split(',').map(t => t.trim()).filter(Boolean)
  }

  // Rows whose target cell is empty can't be used for supervised training and
  // AutoGluon rejects them outright. columns_meta already carries the per-column
  // missing count from ingestion, so we can warn before kicking off a long run.
  const missingTargetCount = (): number => {
    if (!target) return 0
    return Number(ds?.columns_meta?.[target]?.missing ?? 0)
  }

  const handleStartClick = () => {
    if (!datasetId || !target) return
    const missing = missingTargetCount()
    if (missing > 0) {
      setConfirmMissing({ count: missing, total: ds?.row_count ?? null })
      return
    }
    doStartTraining(false)
  }

  const doStartTraining = async (dropMissingTarget: boolean) => {
    if (!datasetId || !target) return
    if (isTimeseries && !timestampColumn) return
    setConfirmMissing(null)
    setStarting(true)
    setTrainStatus('loading')
    try {
      if (isTimeseries) {
        await timeseriesApi.start({
          dataset_id: datasetId,
          target_column: target,
          timestamp_column: timestampColumn,
          item_id_column: itemIdColumn || null,
          forecast_horizon: forecastHorizon,
          freq: freq || null,
          time_limit: timeLimit,
          metric,
          presets,
          notes: notes || undefined,
          tags: parseTags(),
          version: version || undefined,
        })
      } else {
        await training.start({
          dataset_id: datasetId,
          target_column: target,
          problem_type: problemType,
          time_limit: timeLimit,
          metric,
          presets,
          hyperparameters: parseHyperparams(),
          notes: notes || undefined,
          tags: parseTags(),
          version: version || undefined,
          drop_missing_target: dropMissingTarget,
        })
      }
      await loadAll()
      setTrainStatus('success')
      setConfigOpen(false)
    } catch {
      setTrainStatus('error')
    }
    setStarting(false)
  }

  const statusBadge = (status: string) => {
    const base = 'inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-full capitalize'
    switch (status) {
      case 'completed':
        return <span className={`${base} bg-green-100 dark:bg-green-900/50 text-green-700 dark:text-green-300`}>
          <span className="w-1.5 h-1.5 rounded-full bg-green-500" /> Completed
        </span>
      case 'running':
        return <span className={`${base} bg-blue-100 dark:bg-blue-900/50 text-blue-700 dark:text-blue-300`}>
          <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" /> Running
        </span>
      case 'pending':
        return <span className={`${base} bg-yellow-100 dark:bg-yellow-900/50 text-yellow-700 dark:text-yellow-300`}>
          <span className="w-1.5 h-1.5 rounded-full bg-yellow-500 animate-pulse" /> Pending
        </span>
      case 'failed':
        return <span className={`${base} bg-red-100 dark:bg-red-900/50 text-red-700 dark:text-red-300`}>
          <span className="w-1.5 h-1.5 rounded-full bg-red-500" /> Failed
        </span>
      default:
        return <span className={`${base} bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-400`}>{status}</span>
    }
  }

  if (dsLoading) {
    return (
      <div>
        <div className="h-4 w-32 bg-slate-200 dark:bg-slate-700 rounded animate-pulse mb-4" />
        <div className="h-8 w-64 bg-slate-200 dark:bg-slate-700 rounded animate-pulse mb-6" />
        <div className="bg-white dark:bg-slate-800 rounded-lg shadow p-6 animate-pulse">
          <div className="h-6 w-48 bg-slate-200 dark:bg-slate-700 rounded mb-4" />
          <div className="grid grid-cols-2 gap-4">
            {[1, 2, 3, 4, 5].map(i => (
              <div key={i} className="h-10 bg-slate-200 dark:bg-slate-700 rounded" />
            ))}
          </div>
          <div className="h-10 w-40 bg-slate-200 dark:bg-slate-700 rounded mt-4" />
        </div>
      </div>
    )
  }

  if (!ds) return <div className="text-slate-500 dark:text-slate-400">Dataset not found</div>

  return (
    <div>
      <div className="flex items-start justify-between gap-4 mb-6">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">Model Training</h1>
            <LibraryBadge library={project?.automl_library} version={project?.automl_library_version} />
          </div>
          <p className="text-slate-500 dark:text-slate-400">{ds.filename}</p>
        </div>
        <button
          onClick={() => { setTrainStatus('idle'); setConfigOpen(true) }}
          disabled={hasActive}
          className="btn-primary flex-shrink-0 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
          </svg>
          New Training Run
        </button>
      </div>

      {hasActive && (
        <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-lg p-4 mb-6">
          <div className="flex items-center gap-3">
            <span className="w-3 h-3 rounded-full bg-blue-500 animate-pulse flex-shrink-0" />
            <div className="flex-1 min-w-0">
              <p className="text-sm font-medium text-blue-800 dark:text-blue-200">Training in progress</p>
              <p className="text-xs text-blue-600 dark:text-blue-400 truncate">
                {ds.training_progress?.current_model
                  ? `Fitting ${ds.training_progress.current_model}…`
                  : ds.training_progress
                    ? 'Finalizing…'
                    : 'Starting…'}
                {ds.training_progress != null && (
                  <> &middot; {ds.training_progress.models_done} model{ds.training_progress.models_done === 1 ? '' : 's'} completed</>
                )}
              </p>
            </div>
            {ds.training_progress?.percent != null && (
              <span className="text-sm font-mono font-semibold text-blue-700 dark:text-blue-300 flex-shrink-0 tabular-nums">
                {Math.round(ds.training_progress.percent)}%
              </span>
            )}
          </div>
          {ds.training_progress?.percent != null && (
            <div className="mt-3 h-1.5 bg-blue-100 dark:bg-blue-900/40 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-500 rounded-full transition-all duration-500 ease-out"
                style={{ width: `${ds.training_progress.percent}%` }}
              />
            </div>
          )}
          <p className="text-xs text-blue-400 dark:text-blue-500 mt-2">
            Progress is time-budget based (elapsed vs. time limit) — the exact model count is real, the percentage is an estimate since AutoGluon decides how many models to fit as it goes.
          </p>
        </div>
      )}

      <Dialog
        open={configOpen}
        onClose={() => setConfigOpen(false)}
        title="Training Configuration"
        subtitle="Configure model training parameters"
        size="3xl"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12a7.5 7.5 0 0015 0m-15 0a7.5 7.5 0 1115 0m-15 0H3m16.5 0H21m-1.5 0H12m-8.457 0a5.583 5.583 0 0110.914 0" />
          </svg>
        }
      >
        <div className="grid grid-cols-2 gap-5">
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">{isTimeseries ? 'Value / Target Column' : 'Target Column'}</label>
            <select value={target} onChange={e => setTarget(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
              <option value="">Select target...</option>
              {Object.keys(ds.columns_meta || {}).map((col: string) => (
                <option key={col} value={col}>{col}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Problem Type</label>
            <select value={problemType} onChange={e => setProblemType(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
              <option value="">Auto-detect</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
              {supportsTimeseries && <option value="timeseries">Time Series</option>}
            </select>
          </div>
          {isTimeseries && (
            <>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Timestamp Column</label>
                <select value={timestampColumn} onChange={e => setTimestampColumn(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
                  <option value="">Select timestamp column...</option>
                  {Object.keys(ds.columns_meta || {}).filter(c => c !== target).map((col: string) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Item / Series ID Column <span className="text-slate-400 font-normal">(optional)</span></label>
                <select value={itemIdColumn} onChange={e => setItemIdColumn(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
                  <option value="">Single series (none)</option>
                  {Object.keys(ds.columns_meta || {}).filter(c => c !== target && c !== timestampColumn).map((col: string) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Forecast Horizon (periods)</label>
                <input type="number" min={1} value={forecastHorizon} onChange={e => setForecastHorizon(Number(e.target.value))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Frequency <span className="text-slate-400 font-normal">(optional, e.g. D, H, W, MS)</span></label>
                <input type="text" value={freq} onChange={e => setFreq(e.target.value)} placeholder="Auto-detect" className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
              </div>
            </>
          )}
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Time Limit (seconds)</label>
            <input type="number" value={timeLimit} onChange={e => setTimeLimit(Number(e.target.value))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
          </div>
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Metric</label>
            <select value={metric} onChange={e => setMetric(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
              {availableMetrics.map(m => (
                <option key={m.value} value={m.value}>{m.label}</option>
              ))}
            </select>
          </div>
          <div className="col-span-2">
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Preset</label>
            <div className={`grid gap-2 ${isTimeseries ? 'grid-cols-4' : 'grid-cols-5'}`}>
              {(isTimeseries ? [
                { value: 'fast_training', label: 'Fast', desc: 'Quick baseline' },
                { value: 'medium_quality', label: 'Medium', desc: 'Balanced' },
                { value: 'high_quality', label: 'High', desc: 'Accurate' },
                { value: 'best_quality', label: 'Best', desc: 'Maximum' },
              ] : [
                { value: 'medium_quality', label: 'Medium', desc: 'Quick baseline' },
                { value: 'good_quality', label: 'Good', desc: 'Balanced' },
                { value: 'high_quality', label: 'High', desc: 'Accurate' },
                { value: 'best_quality', label: 'Best', desc: 'Maximum' },
                { value: 'optimize_for_deployment', label: 'Deploy', desc: 'Optimized' },
              ]).map(p => (
                <button key={p.value} onClick={() => setPresets(p.value)} className={`relative rounded-lg border px-3 py-3 text-left transition-all ${
                  presets === p.value
                    ? 'border-brand-500 bg-brand-50 dark:bg-brand-900/20 ring-2 ring-brand-500/30'
                    : 'border-slate-200 dark:border-slate-600 bg-white dark:bg-slate-700 hover:border-slate-300 dark:hover:border-slate-500'
                }`}>
                  <span className={`block text-sm font-medium ${presets === p.value ? 'text-brand-700 dark:text-brand-300' : 'text-slate-700 dark:text-slate-200'}`}>{p.label}</span>
                  <span className={`block text-xs mt-0.5 ${presets === p.value ? 'text-brand-500 dark:text-brand-400' : 'text-slate-400'}`}>{p.desc}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {ds.bias_report?.flagged_columns?.length > 0 && (
          <div className="mt-5 pt-4 border-t border-slate-100 dark:border-slate-700">
            <div className="flex items-center gap-2 mb-1">
              <svg className="w-4 h-4 text-amber-500 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
              </svg>
              <label className="block text-sm font-medium text-slate-700 dark:text-slate-300">Potential Bias Fields</label>
            </div>
            <p className="text-xs text-slate-400 dark:text-slate-500 mb-3">
              Flagged by the bias report on the EDA page. Check a field to exclude it from training (and from predictions made with the resulting model).
            </p>
            <div className="space-y-1.5">
              {ds.bias_report.flagged_columns
                .filter((col: string) => col !== target)
                .map((col: string) => {
                  const info = ds.bias_report.columns[col]
                  const riskClass = info.risk_level === 'high'
                    ? 'text-red-600 dark:text-red-400 bg-red-50 dark:bg-red-900/30 border-red-200 dark:border-red-800'
                    : info.risk_level === 'medium'
                      ? 'text-amber-600 dark:text-amber-400 bg-amber-50 dark:bg-amber-900/30 border-amber-200 dark:border-amber-800'
                      : 'text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-700 border-slate-200 dark:border-slate-600'
                  const checked = excludedFeatures.includes(col)
                  return (
                    <label key={col} className={`flex items-start gap-2.5 px-3 py-2 rounded-lg border cursor-pointer transition-all ${
                      checked ? 'border-brand-300 dark:border-brand-700 bg-brand-50/50 dark:bg-brand-900/10' : 'border-slate-200 dark:border-slate-700 hover:border-slate-300 dark:hover:border-slate-600'
                    }`}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleExcluded(col)}
                        className="mt-0.5 rounded border-slate-300 dark:border-slate-600 text-brand-600 focus:ring-brand-500/30"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-medium text-slate-800 dark:text-slate-200">{col}</span>
                          <span className={`text-[11px] font-medium px-1.5 py-0.5 rounded-full border capitalize ${riskClass}`}>{info.risk_level} risk</span>
                        </div>
                        {info.reasons?.[0] && (
                          <p className="text-xs text-slate-400 dark:text-slate-500 mt-0.5">{info.reasons[0]}</p>
                        )}
                      </div>
                    </label>
                  )
                })}
            </div>
          </div>
        )}

        <div className="mt-5 pt-4 border-t border-slate-100 dark:border-slate-700">
          <button onClick={() => setShowAdvanced(!showAdvanced)} className="flex items-center gap-2 text-sm font-medium text-slate-600 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200 transition-colors">
            <svg className={`w-4 h-4 transition-transform ${showAdvanced ? 'rotate-90' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7" />
            </svg>
            Advanced Configuration
          </button>
          {showAdvanced && (
            <div className="mt-4 grid grid-cols-2 gap-4">
              {!isTimeseries && (
                <div className="col-span-2">
                  <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Hyperparameters (JSON)</label>
                  <textarea value={hyperparamsText} onChange={e => setHyperparamsText(e.target.value)} rows={3} placeholder='{"GBM": {"num_boost_round": 100}}' className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm font-mono focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
                </div>
              )}
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Notes</label>
                <input type="text" value={notes} onChange={e => setNotes(e.target.value)} placeholder="Experiment description" className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Tags (comma separated)</label>
                <input type="text" value={tagsText} onChange={e => setTagsText(e.target.value)} placeholder="baseline, lr_search" className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Version</label>
                <input type="text" value={version} onChange={e => setVersion(e.target.value)} placeholder="v1.0" className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all" />
              </div>
            </div>
          )}
        </div>
        <button onClick={handleStartClick} disabled={starting || hasActive || !target || (isTimeseries && !timestampColumn)} className="mt-6 w-full bg-gradient-to-r from-brand-600 to-cyan-600 hover:from-brand-700 hover:to-cyan-700 text-white px-6 py-2.5 rounded-lg text-sm font-medium disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center gap-2 transition-all shadow-sm">
          {starting ? (
            <>
              <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
              </svg>
              Starting Training...
            </>
          ) : hasActive ? (
            <>
              <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
              Training in progress...
            </>
          ) : (
            <>
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M14.25 6.087c0-.355.186-.676.401-.959.221-.29.349-.634.349-1.003 0-1.036-1.007-1.875-2.25-1.875s-2.25.84-2.25 1.875c0 .369.128.713.349 1.003.215.283.401.604.401.959v0a.64.64 0 01-.657.643 48.39 48.39 0 01-4.163-.3c.186 1.613.293 3.25.315 4.907a.656.656 0 01-.658.663v0c-.355 0-.676-.186-.959-.401a1.647 1.647 0 00-1.003-.349c-1.036 0-1.875 1.007-1.875 2.25s.84 2.25 1.875 2.25c.369 0 .713-.128 1.003-.349.283-.215.604-.401.959-.401v0c.31 0 .555.26.532.57a48.039 48.039 0 01-.642 5.056c1.518.19 3.058.309 4.616.354a.64.64 0 00.657-.643v0c0-.355-.186-.676-.401-.959a1.647 1.647 0 01-.349-1.003c0-1.035 1.007-1.875 2.25-1.875s2.25.84 2.25 1.875c0 .369-.128.713-.349 1.003-.215.283-.401.604-.401.959v0c0 .333.277.599.61.58a48.1 48.1 0 005.427-.63 48.05 48.05 0 00.582-4.717.532.532 0 00-.533-.57v0c-.355 0-.676.186-.959.401-.29.221-.634.349-1.003.349-1.035 0-1.875-1.007-1.875-2.25s.84-2.25 1.875-2.25c.369 0 .713.128 1.003.349.283.215.604.401.959.401v0a.656.656 0 00.658-.663 48.422 48.422 0 00-.37-5.36c-1.886.342-3.81.574-5.766.689a.578.578 0 01-.61-.58v0z" />
              </svg>
              Start Training
            </>
          )}
        </button>
        <ActionStatus status={trainStatus} successText="Training started" errorText="Training failed to start" onDismissError={() => setTrainStatus('idle')} className="mt-3 justify-center w-full" />
      </Dialog>

      {jobs.length > 0 && (
        <div className="bg-white dark:bg-slate-800 rounded-lg shadow overflow-hidden transition-colors">
          <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-700 flex items-center justify-between">
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Training Jobs</h2>
            {hasActive && <span className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/30 px-2.5 py-1 rounded-full border border-blue-200 dark:border-blue-800">
              <svg className="w-3 h-3 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
              </svg>
              Auto-refreshing
            </span>}
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="bg-slate-50 dark:bg-slate-700">
                  <th className="px-4 py-3 text-left text-slate-500 dark:text-slate-300 font-medium">Model</th>
                  <th className="px-4 py-3 text-left text-slate-500 dark:text-slate-300 font-medium">Target</th>
                  <th className="px-4 py-3 text-left text-slate-500 dark:text-slate-300 font-medium">Problem</th>
                  <th className="px-4 py-3 text-left text-slate-500 dark:text-slate-300 font-medium">Status</th>
                  <th className="px-4 py-3 text-right text-slate-500 dark:text-slate-300 font-medium">Score</th>
                  <th className="px-4 py-3 text-right text-slate-500 dark:text-slate-300 font-medium">Time (s)</th>
                  <th className="px-4 py-3 text-left text-slate-500 dark:text-slate-300 font-medium">Rank</th>
                  <th className="px-4 py-3 text-left text-slate-500 dark:text-slate-300 font-medium">Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-700">
                {jobs.map((job: any) => (
                  <tr key={job.id} className={`hover:bg-slate-50 dark:hover:bg-slate-700 transition-colors ${
                    (job.status === 'running' || job.status === 'pending') ? 'bg-blue-50/50 dark:bg-blue-900/10' : ''
                  }`}>
                    <td className="px-4 py-3 font-medium text-slate-900 dark:text-slate-100">{job.model_name || '—'}</td>
                    <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{job.target_column || '—'}</td>
                    <td className="px-4 py-3 text-slate-700 dark:text-slate-300 capitalize">{job.problem_type || '—'}</td>
                    <td className="px-4 py-3">{statusBadge(job.status)}</td>
                    <td className="px-4 py-3 text-right font-mono text-slate-700 dark:text-slate-300">
                      {job.best_score != null ? `${job.best_score.toFixed(4)}` : '—'}
                    </td>
                    <td className="px-4 py-3 text-right text-slate-500 dark:text-slate-400">
                      {job.training_time_seconds != null ? job.training_time_seconds.toFixed(1) : '—'}
                    </td>
                    <td className="px-4 py-3 text-slate-500 dark:text-slate-400">
                      {job.leaderboard_rank != null ? `#${job.leaderboard_rank}` : '—'}
                    </td>
                    <td className="px-4 py-3 text-slate-500 dark:text-slate-400">
                      <div className="flex flex-col gap-1">
                        {job.notes && <span className="text-xs truncate max-w-[120px]">{job.notes}</span>}
                        {job.tags?.length > 0 && (
                          <div className="flex flex-wrap gap-1">
                            {(job.tags as string[]).slice(0, 3).map((t: string) => (
                              <span key={t} className="inline-block px-1.5 py-0.5 text-xs rounded bg-slate-100 dark:bg-slate-600 text-slate-600 dark:text-slate-300">{t}</span>
                            ))}
                          </div>
                        )}
                        {job.version && <span className="text-xs text-brand-500 dark:text-brand-400">v{job.version}</span>}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!hasActive && jobs.every(j => j.status === 'completed') && (
            <div className="px-6 py-3 bg-green-50 dark:bg-green-900/10 border-t border-green-200 dark:border-green-800 text-sm text-green-700 dark:text-green-300">
              All training jobs completed. View the <button onClick={() => navigate(`/projects/${projectId}/leaderboard`)} className="underline font-medium">Leaderboard</button> to compare models.
            </div>
          )}
          {jobs.some(j => j.status === 'failed') && (
            <div className="px-6 py-3 bg-red-50 dark:bg-red-900/10 border-t border-red-200 dark:border-red-800 text-sm text-red-700 dark:text-red-300">
              <p className="font-medium">Some training jobs failed.</p>
              {ds?.error_message
                ? <p className="mt-1 font-mono text-xs whitespace-pre-wrap break-words">{ds.error_message}</p>
                : <p className="mt-1">Check the Celery worker logs for details.</p>}
            </div>
          )}
        </div>
      )}

      {!hasActive && jobs.length === 0 && ds?.status === 'failed' && (
        <div className="bg-red-50 dark:bg-red-900/10 border border-red-200 dark:border-red-800 rounded-lg p-6 transition-colors">
          <p className="text-red-700 dark:text-red-300 font-medium text-center">Training failed</p>
          {ds?.error_message
            ? <p className="text-red-500 dark:text-red-400 text-xs mt-2 font-mono whitespace-pre-wrap break-words">{ds.error_message}</p>
            : <p className="text-red-500 dark:text-red-400 text-sm mt-1 text-center">Check the Celery worker logs for details.</p>}
        </div>
      )}

      {!hasActive && jobs.length === 0 && (!ds?.status || ds?.status === 'ready') && (
        <div className="bg-white dark:bg-slate-800 rounded-lg shadow p-12 text-center transition-colors">
          <p className="text-slate-500 dark:text-slate-400">No training jobs yet. Configure and start training above.</p>
        </div>
      )}

      <Dialog
        open={!!confirmMissing}
        onClose={() => setConfirmMissing(null)}
        title="Missing values in target"
        size="sm"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
          </svg>
        }
        footer={confirmMissing && <>
          <button onClick={() => setConfirmMissing(null)} className="px-4 py-2 text-sm font-medium rounded-lg border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 transition-colors">
            Cancel
          </button>
          <button onClick={() => doStartTraining(true)} className="px-4 py-2 text-sm font-medium rounded-lg bg-amber-600 hover:bg-amber-700 text-white transition-colors inline-flex items-center gap-2">
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M14.74 9l-.346 9m-4.788 0L9.26 9m9.968-3.21c.342.052.682.107 1.022.166m-1.022-.165L18.16 19.673a2.25 2.25 0 01-2.244 2.077H8.084a2.25 2.25 0 01-2.244-2.077L4.772 5.79m14.456 0a48.108 48.108 0 00-3.478-.397m-12 .562c.34-.059.68-.114 1.022-.165m0 0a48.11 48.11 0 013.478-.397m7.5 0v-.916c0-1.18-.91-2.164-2.09-2.201a51.964 51.964 0 00-3.32 0c-1.18.037-2.09 1.022-2.09 2.201v.916m7.5 0a48.667 48.667 0 00-7.5 0" />
            </svg>
            Drop rows &amp; train
          </button>
        </>}
      >
        {confirmMissing && <>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            The target column <span className="font-medium text-slate-900 dark:text-slate-100">"{target}"</span> has{' '}
            <span className="font-semibold text-amber-600 dark:text-amber-400">{confirmMissing.count.toLocaleString()}</span>
            {confirmMissing.total ? <> of {confirmMissing.total.toLocaleString()}</> : null} row(s) with missing values.
          </p>
          <p className="text-sm text-slate-600 dark:text-slate-300 mt-2">
            Rows without a label can't be used for training. Drop them and train on the remaining
            {confirmMissing.total ? <> {(confirmMissing.total - confirmMissing.count).toLocaleString()}</> : null} row(s)?
          </p>
        </>}
      </Dialog>
    </div>
  )
}
