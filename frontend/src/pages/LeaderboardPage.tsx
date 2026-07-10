import { useState, useEffect } from 'react'
import { useParams } from 'react-router-dom'
import { training, datasets as datasetsApi, timeseries as timeseriesApi } from '../api'
import ActionStatus from '../components/ActionStatus'
import type { ActionStatusType } from '../components/ActionStatus'
import Dialog from '../components/Dialog'
import LibraryBadge from '../components/LibraryBadge'
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Line, ComposedChart } from 'recharts'

const MEDAL_COLORS = ['#FFD700', '#C0C0C0', '#CD7F32']

const METRIC_LABELS: Record<string, string> = {
  root_mean_squared_error: 'RMSE',
  mean_absolute_error: 'MAE',
  mean_squared_error: 'MSE',
  median_absolute_error: 'MedAE',
  mean_absolute_percentage_error: 'MAPE',
  symmetric_mean_absolute_percentage_error: 'SMAPE',
  r2: 'R²',
  roc_auc: 'ROC AUC',
  log_loss: 'Log Loss',
  f1: 'F1',
  accuracy: 'Accuracy',
}

function metricLabel(metric: string | undefined | null): string {
  if (!metric) return ''
  return METRIC_LABELS[metric] || metric.replace(/_/g, ' ')
}

export default function LeaderboardPage() {
  const { projectId } = useParams()
  const [entries, setEntries] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [selectedModel, setSelectedModel] = useState<string | null>(null)
  const [activePanel, setActivePanel] = useState<'fi' | 'viz' | 'shap' | 'cohort' | 'forecast' | null>(null)
  const [fiData, setFiData] = useState<any[] | null>(null)
  const [vizData, setVizData] = useState<any>(null)
  const [shapData, setShapData] = useState<any>(null)
  const [cohortData, setCohortData] = useState<any>(null)
  const [forecastData, setForecastData] = useState<any>(null)
  const [fiLoading, setFiLoading] = useState(false)
  const [vizLoading, setVizLoading] = useState(false)
  const [shapLoading, setShapLoading] = useState(false)
  const [cohortLoading, setCohortLoading] = useState(false)
  const [forecastLoading, setForecastLoading] = useState(false)
  const [fiStatus, setFiStatus] = useState<ActionStatusType>('idle')
  const [vizStatus, setVizStatus] = useState<ActionStatusType>('idle')
  const [shapStatus, setShapStatus] = useState<ActionStatusType>('idle')
  const [cohortStatus, setCohortStatus] = useState<ActionStatusType>('idle')
  const [forecastStatus, setForecastStatus] = useState<ActionStatusType>('idle')
  const [editingNotes, setEditingNotes] = useState<string | null>(null)
  const [editValues, setEditValues] = useState<{notes: string; tags: string; version: string}>({notes: '', tags: '', version: ''})
  const [datasetList, setDatasetList] = useState<any[]>([])
  const [compareEntry, setCompareEntry] = useState<any>(null)
  const [compareDatasetId, setCompareDatasetId] = useState('')
  const [compareResult, setCompareResult] = useState<any>(null)
  const [comparing, setComparing] = useState(false)
  const [compareStatus, setCompareStatus] = useState<ActionStatusType>('idle')
  const [exportEntry, setExportEntry] = useState<any>(null)
  const [exporting, setExporting] = useState<'dockerfile' | 'onnx' | null>(null)

  useEffect(() => {
    if (!projectId) return
    setLoading(true)
    training.leaderboard(projectId).then((d: any) => {
      setEntries(d as any[])
      setLoading(false)
    })
    datasetsApi.list(projectId).then((d: any) => setDatasetList((d as any[]).filter(ds => ds.target_column)))
  }, [projectId])

  const downloadFromResponse = async (res: Response, fallbackName: string) => {
    const blob = await res.blob()
    const disposition = res.headers.get('content-disposition') || ''
    const match = disposition.match(/filename="?(.+?)"?$/)
    const name = match ? match[1] : fallbackName
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = name
    a.click()
    URL.revokeObjectURL(url)
  }

  const handleDownload = async (modelId: string) => {
    try {
      const res = await training.downloadModel(modelId)
      await downloadFromResponse(res, `model-${modelId.slice(0, 8)}.zip`)
    } catch {
      alert('Failed to download model')
    }
  }

  // Errors from the export endpoints are FastAPI's raw {"detail": "..."} body
  // (api/index.ts's handleResponse throws the unparsed text) — pull out the
  // clean message rather than showing the user a JSON blob.
  const errorDetail = (e: any, fallback: string) => {
    try {
      return JSON.parse(e?.message)?.detail || fallback
    } catch {
      return fallback
    }
  }

  const handleExportDockerfile = async (modelId: string, modelName: string) => {
    setExporting('dockerfile')
    try {
      const res = await training.exportDockerfile(modelId)
      await downloadFromResponse(res, `${modelName.replace(/\//g, '_')}_docker_export.zip`)
    } catch (e) {
      alert(errorDetail(e, 'Failed to export Dockerfile bundle'))
    }
    setExporting(null)
  }

  const handleExportOnnx = async (modelId: string, modelName: string) => {
    setExporting('onnx')
    try {
      const res = await training.exportOnnx(modelId)
      await downloadFromResponse(res, `${modelName.replace(/\//g, '_')}_onnx_export.zip`)
    } catch (e) {
      alert(errorDetail(e, 'ONNX export failed'))
    }
    setExporting(null)
  }

  const loadFeatureImportance = async (modelId: string) => {
    if (!projectId) return
    setFiLoading(true)
    setFiStatus('loading')
    setActivePanel('fi')
    setSelectedModel(modelId)
    try {
      const data = await training.getFeatureImportance(projectId, modelId) as any
      setFiData(data.features || [])
      setFiStatus('success')
    } catch {
      setFiData([])
      setFiStatus('error')
    }
    setFiLoading(false)
  }

  const loadVisualizations = async (modelId: string) => {
    if (!projectId) return
    setVizLoading(true)
    setVizStatus('loading')
    setActivePanel('viz')
    setSelectedModel(modelId)
    try {
      const data = await training.getModelVisualizations(projectId, modelId) as any
      setVizData(data.plots || {})
      setVizStatus('success')
    } catch {
      setVizData(null)
      setVizStatus('error')
    }
    setVizLoading(false)
  }

  const loadShap = async (modelId: string) => {
    if (!projectId) return
    setShapLoading(true)
    setShapStatus('loading')
    setActivePanel('shap')
    setSelectedModel(modelId)
    try {
      const data = await training.getShapValues(projectId, modelId) as any
      setShapData(data)
      setShapStatus('success')
    } catch {
      setShapData(null)
      setShapStatus('error')
    }
    setShapLoading(false)
  }

  const loadCohortAnalysis = async (modelId: string) => {
    if (!projectId) return
    setCohortLoading(true)
    setCohortStatus('loading')
    setActivePanel('cohort')
    setSelectedModel(modelId)
    try {
      const data = await training.getCohortAnalysis(projectId, modelId) as any
      setCohortData(data)
      setCohortStatus('success')
    } catch {
      setCohortData(null)
      setCohortStatus('error')
    }
    setCohortLoading(false)
  }

  const loadForecast = async (modelId: string) => {
    setForecastLoading(true)
    setForecastStatus('loading')
    setActivePanel('forecast')
    setSelectedModel(modelId)
    try {
      const data = await timeseriesApi.getForecast(modelId) as any
      setForecastData(data)
      setForecastStatus('success')
    } catch {
      setForecastData(null)
      setForecastStatus('error')
    }
    setForecastLoading(false)
  }

  const openCompare = (entry: any) => {
    setCompareEntry(entry)
    setCompareResult(null)
    setCompareStatus('idle')
    setCompareDatasetId(datasetList[0]?.id || '')
  }

  const runCompare = async () => {
    if (!compareEntry || !compareDatasetId) return
    setComparing(true)
    setCompareStatus('loading')
    try {
      const result = await training.compare({
        challenger_model_id: compareEntry.model_id,
        source_dataset_id: compareDatasetId,
      })
      setCompareResult(result)
      setCompareStatus('success')
    } catch {
      setCompareResult(null)
      setCompareStatus('error')
    }
    setComparing(false)
  }

  const openNotesEditor = (entry: any) => {
    setEditingNotes(entry.model_id)
    setEditValues({
      notes: entry.notes || '',
      tags: (entry.tags || []).join(', '),
      version: entry.version || '',
    })
  }

  const saveNotes = async () => {
    if (!editingNotes) return
    try {
      await training.updateModel(editingNotes, {
        notes: editValues.notes || null,
        tags: editValues.tags ? editValues.tags.split(',').map((t: string) => t.trim()).filter(Boolean) : [],
        version: editValues.version || null,
      })
      setEntries(entries.map(e =>
        e.model_id === editingNotes
          ? { ...e, notes: editValues.notes, tags: editValues.tags ? editValues.tags.split(',').map((t: string) => t.trim()).filter(Boolean) : [], version: editValues.version }
          : e
      ))
      setEditingNotes(null)
    } catch {
      alert('Failed to save notes')
    }
  }

  if (loading) {
    return (
      <div>
        <div className="h-4 w-32 bg-slate-200 dark:bg-slate-700 rounded animate-pulse mb-6" />
        {[1, 2, 3].map(i => (
          <div key={i} className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-5 mb-3 animate-pulse">
            <div className="flex items-center gap-4">
              <div className="w-10 h-10 rounded-full bg-slate-200 dark:bg-slate-700" />
              <div className="flex-1">
                <div className="h-4 w-32 bg-slate-200 dark:bg-slate-700 rounded mb-2" />
                <div className="h-3 w-48 bg-slate-200 dark:bg-slate-700 rounded" />
              </div>
              <div className="h-3 w-20 bg-slate-200 dark:bg-slate-700 rounded" />
            </div>
          </div>
        ))}
      </div>
    )
  }

  if (entries.length === 0) {
    return <div className="text-slate-500 dark:text-slate-400 text-center py-12">No models trained yet.</div>
  }

  // Entries are already sorted best-first by leaderboard_rank; use that
  // model's direction as the shared frame for the relative-fill bars below.
  // (A project's leaderboard is normally all one metric — mixing metrics
  // across datasets isn't something this bar visualization tries to handle.)
  const greaterIsBetter = entries.find(e => e.score != null)?.greater_is_better ?? true
  const scores = entries.filter(e => e.score != null).map(e => e.score)
  const bestScore = greaterIsBetter ? Math.max(...scores) : Math.min(...scores)
  const worstScore = greaterIsBetter ? Math.min(...scores) : Math.max(...scores)
  const scoreRange = Math.abs(bestScore - worstScore) || 1

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">Leaderboard</h1>
            <LibraryBadge library={entries[0]?.library} />
          </div>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">{entries.length} model{entries.length !== 1 ? 's' : ''} trained</p>
        </div>
      </div>

      <div className="space-y-3">
        {entries.map((entry, idx) => {
          const scorePercent = entry.score != null
            ? (Math.abs(entry.score - worstScore) / scoreRange) * 100
            : 0
          return (
            <div key={entry.model_id} className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-5 hover:shadow-md transition-shadow">
              <div className="flex items-center gap-4">
                <div className="flex-shrink-0 w-10 h-10 rounded-full flex items-center justify-center text-sm font-bold" style={{ backgroundColor: idx < 3 ? MEDAL_COLORS[idx] + '30' : '#f3f4f6', color: idx < 3 ? MEDAL_COLORS[idx] : '#9ca3af' }}>
                  {idx < 3 ? ['🥇', '🥈', '🥉'][idx] : `#${idx + 1}`}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-slate-900 dark:text-slate-100 truncate">{entry.model_name}</span>
                    {entry.notes && <span className="text-xs text-slate-400 truncate">— {entry.notes}</span>}
                    {entry.version && <span className="text-xs px-1.5 py-0.5 rounded bg-brand-100 dark:bg-brand-900/30 text-brand-600 dark:text-brand-400">v{entry.version}</span>}
                    {entry.tags?.length > 0 && (entry.tags as string[]).slice(0, 3).map((t: string) => (
                      <span key={t} className="text-xs px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-600 text-slate-600 dark:text-slate-300">{t}</span>
                    ))}
                  </div>
                  {entry.score != null && (
                    <div className="mt-2 flex items-center gap-3">
                      <div className="flex-1 h-2 bg-slate-100 dark:bg-slate-700 rounded-full overflow-hidden">
                        <div className="h-full rounded-full bg-gradient-to-r from-brand-500 to-cyan-500 transition-all" style={{ width: `${scorePercent}%` }} />
                      </div>
                      <span className="text-sm font-mono font-medium text-slate-700 dark:text-slate-300 whitespace-nowrap">
                        {entry.score.toFixed(4)}
                      </span>
                      <span className="text-xs text-slate-400 dark:text-slate-500">{metricLabel(entry.metric)}</span>
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-1.5 flex-shrink-0">
                  <button onClick={() => openNotesEditor(entry)} className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 hover:bg-slate-100 dark:hover:bg-slate-700 dark:hover:text-slate-300 transition-all" title="Edit notes">
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M16.862 4.487l1.687-1.688a1.875 1.875 0 112.652 2.652L10.582 16.07a4.5 4.5 0 01-1.897 1.13L6 18l.8-2.685a4.5 4.5 0 011.13-1.897l8.932-8.931zm0 0L19.5 7.125M18 14v4.75A2.25 2.25 0 0115.75 21H5.25A2.25 2.25 0 013 18.75V8.25A2.25 2.25 0 015.25 6H10" />
                    </svg>
                  </button>
                  {entry.is_timeseries ? (
                    <button onClick={() => loadForecast(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-indigo-600 hover:bg-indigo-50 dark:hover:bg-indigo-900/20 dark:hover:text-indigo-400 transition-all" title="View Forecast">
                      <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.5l4.5-5.25L12 12l3.75-6.75L21 10.5M3 19.5h18" />
                      </svg>
                    </button>
                  ) : (
                    <>
                      <button onClick={() => loadFeatureImportance(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-brand-600 hover:bg-brand-50 dark:hover:bg-brand-900/20 dark:hover:text-brand-400 transition-all" title="Feature Importance">
                        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
                        </svg>
                      </button>
                      {entry.supports_shap !== false && (
                        <button onClick={() => loadShap(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-orange-600 hover:bg-orange-50 dark:hover:bg-orange-900/20 dark:hover:text-orange-400 transition-all" title="SHAP Explainability">
                          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                            <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 15l4.5-4.5 4.5 4.5m0-6l4.5-4.5 4.5 4.5" />
                          </svg>
                        </button>
                      )}
                      <button onClick={() => loadCohortAnalysis(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-amber-600 hover:bg-amber-50 dark:hover:bg-amber-900/20 dark:hover:text-amber-400 transition-all" title="Cohort Analysis (bias/fairness)">
                        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M15 19.128a9.38 9.38 0 002.625.372 9.337 9.337 0 004.121-.952 4.125 4.125 0 00-7.533-2.493M15 19.128v-.003c0-1.113-.285-2.16-.786-3.07M15 19.128v.106A12.318 12.318 0 018.624 21c-2.331 0-4.512-.645-6.374-1.766l-.001-.109a6.375 6.375 0 0111.964-3.07M12 6.375a3.375 3.375 0 11-6.75 0 3.375 3.375 0 016.75 0zm8.25 2.25a2.625 2.625 0 11-5.25 0 2.625 2.625 0 015.25 0z" />
                        </svg>
                      </button>
                      <button onClick={() => openCompare(entry)} className="p-1.5 rounded-lg text-slate-400 hover:text-cyan-600 hover:bg-cyan-50 dark:hover:bg-cyan-900/20 dark:hover:text-cyan-400 transition-all" title="Compare vs Champion">
                        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M10.5 6a7.5 7.5 0 100 15h3a7.5 7.5 0 100-15h-3zm0 0v15" />
                        </svg>
                      </button>
                      <button onClick={() => loadVisualizations(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-emerald-600 hover:bg-emerald-50 dark:hover:bg-emerald-900/20 dark:hover:text-emerald-400 transition-all" title="Visualizations">
                        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M10.5 6a7.5 7.5 0 107.5 7.5h-7.5V6z" />
                          <path strokeLinecap="round" strokeLinejoin="round" d="M13.5 10.5H21A7.5 7.5 0 0013.5 3v7.5z" />
                        </svg>
                      </button>
                    </>
                  )}
                  <button onClick={() => setExportEntry(entry)} className="p-1.5 rounded-lg text-slate-400 hover:text-blue-600 hover:bg-blue-50 dark:hover:bg-blue-900/20 dark:hover:text-blue-400 transition-all" title="Export">
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" />
                    </svg>
                  </button>
                </div>
              </div>
              {entry.time_fit != null && (
                <div className="mt-2 text-xs text-slate-400 dark:text-slate-500 ml-14">
                  Fit time: {entry.time_fit.toFixed(1)}s
                </div>
              )}
            </div>
          )
        })}
      </div>

      {editingNotes && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40" onClick={() => setEditingNotes(null)}>
          <div className="bg-white dark:bg-slate-800 rounded-xl shadow-xl p-6 w-full max-w-md mx-4" onClick={e => e.stopPropagation()}>
            <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-4">Edit Model Notes</h3>
            <div className="space-y-3">
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Notes</label>
                <textarea value={editValues.notes} onChange={e => setEditValues(v => ({...v, notes: e.target.value}))} rows={3} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm" />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Tags (comma separated)</label>
                <input value={editValues.tags} onChange={e => setEditValues(v => ({...v, tags: e.target.value}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm" />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Version</label>
                <input value={editValues.version} onChange={e => setEditValues(v => ({...v, version: e.target.value}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm" />
              </div>
            </div>
            <div className="flex justify-end gap-2 mt-6">
              <button onClick={() => setEditingNotes(null)} className="px-4 py-2 text-sm font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-700 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-600 transition-colors">Cancel</button>
              <button onClick={saveNotes} className="px-4 py-2 text-sm font-medium text-white bg-gradient-to-r from-brand-600 to-cyan-600 rounded-lg hover:from-brand-700 hover:to-cyan-700 transition-all">Save</button>
            </div>
          </div>
        </div>
      )}

      <Dialog
        open={!!compareEntry}
        onClose={() => setCompareEntry(null)}
        title="Compare vs Champion"
        subtitle={compareEntry ? `${compareEntry.model_name} as challenger` : undefined}
        size="md"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M10.5 6a7.5 7.5 0 100 15h3a7.5 7.5 0 100-15h-3zm0 0v15" />
          </svg>
        }
        footer={<>
          <button onClick={() => setCompareEntry(null)} className="px-4 py-2 text-sm font-medium rounded-lg border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 transition-colors">
            Close
          </button>
          <button onClick={runCompare} disabled={comparing || !compareDatasetId} className="px-4 py-2 text-sm font-medium rounded-lg bg-gradient-to-r from-brand-600 to-cyan-600 hover:from-brand-700 hover:to-cyan-700 text-white disabled:opacity-40 transition-all">
            {comparing ? 'Comparing…' : 'Run Comparison'}
          </button>
        </>}
      >
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Labeled dataset to evaluate on</label>
            <select value={compareDatasetId} onChange={e => setCompareDatasetId(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm">
              {datasetList.length === 0 && <option value="">No labeled datasets in this project</option>}
              {datasetList.map(ds => (
                <option key={ds.id} value={ds.id}>{ds.filename} (target: {ds.target_column})</option>
              ))}
            </select>
            <p className="text-xs text-slate-400 dark:text-slate-500 mt-1.5">
              Both the champion (or best-ranked model, if none is set) and this challenger get scored on the same data — a real comparison, not just their original leaderboard scores from possibly different test splits.
            </p>
          </div>

          <ActionStatus status={compareStatus} errorText="Comparison failed" onDismissError={() => setCompareStatus('idle')} />

          {compareResult && (
            <div className="space-y-3">
              <div className={`rounded-lg border p-4 ${
                compareResult.winner === 'tie' ? 'border-slate-200 dark:border-slate-700' :
                compareResult.winner === 'challenger' ? 'border-emerald-200 dark:border-emerald-800 bg-emerald-50/50 dark:bg-emerald-900/10' :
                'border-slate-200 dark:border-slate-700'
              }`}>
                <p className="text-sm font-medium text-slate-900 dark:text-slate-100 mb-2">
                  {compareResult.winner === 'tie' ? 'Tie — no meaningful difference' :
                   compareResult.winner === 'challenger' ? `${compareResult.challenger.model_name} wins` :
                   `${compareResult.champion.model_name} (champion) wins`}
                </p>
                <div className="grid grid-cols-2 gap-3">
                  <div className="bg-slate-50 dark:bg-slate-700/50 rounded-lg p-3">
                    <p className="text-xs text-slate-400 dark:text-slate-500 mb-0.5">Champion — {compareResult.champion.model_name}</p>
                    <p className="text-lg font-mono font-semibold text-slate-800 dark:text-slate-200">{compareResult.champion.value}</p>
                    <p className="text-xs text-slate-400 dark:text-slate-500">{metricLabel(compareResult.champion.name)}</p>
                  </div>
                  <div className={`rounded-lg p-3 ${compareResult.winner === 'challenger' ? 'bg-emerald-100 dark:bg-emerald-900/30' : 'bg-slate-50 dark:bg-slate-700/50'}`}>
                    <p className="text-xs text-slate-400 dark:text-slate-500 mb-0.5">Challenger — {compareResult.challenger.model_name}</p>
                    <p className="text-lg font-mono font-semibold text-slate-800 dark:text-slate-200">{compareResult.challenger.value}</p>
                    <p className="text-xs text-slate-400 dark:text-slate-500">{metricLabel(compareResult.challenger.name)}</p>
                  </div>
                </div>
                <p className="text-xs text-slate-400 dark:text-slate-500 mt-2">
                  Delta: <span className="font-mono">{compareResult.delta > 0 ? '+' : ''}{compareResult.delta}</span> &middot; evaluated on {compareResult.dataset_used} ({compareResult.champion.n.toLocaleString()} rows)
                </p>
              </div>
            </div>
          )}
        </div>
      </Dialog>

      <Dialog
        open={!!exportEntry}
        onClose={() => { if (!exporting) setExportEntry(null) }}
        title="Export Model"
        subtitle={exportEntry?.model_name}
        size="md"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" />
          </svg>
        }
      >
        <div className="space-y-3">
          <button
            onClick={() => handleDownload(exportEntry.model_id)}
            className="w-full flex items-center gap-3 p-3.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-brand-300 dark:hover:border-brand-600 hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-all text-left"
          >
            <div className="w-9 h-9 rounded-lg bg-slate-100 dark:bg-slate-700 flex items-center justify-center flex-shrink-0 text-slate-500 dark:text-slate-400">
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M20.25 6.375c0 2.278-3.694 4.125-8.25 4.125S3.75 8.653 3.75 6.375m16.5 0c0-2.278-3.694-4.125-8.25-4.125S3.75 4.097 3.75 6.375m16.5 0v11.25c0 2.278-3.694 4.125-8.25 4.125s-8.25-1.847-8.25-4.125V6.375" />
              </svg>
            </div>
            <div className="min-w-0">
              <p className="text-sm font-medium text-slate-800 dark:text-slate-200">AutoGluon bundle (.zip)</p>
              <p className="text-xs text-slate-400 dark:text-slate-500">
                Native format — always works, reload with {exportEntry?.is_timeseries ? '`TimeSeriesPredictor.load()`' : '`TabularPredictor.load()`'}.
              </p>
            </div>
          </button>

          {exportEntry && !exportEntry.is_timeseries && (
            <>
              <button
                onClick={() => handleExportDockerfile(exportEntry.model_id, exportEntry.model_name)}
                disabled={exporting !== null}
                className="w-full flex items-center gap-3 p-3.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-brand-300 dark:hover:border-brand-600 hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-all text-left disabled:opacity-50"
              >
                <div className="w-9 h-9 rounded-lg bg-cyan-50 dark:bg-cyan-900/30 flex items-center justify-center flex-shrink-0 text-cyan-600 dark:text-cyan-400">
                  {exporting === 'dockerfile' ? (
                    <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" /></svg>
                  ) : (
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M21.75 17.25v-.228a4.5 4.5 0 00-.12-1.03l-2.268-9.64a3.375 3.375 0 00-3.285-2.602H7.923a3.375 3.375 0 00-3.285 2.602l-2.268 9.64a4.5 4.5 0 00-.12 1.03v.228m19.5 0a3 3 0 01-3 3H5.25a3 3 0 01-3-3m19.5 0a3 3 0 00-3-3H5.25a3 3 0 00-3 3m16.5 0h.008v.008h-.008v-.008zm-3 0h.008v.008h-.008v-.008z" />
                    </svg>
                  )}
                </div>
                <div className="min-w-0">
                  <p className="text-sm font-medium text-slate-800 dark:text-slate-200">Dockerfile + serve.py</p>
                  <p className="text-xs text-slate-400 dark:text-slate-500">Standalone deployment bundle — build &amp; run outside this app.</p>
                </div>
              </button>

              {exportEntry.supports_onnx !== false && (
                <button
                  onClick={() => handleExportOnnx(exportEntry.model_id, exportEntry.model_name)}
                  disabled={exporting !== null}
                  className="w-full flex items-center gap-3 p-3.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-brand-300 dark:hover:border-brand-600 hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-all text-left disabled:opacity-50"
                >
                  <div className="w-9 h-9 rounded-lg bg-purple-50 dark:bg-purple-900/30 flex items-center justify-center flex-shrink-0 text-purple-600 dark:text-purple-400">
                    {exporting === 'onnx' ? (
                      <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" /></svg>
                    ) : (
                      <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M9.75 3.104v5.714a2.25 2.25 0 01-.659 1.591L5 14.5M9.75 3.104c-.251.023-.501.05-.75.082m.75-.082a24.301 24.301 0 014.5 0m0 0v5.714c0 .597.237 1.17.659 1.591L19.8 15.3M14.25 3.104c.251.023.501.05.75.082M19.8 15.3l-1.57.393A9.065 9.065 0 0112 15a9.065 9.065 0 00-6.23-.693L5 14.5m14.8.8l1.402 1.402c1.232 1.232.65 3.318-1.067 3.611A48.309 48.309 0 0112 21c-2.773 0-5.491-.235-8.135-.687-1.718-.293-2.3-2.379-1.067-3.61L5 14.5" />
                      </svg>
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-800 dark:text-slate-200">ONNX (best-effort)</p>
                    <p className="text-xs text-slate-400 dark:text-slate-500">Only works for RandomForest / ExtraTrees / NeuralNetTorch — clear error otherwise.</p>
                  </div>
                </button>
              )}
            </>
          )}
        </div>
      </Dialog>

      {activePanel && (
        <div className="fixed inset-0 z-50 flex items-start justify-center p-4 sm:p-8 overflow-y-auto bg-black/50 backdrop-blur-sm animate-in fade-in duration-200" onClick={() => { setActivePanel(null); setSelectedModel(null) }}>
          <div className="relative w-full max-w-4xl my-4 bg-white dark:bg-slate-800 rounded-2xl shadow-2xl border border-slate-200 dark:border-slate-700 animate-in slide-in-from-bottom-4 duration-200" onClick={e => e.stopPropagation()}>
      {activePanel === 'fi' && (fiData || fiLoading) && (
        <div className="p-6">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Feature Importance</h2>
              <ActionStatus status={fiStatus} successText="Loaded" errorText="Failed to load feature importance" onDismissError={() => setFiStatus('idle')} />
            </div>
            <button onClick={() => { setSelectedModel(null); setFiData(null); setActivePanel(null); setFiStatus('idle') }} className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-300">
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
          {fiLoading ? (
            <div className="animate-pulse space-y-3">
              {[1,2,3,4,5].map(i => <div key={i} className="h-6 bg-slate-200 dark:bg-slate-700 rounded" />)}
            </div>
          ) : fiData && fiData.length > 0 ? (
            <div className="space-y-2">
              {fiData.map((f: any) => {
                const maxImp = Math.max(...fiData.map((x: any) => Math.abs(x.importance)))
                const pct = Math.abs(f.importance) / maxImp * 100
                return (
                  <div key={f.feature} className="flex items-center gap-3">
                    <span className="text-sm text-slate-700 dark:text-slate-300 w-40 truncate text-right">{f.feature}</span>
                    <div className="flex-1 h-4 bg-slate-100 dark:bg-slate-700 rounded-full overflow-hidden">
                      <div className={`h-full rounded-full transition-all ${f.importance >= 0 ? 'bg-brand-500' : 'bg-red-400'}`} style={{ width: `${pct}%` }} />
                    </div>
                    <span className="text-xs font-mono text-slate-500 dark:text-slate-400 w-16 text-right">{f.importance.toFixed(4)}</span>
                  </div>
                )
              })}
            </div>
          ) : (
            <p className="text-sm text-slate-400">Feature importance not available for this model.</p>
          )}
        </div>
      )}

      {activePanel === 'shap' && (
        <div className="p-6">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">SHAP Values</h2>
              <ActionStatus status={shapStatus} successText="Loaded" errorText="SHAP computation failed" onDismissError={() => setShapStatus('idle')} />
            </div>
            <button onClick={() => { setSelectedModel(null); setShapData(null); setActivePanel(null); setShapStatus('idle') }} className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-300">
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
          {shapLoading ? (
            <div className="animate-pulse space-y-3">
              {[1,2,3,4,5].map(i => <div key={i} className="h-6 bg-slate-200 dark:bg-slate-700 rounded" />)}
            </div>
          ) : shapData && shapData.mean_abs_shap ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <h3 className="text-sm font-medium text-slate-700 dark:text-slate-300 mb-3">Mean Absolute SHAP</h3>
                <div className="space-y-2">
                  {shapData.mean_abs_shap.map((item: any) => {
                    const maxVal = Math.max(...shapData.mean_abs_shap.map((x: any) => x.value))
                    const pct = item.value / maxVal * 100
                    return (
                      <div key={item.feature} className="flex items-center gap-3">
                        <span className="text-sm text-slate-700 dark:text-slate-300 w-40 truncate text-right">{item.feature}</span>
                        <div className="flex-1 h-4 bg-slate-100 dark:bg-slate-700 rounded-full overflow-hidden">
                          <div className="h-full rounded-full bg-orange-500 transition-all" style={{ width: `${pct}%` }} />
                        </div>
                        <span className="text-xs font-mono text-slate-500 dark:text-slate-400 w-16 text-right">{item.value.toFixed(4)}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
              {shapData.samples && shapData.samples.length > 0 && (
                <div>
                  <h3 className="text-sm font-medium text-slate-700 dark:text-slate-300 mb-3">Sample Breakdown (first 5)</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="text-slate-500 dark:text-slate-400">
                          <th className="text-left pb-2 pr-2">#</th>
                          {shapData.mean_abs_shap.map((f: any) => <th key={f.feature} className="text-left pb-2 pr-2">{f.feature}</th>)}
                        </tr>
                      </thead>
                      <tbody>
                        {shapData.samples.slice(0, 5).map((sample: any, i: number) => (
                          <tr key={i} className="border-t border-slate-100 dark:border-slate-700">
                            <td className="py-1 pr-2 text-slate-400">{i+1}</td>
                            {shapData.mean_abs_shap.map((f: any) => {
                              const sv = sample.shap_values?.[f.feature] ?? 0
                              return (
                                <td key={f.feature} className={`py-1 pr-2 font-mono ${sv >= 0 ? 'text-red-500' : 'text-blue-500'}`}>
                                  {sv.toFixed(4)}
                                </td>
                              )
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <p className="text-sm text-slate-400">SHAP values not available for this model. It may still be computing or the model may not support SHAP.</p>
          )}
        </div>
      )}

      {activePanel === 'viz' && (vizData || vizLoading) && (
        <div className="p-6">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Visualizations</h2>
              <ActionStatus status={vizStatus} successText="Loaded" errorText="Failed to load visualizations" onDismissError={() => setVizStatus('idle')} />
            </div>
            <button onClick={() => { setSelectedModel(null); setVizData(null); setActivePanel(null); setVizStatus('idle') }} className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-300">
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
          {vizLoading ? (
            <div className="animate-pulse space-y-3">
              {[1,2].map(i => <div key={i} className="h-48 bg-slate-200 dark:bg-slate-700 rounded" />)}
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4">
              {Object.entries(vizData).map(([key, val]) => (
                <div key={key}>
                  <h3 className="text-sm font-medium text-slate-700 dark:text-slate-300 mb-2 capitalize">{key.replace('_', ' ')}</h3>
                  <img src={`data:image/png;base64,${val}`} alt={key} className="w-full rounded-lg border border-slate-200 dark:border-slate-700" />
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {activePanel === 'cohort' && (cohortData || cohortLoading) && (
        <div className="p-6">
          <div className="flex items-center justify-between mb-1">
            <div className="flex items-center gap-3">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Cohort Analysis</h2>
              <ActionStatus status={cohortStatus} successText="Loaded" errorText="Failed to compute cohort analysis" onDismissError={() => setCohortStatus('idle')} />
            </div>
            <button onClick={() => { setSelectedModel(null); setCohortData(null); setActivePanel(null); setCohortStatus('idle') }} className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-300">
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
          {cohortLoading ? (
            <div className="animate-pulse space-y-3 mt-4">
              {[1,2,3].map(i => <div key={i} className="h-16 bg-slate-200 dark:bg-slate-700 rounded" />)}
            </div>
          ) : cohortData && Object.keys(cohortData.cohorts || {}).length > 0 ? (
            <>
              <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
                Does this model perform worse for some subgroups than others? Overall {cohortData.overall_metric.name}: {' '}
                <span className="font-mono font-medium text-slate-700 dark:text-slate-300">{cohortData.overall_metric.value}</span>{' '}
                across {cohortData.overall_metric.n.toLocaleString()} rows. A flagged column has a subgroup performing &gt;15% worse than average.
              </p>
              <div className="space-y-4">
                {Object.entries(cohortData.cohorts).map(([col, info]: [string, any]) => (
                  <div key={col} className={`rounded-lg border p-4 ${info.flagged ? 'border-amber-200 dark:border-amber-800 bg-amber-50/50 dark:bg-amber-900/10' : 'border-slate-100 dark:border-slate-700'}`}>
                    <div className="flex items-center gap-2 mb-2">
                      <span className="text-sm font-medium text-slate-900 dark:text-slate-100">{col}</span>
                      {info.flagged && (
                        <span className="text-xs font-medium px-2 py-0.5 rounded-full border bg-amber-100 dark:bg-amber-900/30 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800">
                          Underperforms for "{info.worst_group}"
                        </span>
                      )}
                    </div>
                    <div className="space-y-1.5">
                      {Object.entries(info.groups).map(([grp, g]: [string, any]) => {
                        const maxMetric = Math.max(...(Object.values(info.groups) as any[]).map((x: any) => x.metric))
                        const pct = maxMetric > 0 ? (g.metric / maxMetric) * 100 : 0
                        return (
                          <div key={grp} className="flex items-center gap-3">
                            <span className="text-xs text-slate-600 dark:text-slate-400 w-28 truncate text-right">{grp}</span>
                            <div className="flex-1 h-3 bg-slate-100 dark:bg-slate-700 rounded-full overflow-hidden">
                              <div className={`h-full rounded-full ${grp === info.worst_group && info.flagged ? 'bg-amber-500' : 'bg-brand-500'}`} style={{ width: `${pct}%` }} />
                            </div>
                            <span className="text-xs font-mono text-slate-500 dark:text-slate-400 w-14 text-right">{g.metric}</span>
                            <span className="text-xs text-slate-400 dark:text-slate-500 w-16 text-right">n={g.count}</span>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="text-sm text-slate-400 mt-4">No groupable categorical columns found to analyze for this model's dataset.</p>
          )}
        </div>
      )}

      {activePanel === 'forecast' && (forecastData || forecastLoading) && (
        <div className="p-6">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Forecast</h2>
              <ActionStatus status={forecastStatus} successText="Loaded" errorText="Failed to load forecast" onDismissError={() => setForecastStatus('idle')} />
            </div>
            <button onClick={() => { setSelectedModel(null); setForecastData(null); setActivePanel(null); setForecastStatus('idle') }} className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-300">
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
          {forecastLoading ? (
            <div className="animate-pulse space-y-3">
              <div className="h-64 bg-slate-200 dark:bg-slate-700 rounded" />
            </div>
          ) : forecastData ? (
            <div className="space-y-6">
              {forecastData.item_ids.map((itemId: string) => {
                const hist = forecastData.historical[itemId]
                const fc = forecastData.forecasts[itemId]
                const hasBand = !!(fc.low && fc.high)
                const rows: any[] = []
                hist.timestamps.forEach((t: string, i: number) => {
                  rows.push({ timestamp: t.slice(0, 10), actual: hist.values[i] })
                })
                fc.timestamps.forEach((t: string, i: number) => {
                  rows.push({
                    timestamp: t.slice(0, 10),
                    mean: fc.mean[i],
                    range: hasBand ? [fc.low[i], fc.high[i]] : undefined,
                  })
                })
                return (
                  <div key={itemId}>
                    {forecastData.item_ids.length > 1 && (
                      <h3 className="text-sm font-medium text-slate-700 dark:text-slate-300 mb-2">{itemId}</h3>
                    )}
                    <ResponsiveContainer width="100%" height={280}>
                      <ComposedChart data={rows} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" className="stroke-slate-200 dark:stroke-slate-700" />
                        <XAxis dataKey="timestamp" tick={{ fontSize: 11 }} minTickGap={30} />
                        <YAxis tick={{ fontSize: 11 }} domain={['auto', 'auto']} />
                        <Tooltip contentStyle={{ fontSize: 12 }} />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        {hasBand && (
                          <Area dataKey="range" name="Confidence (10–90%)" stroke="none" fill="#818cf8" fillOpacity={0.2} isAnimationActive={false} connectNulls />
                        )}
                        <Line type="monotone" dataKey="actual" name="Historical" stroke="#64748b" dot={false} strokeWidth={2} isAnimationActive={false} connectNulls />
                        <Line type="monotone" dataKey="mean" name="Forecast" stroke="#6366f1" dot={false} strokeWidth={2} strokeDasharray="4 3" isAnimationActive={false} connectNulls />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                )
              })}
              <p className="text-xs text-slate-400 dark:text-slate-500">
                Model "{forecastData.model_name}" &middot; target column "{forecastData.target_column}".
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-400">Forecast not available for this model.</p>
          )}
        </div>
      )}
          </div>
        </div>
      )}
    </div>
  )
}
