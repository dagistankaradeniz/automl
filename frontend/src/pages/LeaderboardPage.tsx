import { useState, useEffect } from 'react'
import { useParams } from 'react-router-dom'
import { training } from '../api'
import ActionStatus from '../components/ActionStatus'
import type { ActionStatusType } from '../components/ActionStatus'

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
  const [activePanel, setActivePanel] = useState<'fi' | 'viz' | 'shap' | null>(null)
  const [fiData, setFiData] = useState<any[] | null>(null)
  const [vizData, setVizData] = useState<any>(null)
  const [shapData, setShapData] = useState<any>(null)
  const [fiLoading, setFiLoading] = useState(false)
  const [vizLoading, setVizLoading] = useState(false)
  const [shapLoading, setShapLoading] = useState(false)
  const [fiStatus, setFiStatus] = useState<ActionStatusType>('idle')
  const [vizStatus, setVizStatus] = useState<ActionStatusType>('idle')
  const [shapStatus, setShapStatus] = useState<ActionStatusType>('idle')
  const [editingNotes, setEditingNotes] = useState<string | null>(null)
  const [editValues, setEditValues] = useState<{notes: string; tags: string; version: string}>({notes: '', tags: '', version: ''})

  useEffect(() => {
    if (!projectId) return
    setLoading(true)
    training.leaderboard(projectId).then((d: any) => {
      setEntries(d as any[])
      setLoading(false)
    })
  }, [projectId])

  const handleDownload = async (modelId: string) => {
    try {
      const res = await training.downloadModel(modelId)
      const blob = await res.blob()
      const disposition = res.headers.get('content-disposition') || ''
      const match = disposition.match(/filename="?(.+?)"?$/)
      const name = match ? match[1] : `model-${modelId.slice(0, 8)}.zip`
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = name
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) {
      alert('Failed to download model')
    }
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
          <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">Leaderboard</h1>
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
                  <button onClick={() => loadFeatureImportance(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-brand-600 hover:bg-brand-50 dark:hover:bg-brand-900/20 dark:hover:text-brand-400 transition-all" title="Feature Importance">
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
                    </svg>
                  </button>
                  <button onClick={() => loadShap(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-orange-600 hover:bg-orange-50 dark:hover:bg-orange-900/20 dark:hover:text-orange-400 transition-all" title="SHAP Explainability">
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 15l4.5-4.5 4.5 4.5m0-6l4.5-4.5 4.5 4.5" />
                    </svg>
                  </button>
                  <button onClick={() => loadVisualizations(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-emerald-600 hover:bg-emerald-50 dark:hover:bg-emerald-900/20 dark:hover:text-emerald-400 transition-all" title="Visualizations">
                    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M10.5 6a7.5 7.5 0 107.5 7.5h-7.5V6z" />
                      <path strokeLinecap="round" strokeLinejoin="round" d="M13.5 10.5H21A7.5 7.5 0 0013.5 3v7.5z" />
                    </svg>
                  </button>
                  <button onClick={() => handleDownload(entry.model_id)} className="p-1.5 rounded-lg text-slate-400 hover:text-blue-600 hover:bg-blue-50 dark:hover:bg-blue-900/20 dark:hover:text-blue-400 transition-all" title="Download">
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
          </div>
        </div>
      )}
    </div>
  )
}
