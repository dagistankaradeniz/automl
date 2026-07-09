import { useState, useEffect } from 'react'
import { useParams } from 'react-router-dom'
import { drift, training, datasets } from '../api'
import Dialog from '../components/Dialog'

export default function DriftPage() {
  const { projectId } = useParams()
  const [reports, setReports] = useState<any[]>([])
  const [selected, setSelected] = useState<any>(null)
  const [creating, setCreating] = useState(false)
  const [showForm, setShowForm] = useState(false)
  const [models, setModels] = useState<any[]>([])
  const [dsList, setDsList] = useState<any[]>([])
  const [modelId, setModelId] = useState('')
  const [sourceType, setSourceType] = useState<'upload' | 'dataset'>('upload')
  const [prodFile, setProdFile] = useState<File | null>(null)
  const [prodDatasetId, setProdDatasetId] = useState('')
  const [formError, setFormError] = useState('')

  useEffect(() => {
    if (!projectId) return
    drift.history(projectId).then(setReports)
    training.leaderboard(projectId).then((m: any[]) => {
      setModels(m)
      if (m.length) setModelId(m[0].model_id)
    }).catch(() => setModels([]))
    datasets.list(projectId).then((d: any[]) => {
      setDsList(d)
      if (d.length) setProdDatasetId(d[0].id)
    }).catch(() => setDsList([]))
  }, [projectId])

  const openForm = () => {
    setFormError('')
    setProdFile(null)
    setShowForm(true)
  }

  const createReport = async () => {
    setFormError('')
    if (!modelId) { setFormError('Select a model to use as the reference.'); return }
    if (sourceType === 'upload' && !prodFile) { setFormError('Choose a production data file to upload.'); return }
    if (sourceType === 'dataset' && !prodDatasetId) { setFormError('Select a production dataset.'); return }

    setCreating(true)
    try {
      await drift.run(modelId, sourceType === 'upload'
        ? { file: prodFile! }
        : { productionDatasetId: prodDatasetId })
      const updated = await drift.history(projectId!)
      setReports(updated)
      setShowForm(false)
    } catch (e: any) {
      setFormError(typeof e?.message === 'string' && e.message ? e.message : 'Failed to create drift report')
    }
    setCreating(false)
  }

  const viewReport = async (id: string) => {
    const res = await drift.detail(id)
    setSelected(res)
  }

  const btnClass = "text-sm font-medium px-4 py-2 rounded-lg transition-all duration-150 focus:outline-none focus:ring-2 focus:ring-offset-1 dark:focus:ring-offset-slate-800 inline-flex items-center gap-2"

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100 flex items-center gap-3">
          <svg className="w-6 h-6 text-cyan-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 18L9 11.25l4.306 4.307a11.95 11.95 0 015.814-5.519l2.74-1.22m0 0l-5.94-2.28m5.94 2.28l-2.28 5.941" />
          </svg>
          Drift Monitoring
        </h1>
        {!selected && !showForm && (
          <button onClick={openForm} disabled={models.length === 0} title={models.length === 0 ? 'Train a model first' : undefined} className={`${btnClass} bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-700 hover:to-blue-700 text-white shadow-sm disabled:opacity-40 disabled:cursor-not-allowed`}>
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 4.5v15m7.5-7.5h-15" />
            </svg>
            New Drift Report
          </button>
        )}
      </div>

      <Dialog
        open={showForm && !selected}
        onClose={() => setShowForm(false)}
        title="New Drift Report"
        size="xl"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 18L9 11.25l4.306 4.307a11.95 11.95 0 015.814-5.519l2.74-1.22m0 0l-5.94-2.28m5.94 2.28l-2.28 5.941" />
          </svg>
        }
        footer={
          <button onClick={createReport} disabled={creating} className={`${btnClass} bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-700 hover:to-blue-700 text-white shadow-sm disabled:opacity-40 disabled:cursor-not-allowed`}>
            {creating ? (
              <>
                <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" /></svg>
                Computing…
              </>
            ) : 'Run Drift Analysis'}
          </button>
        }
      >
          <div className="grid md:grid-cols-2 gap-5">
            <div>
              <label className="label">Reference model</label>
              <select value={modelId} onChange={e => setModelId(e.target.value)} className="input">
                {models.length === 0 && <option value="">No trained models</option>}
                {models.map((m: any) => (
                  <option key={m.model_id} value={m.model_id}>{m.model_name}</option>
                ))}
              </select>
              <p className="text-xs text-slate-400 dark:text-slate-500 mt-1.5">The model's training data is the drift baseline.</p>
            </div>

            <div>
              <label className="label">Production data source</label>
              <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-700 p-0.5 bg-slate-50 dark:bg-slate-800 mb-3">
                {(['upload', 'dataset'] as const).map(t => (
                  <button
                    key={t}
                    onClick={() => setSourceType(t)}
                    className={`px-3 py-1.5 text-sm font-medium rounded-lg transition-all ${
                      sourceType === t ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-slate-100 shadow-sm' : 'text-slate-500 dark:text-slate-400'
                    }`}
                  >
                    {t === 'upload' ? 'Upload file' : 'Existing dataset'}
                  </button>
                ))}
              </div>

              {sourceType === 'upload' ? (
                <label className="flex items-center gap-3 px-3.5 py-2.5 rounded-xl border border-dashed border-slate-300 dark:border-slate-600 cursor-pointer hover:border-cyan-400 dark:hover:border-cyan-500 transition-colors">
                  <svg className="w-5 h-5 text-slate-400 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
                  </svg>
                  <span className="text-sm text-slate-600 dark:text-slate-300 truncate">{prodFile ? prodFile.name : 'Choose CSV or Excel file…'}</span>
                  <input type="file" accept=".csv,.xlsx,.xls" className="hidden" onChange={e => setProdFile(e.target.files?.[0] || null)} />
                </label>
              ) : (
                <select value={prodDatasetId} onChange={e => setProdDatasetId(e.target.value)} className="input">
                  {dsList.length === 0 && <option value="">No datasets</option>}
                  {dsList.map((d: any) => (
                    <option key={d.id} value={d.id}>{d.filename}</option>
                  ))}
                </select>
              )}
            </div>
          </div>

          {formError && (
            <div className="mt-4 text-sm text-red-600 dark:text-red-400 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg px-3 py-2">
              {formError}
            </div>
          )}
      </Dialog>

      {selected && (
        <button onClick={() => setSelected(null)} className="text-brand-600 dark:text-brand-400 text-sm mb-4 hover:underline inline-flex items-center gap-1">
          <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 19.5L8.25 12l7.5-7.5" />
          </svg>
          Back to Reports
        </button>
      )}

      {reports.length === 0 && !selected && !showForm && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-16 text-center transition-colors">
          <div className="w-14 h-14 mx-auto mb-4 rounded-full bg-cyan-50 dark:bg-cyan-900/30 flex items-center justify-center">
            <svg className="w-7 h-7 text-cyan-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 4.5h14.25M3 9h9.75M3 13.5h5.25m5.25-.75L17.25 9m0 0L21 12.75M17.25 9v12" />
            </svg>
          </div>
          <p className="text-slate-500 dark:text-slate-400 font-medium">No drift reports yet</p>
          <p className="text-slate-400 dark:text-slate-500 text-sm mt-1">Create a report to monitor data drift between training and production data.</p>
        </div>
      )}

      {reports.length > 0 && !selected && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden transition-colors">
          <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-cyan-50 dark:bg-cyan-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-cyan-600 dark:text-cyan-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 9.776c.112-.017.227-.026.344-.026h15.812c.117 0 .232.009.344.026m-16.5 0a2.25 2.25 0 00-1.883 2.542l.857 6a2.25 2.25 0 002.227 1.932H19.05a2.25 2.25 0 002.227-1.932l.857-6a2.25 2.25 0 00-1.883-2.542m-16.5 0V6A2.25 2.25 0 016 3.75h3.879a1.5 1.5 0 011.06.44l2.122 2.12a1.5 1.5 0 001.06.44H18A2.25 2.25 0 0120.25 9v.776" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Drift Reports</h2>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="bg-slate-50 dark:bg-slate-700/50">
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Date</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Reference</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Production</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Drift Detected</th>
                  <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                {reports.map((r: any) => (
                  <tr key={r.id} className="group hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                    <td className="px-6 py-3 text-slate-700 dark:text-slate-300">{new Date(r.created_at).toLocaleDateString()}</td>
                    <td className="px-6 py-3 text-slate-700 dark:text-slate-300">{r.reference_dataset_name || r.reference_dataset_id?.slice(0, 8)}</td>
                    <td className="px-6 py-3 text-slate-700 dark:text-slate-300">{r.production_dataset_name || r.production_dataset_id?.slice(0, 8)}</td>
                    <td className="px-6 py-3">
                      {r.drift_detected ? (
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border border-red-200 dark:border-red-800">
                          <span className="w-1.5 h-1.5 rounded-full bg-red-500" />
                          Drift Detected
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300 border border-green-200 dark:border-green-800">
                          <span className="w-1.5 h-1.5 rounded-full bg-green-500" />
                          Stable
                        </span>
                      )}
                    </td>
                    <td className="px-6 py-3 text-right">
                      <button onClick={() => viewReport(r.id)} className="text-xs font-medium bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300 px-2.5 py-1.5 rounded-lg hover:bg-blue-100 dark:hover:bg-blue-800/50 transition-all border border-blue-200 dark:border-blue-800 opacity-0 group-hover:opacity-100">
                        View Details
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {selected && (
        <div className="space-y-6">
          <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 transition-colors">
            <div className="flex items-center gap-2.5 mb-4 pb-3 border-b border-slate-100 dark:border-slate-700">
              <div className="w-8 h-8 rounded-lg bg-cyan-50 dark:bg-cyan-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-cyan-600 dark:text-cyan-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Drift Summary</h2>
            </div>
            <div className="grid grid-cols-3 gap-4">
              <div className="bg-slate-50 dark:bg-slate-700/50 rounded-xl p-4 border border-slate-100 dark:border-slate-700">
                <p className="text-xs text-slate-500 dark:text-slate-400 uppercase tracking-wider font-medium mb-1">Total Features</p>
                <p className="text-2xl font-bold text-slate-900 dark:text-slate-100">{selected.total_features || '-'}</p>
              </div>
              <div className="bg-slate-50 dark:bg-slate-700/50 rounded-xl p-4 border border-slate-100 dark:border-slate-700">
                <p className="text-xs text-slate-500 dark:text-slate-400 uppercase tracking-wider font-medium mb-1">Drifted Features</p>
                <p className="text-2xl font-bold text-red-600">{selected.drifted_features || '-'}</p>
              </div>
              <div className="bg-slate-50 dark:bg-slate-700/50 rounded-xl p-4 border border-slate-100 dark:border-slate-700">
                <p className="text-xs text-slate-500 dark:text-slate-400 uppercase tracking-wider font-medium mb-1">Share Drifted</p>
                <p className={`text-2xl font-bold ${(selected.drifted_features / selected.total_features) > 0.3 ? 'text-red-600' : 'text-slate-900 dark:text-slate-100'}`}>
                  {selected.total_features ? ((selected.drifted_features / selected.total_features) * 100).toFixed(1) : '-'}%
                </p>
              </div>
            </div>
          </div>

          {selected.features && selected.features.length > 0 && (
            <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden transition-colors">
              <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-purple-50 dark:bg-purple-900/30 flex items-center justify-center">
                    <svg className="w-4 h-4 text-purple-600 dark:text-purple-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M9 17.25v1.007a3 3 0 01-.879 2.122L7.5 21h9l-.621-.621A3 3 0 0115 18.257V17.25m6-12V15a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 15V5.25m18 0A2.25 2.25 0 0018.75 3H5.25A2.25 2.25 0 003 5.25m18 0V12a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 12V5.25" />
                    </svg>
                  </div>
                  <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Feature Drift Details</h2>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full text-sm">
                  <thead>
                    <tr className="bg-slate-50 dark:bg-slate-700/50">
                      <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Feature</th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Type</th>
                      <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Drift Score</th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Drifted</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                    {selected.features.map((f: any, i: number) => (
                      <tr key={i} className="hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                        <td className="px-6 py-3 font-medium text-slate-900 dark:text-slate-100">{f.feature_name || f.name}</td>
                        <td className="px-6 py-3 text-slate-500 dark:text-slate-400">{f.type || '-'}</td>
                        <td className="px-6 py-3 text-right font-mono">
                          <span className={`${f.drift_score > 0.1 ? 'text-red-600 dark:text-red-400' : 'text-slate-700 dark:text-slate-300'}`}>
                            {f.drift_score?.toFixed(4) || '-'}
                          </span>
                        </td>
                        <td className="px-6 py-3">
                          {f.drift_detected ? (
                            <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border border-red-200 dark:border-red-800">
                              <span className="w-1.5 h-1.5 rounded-full bg-red-500" />
                              Yes
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300 border border-green-200 dark:border-green-800">
                              <span className="w-1.5 h-1.5 rounded-full bg-green-500" />
                              No
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {selected.numeric_drift && selected.numeric_drift.length > 0 && (
            <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden transition-colors">
              <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-green-50 dark:bg-green-900/30 flex items-center justify-center">
                    <svg className="w-4 h-4 text-green-600 dark:text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
                    </svg>
                  </div>
                  <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Numeric Distributions</h2>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full text-sm">
                  <thead>
                    <tr className="bg-slate-50 dark:bg-slate-700/50">
                      <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Feature</th>
                      <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Ref Mean</th>
                      <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Ref Std</th>
                      <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Prod Mean</th>
                      <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Prod Std</th>
                      <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">PSI</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                    {selected.numeric_drift.map((f: any, i: number) => (
                      <tr key={i} className="hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                        <td className="px-6 py-3 font-medium text-slate-900 dark:text-slate-100">{f.feature_name || f.name}</td>
                        <td className="px-6 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{f.ref_mean?.toFixed(3)}</td>
                        <td className="px-6 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{f.ref_std?.toFixed(3)}</td>
                        <td className="px-6 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{f.prod_mean?.toFixed(3)}</td>
                        <td className="px-6 py-3 text-right text-slate-700 dark:text-slate-300 font-mono">{f.prod_std?.toFixed(3)}</td>
                        <td className="px-6 py-3 text-right font-mono">
                          <span className={`${f.psi > 0.2 ? 'text-red-600 dark:text-red-400' : 'text-slate-700 dark:text-slate-300'}`}>{f.psi?.toFixed(4)}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
