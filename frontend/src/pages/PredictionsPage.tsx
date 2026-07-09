import { useState, useEffect, useCallback } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { useDropzone } from 'react-dropzone'
import { datasets, predictions, training } from '../api'
import ActionStatus from '../components/ActionStatus'
import type { ActionStatusType } from '../components/ActionStatus'
import Dialog from '../components/Dialog'

export default function PredictionsPage() {
  const { projectId } = useParams()
  const navigate = useNavigate()
  const [dsList, setDsList] = useState<any[]>([])
  const [selectedSource, setSelectedSource] = useState('')
  const [selectedModel, setSelectedModel] = useState('')
  const [selectedTarget, setSelectedTarget] = useState('')
  const [jobList, setJobList] = useState<any[]>([])
  const [modelList, setModelList] = useState<any[]>([])
  const [results, setResults] = useState<any>(null)
  const [uploading, setUploading] = useState(false)
  const [running, setRunning] = useState(false)
  const [uploadStatus, setUploadStatus] = useState<ActionStatusType>('idle')
  const [predictStatus, setPredictStatus] = useState<ActionStatusType>('idle')
  const [batchJobs, setBatchJobs] = useState<any[]>([])
  const [batchStatus, setBatchStatus] = useState<ActionStatusType>('idle')
  const [dialogOpen, setDialogOpen] = useState(false)

  const loadBatchJobs = () => {
    if (!projectId) return Promise.resolve()
    return predictions.batchList(projectId).then(setBatchJobs)
  }

  useEffect(() => {
    if (!projectId) return
    datasets.list(projectId).then(setDsList)
    predictions.list(projectId).then(setJobList)
    loadBatchJobs()
  }, [projectId])

  // Poll while any batch job is still pending/running so the progress bars
  // advance and completed jobs flip to a downloadable state.
  const hasActiveBatch = batchJobs.some(j => j.status === 'pending' || j.status === 'running')
  useEffect(() => {
    if (!hasActiveBatch) return
    const timer = setInterval(loadBatchJobs, 1500)
    return () => clearInterval(timer)
  }, [hasActiveBatch, projectId])

  // Models belong to the project (trained on any of its datasets), not to the
  // prediction source dataset — so list them by project id.
  useEffect(() => {
    if (!projectId) return
    training.leaderboard(projectId).then(setModelList)
  }, [projectId])

  useEffect(() => {
    if (!selectedSource) return
    const ds = dsList.find(d => d.id === selectedSource)
    if (ds?.target_column) setSelectedTarget(ds.target_column)
  }, [selectedSource, dsList])

  const onDrop = useCallback(async (files: File[]) => {
    if (!projectId || !files.length) return
    setUploading(true)
    setUploadStatus('loading')
    try {
      const ds: any = await datasets.upload(projectId, files[0])
      setSelectedSource(ds.id)
      await datasets.list(projectId).then(setDsList)
      setUploadStatus('success')
    } catch {
      setUploadStatus('error')
    }
    setUploading(false)
  }, [projectId])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'text/csv': ['.csv'], 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx', '.xls'] },
    maxFiles: 1,
  })

  const runPredictions = async () => {
    if (!selectedSource) return
    setRunning(true)
    setPredictStatus('loading')
    try {
      const res = await predictions.run(selectedSource, {
        model_id: selectedModel || undefined,
        target_column: selectedTarget || undefined,
      })
      setResults(res)
      const updated = await predictions.list(projectId!)
      setJobList(updated)
      setPredictStatus('success')
      setDialogOpen(false)
    } catch {
      setPredictStatus('error')
    }
    setRunning(false)
  }

  const runBatchPredictions = async () => {
    if (!selectedSource) return
    setRunning(true)
    setBatchStatus('loading')
    try {
      await predictions.runBatch(selectedSource, {
        model_id: selectedModel || undefined,
        target_column: selectedTarget || undefined,
      })
      await loadBatchJobs()   // job appears immediately; polling drives progress
      setBatchStatus('success')
      setDialogOpen(false)
    } catch {
      setBatchStatus('error')
    }
    setRunning(false)
  }

  const downloadBatch = async (jobId: string) => {
    try {
      const blob = await predictions.batchDownload(jobId)
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `batch_predictions_${jobId.slice(0, 8)}.csv`
      a.click()
      window.URL.revokeObjectURL(url)
    } catch {
      alert('Download failed — the result may not be ready yet.')
    }
  }

  const viewResults = async (sourceId: string) => {
    const res = await predictions.getResults(sourceId)
    setResults(res.predictions)
  }

  const downloadResults = async (sourceId: string) => {
    const blob = await predictions.download(sourceId)
    const url = window.URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `predictions_${sourceId.slice(0, 8)}.csv`
    a.click()
    window.URL.revokeObjectURL(url)
  }

  const btnClass = "text-sm font-medium px-4 py-2 rounded-lg transition-all duration-150 focus:outline-none focus:ring-2 focus:ring-offset-1 dark:focus:ring-offset-slate-800 inline-flex items-center gap-2"

  return (
    <div>
      <div className="flex items-center justify-between gap-4 mb-6">
        <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100 flex items-center gap-3">
          <svg className="w-6 h-6 text-purple-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09zM18.259 8.715L18 9.75l-.259-1.035a3.375 3.375 0 00-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 002.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 002.455 2.456L21.75 6l-1.036.259a3.375 3.375 0 00-2.455 2.456zM16.894 20.567L16.5 21.75l-.394-1.183a2.25 2.25 0 00-1.423-1.423L13.5 18.75l1.183-.394a2.25 2.25 0 001.423-1.423l.394-1.183.394 1.183a2.25 2.25 0 001.423 1.423l1.183.394-1.183.394a2.25 2.25 0 00-1.423 1.423z" />
          </svg>
          Predictions
        </h1>
        <button
          onClick={() => { setUploadStatus('idle'); setPredictStatus('idle'); setBatchStatus('idle'); setDialogOpen(true) }}
          className="btn-primary flex-shrink-0"
        >
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
          </svg>
          New Prediction
        </button>
      </div>

      <Dialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        title="New Prediction"
        subtitle="Upload or pick a data source, choose a model, then run"
        size="2xl"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09z" />
          </svg>
        }
      >
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div
          {...getRootProps()}
          className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-all duration-200 ${
            isDragActive
              ? 'border-brand-500 bg-brand-50 dark:bg-brand-900/20 scale-[1.01]'
              : 'border-slate-300 dark:border-slate-600 hover:border-brand-400 dark:hover:border-brand-500 hover:bg-slate-50 dark:hover:bg-slate-800/50'
          }`}
        >
          <input {...getInputProps()} />
          <div className={`w-14 h-14 mx-auto mb-4 rounded-full flex items-center justify-center transition-colors ${
            isDragActive ? 'bg-brand-100 dark:bg-brand-900/40' : 'bg-slate-100 dark:bg-slate-700'
          }`}>
            <svg className={`w-7 h-7 transition-colors ${isDragActive ? 'text-brand-600 dark:text-brand-400' : 'text-slate-400'}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
            </svg>
          </div>
          <p className="text-slate-600 dark:text-slate-400 font-medium">
            {uploading ? 'Uploading...' : isDragActive ? 'Drop your file here' : 'Upload data file for predictions'}
          </p>
          <p className="text-slate-400 dark:text-slate-500 text-sm mt-1">CSV or Excel files supported</p>
          <ActionStatus status={uploadStatus} loadingText="Uploading..." successText="Uploaded" errorText="Upload failed" onDismissError={() => setUploadStatus('idle')} className="mt-3" />
        </div>

        <div className="space-y-3">
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Data Source</label>
              <select value={selectedSource} onChange={e => setSelectedSource(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
                <option value="">Select dataset...</option>
                {dsList.map(ds => (
                  <option key={ds.id} value={ds.id}>{ds.filename} ({ds.status})</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1.5">Model (optional)</label>
              <select value={selectedModel} onChange={e => setSelectedModel(e.target.value)} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500 transition-all">
                <option value="">Best model (auto-select)</option>
                {modelList.map((m: any) => (
                  <option key={m.model_id || m.model} value={m.model_id || m.model}>{m.model_name || m.model} ({m.score?.toFixed(4)})</option>
                ))}
              </select>
            </div>
            <div className="flex gap-2 pt-1">
              <button onClick={runPredictions} disabled={!selectedSource || running} className={`${btnClass} flex-1 justify-center bg-gradient-to-r from-brand-600 to-purple-600 hover:from-brand-700 hover:to-purple-700 text-white disabled:opacity-40 shadow-sm`}>
                {running ? (
                  <><svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" /></svg>Predicting...</>
                ) : 'Run Predictions'}
              </button>
              <button onClick={runBatchPredictions} disabled={!selectedSource || running} title="Score the entire file in the background (handles large files)" className={`${btnClass} flex-1 justify-center bg-white dark:bg-slate-700 border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-600 disabled:opacity-40`}>
                Batch Score (full file)
              </button>
            </div>
            <p className="text-xs text-slate-400 dark:text-slate-500">Run Predictions previews up to 1,000 rows instantly. Batch Score processes the whole file in the background with progress.</p>
            <ActionStatus status={predictStatus} loadingText="Running predictions..." successText="Predictions complete" errorText="Prediction failed" onDismissError={() => setPredictStatus('idle')} className="pt-2" />
            <ActionStatus status={batchStatus} loadingText="Starting batch job..." successText="Batch job started" errorText="Failed to start batch job" onDismissError={() => setBatchStatus('idle')} className="pt-1" />
          </div>
        </div>
      </Dialog>

      {batchJobs.length > 0 && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden mb-8 transition-colors">
          <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-indigo-50 dark:bg-indigo-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-indigo-600 dark:text-indigo-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 3v11.25A2.25 2.25 0 006 16.5h2.25M3.75 3h-1.5m1.5 0h16.5m0 0h1.5m-1.5 0v11.25A2.25 2.25 0 0118 16.5h-2.25m-7.5 0h7.5m-7.5 0l-1 3m8.5-3l1 3m0 0l.5 1.5m-.5-1.5h-9.5m0 0l-.5 1.5M9 11.25v1.5M12 9v3.75m3-6v6" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Batch Scoring Jobs</h2>
            </div>
            {hasActiveBatch && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-600 dark:text-indigo-400 bg-indigo-50 dark:bg-indigo-900/30 px-2.5 py-1 rounded-full border border-indigo-200 dark:border-indigo-800">
                <svg className="w-3 h-3 animate-spin" viewBox="0 0 24 24" fill="none"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" /></svg>
                Auto-refreshing
              </span>
            )}
          </div>
          <div className="divide-y divide-slate-100 dark:divide-slate-700">
            {batchJobs.map((job: any) => (
              <div key={job.id} className="px-6 py-4">
                <div className="flex items-center justify-between gap-4 mb-2">
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-900 dark:text-slate-100 truncate">
                      {job.source_filename || job.source_dataset_id?.slice(0, 8)}
                    </p>
                    <p className="text-xs text-slate-400 dark:text-slate-500">
                      {job.model_name || 'Best model'} · {new Date(job.created_at).toLocaleString()}
                    </p>
                  </div>
                  <div className="flex items-center gap-3 flex-shrink-0">
                    <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full capitalize ${
                      job.status === 'completed' ? 'bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300 border border-green-200 dark:border-green-800' :
                      job.status === 'failed' ? 'bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border border-red-200 dark:border-red-800' :
                      'bg-yellow-50 dark:bg-yellow-900/30 text-yellow-700 dark:text-yellow-300 border border-yellow-200 dark:border-yellow-800'
                    }`}>
                      <span className={`w-1.5 h-1.5 rounded-full ${
                        job.status === 'completed' ? 'bg-green-500' : job.status === 'failed' ? 'bg-red-500' : 'bg-yellow-500 animate-pulse'
                      }`} />
                      {job.status}
                    </span>
                    {job.status === 'completed' && job.has_result && (
                      <button onClick={() => downloadBatch(job.id)} className="text-xs font-medium bg-white dark:bg-slate-700 text-slate-700 dark:text-slate-300 px-2.5 py-1.5 rounded-lg hover:bg-slate-50 dark:hover:bg-slate-600 transition-all border border-slate-200 dark:border-slate-600 inline-flex items-center gap-1.5">
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}><path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" /></svg>
                        Download CSV
                      </button>
                    )}
                  </div>
                </div>
                {job.status === 'failed' ? (
                  <p className="text-xs text-red-500 dark:text-red-400 font-mono break-words">{job.error_message || 'Scoring failed.'}</p>
                ) : (
                  <div className="flex items-center gap-3">
                    <div className="flex-1 h-2 bg-slate-100 dark:bg-slate-700 rounded-full overflow-hidden">
                      <div className={`h-full rounded-full transition-all duration-300 ${job.status === 'completed' ? 'bg-green-500' : 'bg-indigo-500'}`} style={{ width: `${job.status === 'completed' ? 100 : job.progress}%` }} />
                    </div>
                    <span className="text-xs font-mono text-slate-500 dark:text-slate-400 w-32 text-right">
                      {job.total_rows ? `${job.processed_rows.toLocaleString()}/${job.total_rows.toLocaleString()}` : (job.status === 'pending' ? 'queued…' : '…')} ({job.status === 'completed' ? 100 : Math.round(job.progress)}%)
                    </span>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {results && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden mb-8 transition-colors">
          <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-green-50 dark:bg-green-900/30 flex items-center justify-center">
                <svg className="w-4 h-4 text-green-600 dark:text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Prediction Results</h2>
            </div>
            <span className="text-xs text-slate-400 dark:text-slate-500">Showing up to 20 rows</span>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="bg-slate-50 dark:bg-slate-700/50">
                  {(results.columns || []).slice(0, 10).map((col: string) => (
                    <th key={col} className="px-4 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">{col}</th>
                  ))}
                  {(results.predictions?.length > 0 || results.data?.length > 0) && <th className="px-4 py-3 text-center text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider w-20">Vote</th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                {((results.predictions || results.data)?.slice(0, 20) || results.sample || []).map((row: any, i: number) => (
                  <tr key={row.id || i} className="hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                    {(results.columns || []).slice(0, 10).map((col: string) => (
                      <td key={col} className="px-4 py-2.5 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                        {row[col] === null || row[col] === undefined ? <span className="text-red-400 italic">NaN</span> : String(row[col]).slice(0, 30)}
                      </td>
                    ))}
                    {row.id && (
                      <td className="px-4 py-2.5 text-center">
                        <div className="inline-flex gap-1">
                          <button onClick={async () => {
                            try {
                              await predictions.vote({ prediction_id: row.id, label: 'up' })
                              alert('Voted up')
                            } catch { alert('Vote failed') }
                          }} className={`p-1 rounded transition-colors ${row.vote === 'up' ? 'text-green-500 bg-green-50 dark:bg-green-900/20' : 'text-slate-400 hover:text-green-500 hover:bg-green-50 dark:hover:bg-green-900/20'}`}>
                            <svg className="w-4 h-4" fill={row.vote === 'up' ? 'currentColor' : 'none'} viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                              <path strokeLinecap="round" strokeLinejoin="round" d="M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905 0 .714-.211 1.412-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5" />
                            </svg>
                          </button>
                          <button onClick={async () => {
                            try {
                              await predictions.vote({ prediction_id: row.id, label: 'down' })
                              alert('Voted down')
                            } catch { alert('Vote failed') }
                          }} className={`p-1 rounded transition-colors ${row.vote === 'down' ? 'text-red-500 bg-red-50 dark:bg-red-900/20' : 'text-slate-400 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-900/20'}`}>
                            <svg className="w-4 h-4" fill={row.vote === 'down' ? 'currentColor' : 'none'} viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                              <path strokeLinecap="round" strokeLinejoin="round" d="M10 14H5.236a2 2 0 01-1.789-2.894l3.5-7A2 2 0 018.736 3h4.018a.5.5 0 01.485.06l3.76 2.94M10 14v5a2 2 0 002 2h.095c.5 0 .905-.405.905-.905 0-.714.211-1.412.608-2.006L17 13V4m-7 10h2m5-10h2a2 2 0 012 2v6a2 2 0 01-2 2h-2.5" />
                            </svg>
                          </button>
                        </div>
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {jobList.length > 0 && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden transition-colors">
          <div className="p-6 pb-4 border-b border-slate-100 dark:border-slate-700">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-slate-100 dark:bg-slate-700 flex items-center justify-center">
                <svg className="w-4 h-4 text-slate-500 dark:text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Prediction History</h2>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="bg-slate-50 dark:bg-slate-700/50">
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Source</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Model</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Status</th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Date</th>
                  <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
                {jobList.map((job: any) => (
                  <tr key={job.id} className="group hover:bg-slate-50 dark:hover:bg-slate-700/50 transition-colors">
                    <td className="px-6 py-3 text-slate-900 dark:text-slate-100 font-medium">{job.source_filename || job.source_dataset_id?.slice(0, 8)}</td>
                    <td className="px-6 py-3 text-slate-600 dark:text-slate-400">{job.model_name || 'Best'}</td>
                    <td className="px-6 py-3">
                      <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full ${
                        job.status === 'completed' ? 'bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300 border border-green-200 dark:border-green-800' :
                        job.status === 'failed' ? 'bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border border-red-200 dark:border-red-800' :
                        'bg-yellow-50 dark:bg-yellow-900/30 text-yellow-700 dark:text-yellow-300 border border-yellow-200 dark:border-yellow-800'
                      }`}>
                        <span className={`w-1.5 h-1.5 rounded-full ${
                          job.status === 'completed' ? 'bg-green-500' :
                          job.status === 'failed' ? 'bg-red-500' : 'bg-yellow-500'
                        }`} />
                        {job.status}
                      </span>
                    </td>
                    <td className="px-6 py-3 text-slate-500 dark:text-slate-400 text-xs">{new Date(job.created_at).toLocaleString()}</td>
                    <td className="px-6 py-3 text-right">
                      <div className="inline-flex gap-1.5 opacity-0 group-hover:opacity-100 transition-opacity">
                        <button onClick={() => viewResults(job.id)} className="text-xs font-medium bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300 px-2.5 py-1.5 rounded-lg hover:bg-blue-100 dark:hover:bg-blue-800/50 transition-all border border-blue-200 dark:border-blue-800">
                          View
                        </button>
                        <button onClick={() => downloadResults(job.id)} className="text-xs font-medium bg-white dark:bg-slate-700 text-slate-700 dark:text-slate-300 px-2.5 py-1.5 rounded-lg hover:bg-slate-50 dark:hover:bg-slate-600 transition-all border border-slate-200 dark:border-slate-600">
                          Download
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
