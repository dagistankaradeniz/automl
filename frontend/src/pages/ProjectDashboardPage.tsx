import { useState, useEffect, useCallback } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { useDropzone } from 'react-dropzone'
import { projects, datasets } from '../api'

export default function ProjectDashboardPage() {
  const { projectId } = useParams()
  const navigate = useNavigate()
  const [project, setProject] = useState<any>(null)
  const [dsList, setDsList] = useState<any[]>([])
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)

  const load = async () => {
    if (!projectId) return
    setProject(await projects.get(projectId))
    setDsList(await datasets.list(projectId))
  }

  useEffect(() => { load() }, [projectId])

  // Auto-refresh while any dataset is still being processed by the worker.
  useEffect(() => {
    if (!projectId) return
    const pending = dsList.some((d: any) => d.status === 'processing' || d.status === 'uploaded')
    if (!pending) return
    const timer = setInterval(async () => {
      setDsList(await datasets.list(projectId))
    }, 3000)
    return () => clearInterval(timer)
  }, [projectId, dsList])

  const onDrop = useCallback(async (files: File[]) => {
    if (!projectId || !files.length) return
    setUploading(true)
    setProgress(0)
    try {
      await datasets.upload(projectId, files[0], setProgress)
      await load()
    } catch {
      alert('Upload failed')
    }
    setUploading(false)
  }, [projectId])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'text/csv': ['.csv'], 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx', '.xls'] },
    maxFiles: 1,
  })

  if (!project) return (
    <div className="animate-pulse space-y-6">
      <div className="h-6 w-48 bg-slate-200 dark:bg-slate-700 rounded" />
      <div className="border-2 border-dashed rounded-xl p-16 bg-slate-50 dark:bg-slate-800/50" />
      <div className="grid grid-cols-3 gap-4">
        {[1, 2, 3].map(i => <div key={i} className="h-32 bg-slate-200 dark:bg-slate-700 rounded-xl" />)}
      </div>
    </div>
  )

  const btnClass = "text-xs font-medium px-3 py-1.5 rounded-lg transition-all duration-150 focus:outline-none focus:ring-2 focus:ring-offset-1 dark:focus:ring-offset-slate-800"

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <div>
          <div className="flex items-center gap-3 mb-1">
            <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">{project.name}</h1>
            {project.training_in_progress && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/30 px-2.5 py-1 rounded-full border border-blue-200 dark:border-blue-800">
                <span className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
                Training in progress
              </span>
            )}
          </div>
          {project.description && <p className="text-sm text-slate-500 dark:text-slate-400">{project.description}</p>}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-4 mb-8">
        {[
          { label: 'Datasets', value: dsList.length, accent: 'text-brand-600 dark:text-brand-400' },
          { label: 'Ready', value: dsList.filter((d: any) => d.status === 'ready').length, accent: 'text-emerald-600 dark:text-emerald-400' },
          { label: 'Total rows', value: dsList.reduce((s: number, d: any) => s + (d.row_count || 0), 0).toLocaleString(), accent: 'text-slate-900 dark:text-slate-100' },
        ].map(stat => (
          <div key={stat.label} className="card p-4">
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400 uppercase tracking-wide">{stat.label}</p>
            <p className={`text-2xl font-bold mt-1 tabular-nums ${stat.accent}`}>{stat.value}</p>
          </div>
        ))}
      </div>

      <div
        {...getRootProps()}
        className={`relative rounded-xl border-2 border-dashed p-6 text-center cursor-pointer mb-8 transition-all duration-200 ${
          uploading
            ? 'border-brand-300 dark:border-brand-600'
            : isDragActive
              ? 'border-brand-500 bg-brand-50 dark:bg-brand-900/20'
              : 'border-slate-200 dark:border-slate-700 hover:border-brand-300 dark:hover:border-brand-600 hover:bg-slate-50 dark:hover:bg-slate-800/30'
        }`}
      >
        <input {...getInputProps()} />
        {uploading ? (
          <div className="max-w-md mx-auto">
            <div className="flex items-center justify-between text-sm mb-2">
              <span className="text-slate-600 dark:text-slate-400 font-medium">Uploading dataset...</span>
              <span className="text-slate-500 dark:text-slate-400 tabular-nums">{progress}%</span>
            </div>
            <div className="w-full bg-slate-100 dark:bg-slate-700 rounded-full h-2 overflow-hidden">
              <div className="bg-brand-500 h-full rounded-full transition-all duration-300 ease-out" style={{ width: `${progress}%` }} />
            </div>
          </div>
        ) : (
          <div className="flex items-center justify-center gap-4">
            <div className={`flex-shrink-0 w-10 h-10 rounded-lg flex items-center justify-center transition-colors ${
              isDragActive ? 'bg-brand-100 dark:bg-brand-900/40 text-brand-600 dark:text-brand-400' : 'bg-slate-100 dark:bg-slate-700 text-slate-400'
            }`}>
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
              </svg>
            </div>
            <div className="text-left">
              <p className="text-sm font-medium text-slate-700 dark:text-slate-300">
                {isDragActive ? 'Drop file to upload' : 'Upload a dataset'}
              </p>
              <p className="text-xs text-slate-400 dark:text-slate-500 mt-0.5">
                {isDragActive ? 'CSV or Excel files' : 'CSV or Excel — drag & drop or click to browse'}
              </p>
            </div>
          </div>
        )}
      </div>

      {dsList.length > 0 && (
        <>
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-4 flex items-center gap-2">
            <svg className="w-5 h-5 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5m8.25 3v6.75m0 0l-3-3m3 3l3-3M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" />
            </svg>
            Datasets
            <span className="text-sm font-normal text-slate-400 dark:text-slate-500">({dsList.length})</span>
          </h2>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {dsList.map((ds: any) => (
              <div key={ds.id} className="group bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-5 hover:shadow-md hover:border-slate-300 dark:hover:border-slate-600 transition-all duration-200">
                <div className="flex items-center gap-3 mb-3">
                  <div className="w-9 h-9 rounded-lg bg-green-50 dark:bg-green-900/30 flex items-center justify-center flex-shrink-0">
                    <svg className="w-4 h-4 text-green-600 dark:text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m2.25 0H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
                    </svg>
                  </div>
                  <h3 className="font-semibold text-slate-900 dark:text-slate-100 truncate flex-1 text-sm">{ds.filename}</h3>
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs text-slate-500 dark:text-slate-400 mb-4">
                  <div className="bg-slate-50 dark:bg-slate-700/50 rounded-lg p-2">
                    <span className="block text-slate-400 dark:text-slate-500">Size</span>
                    <span className="font-medium text-slate-700 dark:text-slate-200">{(ds.file_size_bytes / 1024 / 1024).toFixed(2)} MB</span>
                  </div>
                  <div className="bg-slate-50 dark:bg-slate-700/50 rounded-lg p-2">
                    <span className="block text-slate-400 dark:text-slate-500">Status</span>
                    <span className={`font-medium capitalize ${ds.status === 'ready' ? 'text-green-600 dark:text-green-400' : ds.status === 'processing' ? 'text-blue-600 dark:text-blue-400' : 'text-slate-700 dark:text-slate-200'}`}>{ds.status}</span>
                  </div>
                  {ds.row_count && (
                    <div className="bg-slate-50 dark:bg-slate-700/50 rounded-lg p-2">
                      <span className="block text-slate-400 dark:text-slate-500">Rows</span>
                      <span className="font-medium text-slate-700 dark:text-slate-200">{ds.row_count.toLocaleString()}</span>
                    </div>
                  )}
                  {ds.target_column && (
                    <div className="bg-slate-50 dark:bg-slate-700/50 rounded-lg p-2">
                      <span className="block text-slate-400 dark:text-slate-500">Target</span>
                      <span className="font-medium text-slate-700 dark:text-slate-200 truncate block">{ds.target_column}</span>
                    </div>
                  )}
                </div>
                <div className="flex gap-1.5 flex-wrap">
                  <button onClick={() => navigate(`/projects/${projectId}/datasets/${ds.id}`)} className={`${btnClass} bg-slate-100 dark:bg-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-600 focus:ring-slate-400`}>
                    View
                  </button>
                  <button onClick={() => navigate(`/projects/${projectId}/datasets/${ds.id}/eda`)} className={`${btnClass} bg-blue-100 dark:bg-blue-900/50 text-blue-700 dark:text-blue-300 hover:bg-blue-200 dark:hover:bg-blue-800/50 focus:ring-blue-400`}>
                    EDA
                  </button>
                  <button onClick={() => navigate(`/projects/${projectId}/datasets/${ds.id}/training`)} className={`${btnClass} bg-green-100 dark:bg-green-900/50 text-green-700 dark:text-green-300 hover:bg-green-200 dark:hover:bg-green-800/50 focus:ring-green-400`}>
                    Train
                  </button>
                  {ds.status === 'ready' && (
                    <button onClick={() => navigate(`/projects/${projectId}/leaderboard`)} className={`${btnClass} bg-purple-100 dark:bg-purple-900/50 text-purple-700 dark:text-purple-300 hover:bg-purple-200 dark:hover:bg-purple-800/50 focus:ring-purple-400`}>
                      Models
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {dsList.length === 0 && (
        <div className="text-center py-16">
          <div className="w-12 h-12 mx-auto mb-3 rounded-full bg-slate-50 dark:bg-slate-800 flex items-center justify-center">
            <svg className="w-6 h-6 text-slate-300 dark:text-slate-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M20.25 7.5l-.625 10.632a2.25 2.25 0 01-2.247 2.118H6.622a2.25 2.25 0 01-2.247-2.118L3.75 7.5m8.25 3v6.75m0 0l-3-3m3 3l3-3M3.375 7.5h17.25c.621 0 1.125-.504 1.125-1.125v-1.5c0-.621-.504-1.125-1.125-1.125H3.375c-.621 0-1.125.504-1.125 1.125v1.5c0 .621.504 1.125 1.125 1.125z" />
            </svg>
          </div>
          <p className="text-sm text-slate-400 dark:text-slate-500">No datasets yet</p>
        </div>
      )}

      <div className="mt-8 pt-8 border-t border-slate-200 dark:border-slate-700">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-4 flex items-center gap-2">
          <svg className="w-5 h-5 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9.594 3.94c.09-.542.56-.94 1.11-.94h2.593c.55 0 1.02.398 1.11.94l.213 1.281c.063.374.313.686.645.87.074.04.147.083.22.127.324.196.72.257 1.075.124l1.217-.456a1.125 1.125 0 011.37.49l1.296 2.247a1.125 1.125 0 01-.26 1.431l-1.003.827c-.293.24-.438.613-.431.992a6.759 6.759 0 010 .255c-.007.378.138.75.43.99l1.005.828c.424.35.534.954.26 1.43l-1.298 2.247a1.125 1.125 0 01-1.369.491l-1.217-.456c-.355-.133-.75-.072-1.076.124a6.57 6.57 0 01-.22.128c-.331.183-.581.495-.644.869l-.213 1.28c-.09.543-.56.941-1.11.941h-2.594c-.55 0-1.02-.398-1.11-.94l-.213-1.281c-.062-.374-.312-.686-.644-.87a6.52 6.52 0 01-.22-.127c-.325-.196-.72-.257-1.076-.124l-1.217.456a1.125 1.125 0 01-1.369-.49l-1.297-2.247a1.125 1.125 0 01.26-1.431l1.004-.827c.292-.24.437-.613.43-.992a6.932 6.932 0 010-.255c.007-.378-.138-.75-.43-.99l-1.004-.828a1.125 1.125 0 01-.26-1.43l1.297-2.247a1.125 1.125 0 011.37-.491l1.216.456c.356.133.751.072 1.076-.124.072-.044.146-.087.22-.128.332-.183.582-.495.644-.869l.214-1.281z" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
          </svg>
          Settings
        </h2>
        <div className="flex gap-3">
          <button onClick={() => navigate(`/projects/${projectId}/api-keys`)} className="inline-flex items-center gap-2 text-sm font-medium px-4 py-3 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 hover:border-slate-300 dark:hover:border-slate-600 transition-all shadow-sm">
            <svg className="w-4 h-4 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 5.25a3 3 0 013 3m3 0a6 6 0 01-7.029 5.912c-.563-.097-1.159.026-1.563.43L10.5 17.25H8.25v2.25H6v2.25H2.25v-2.818c0-.597.237-1.17.659-1.591l6.499-6.499c.404-.404.527-1 .43-1.563A6 6 0 1121.75 8.25z" />
            </svg>
            API Keys
          </button>
          <button onClick={() => navigate(`/projects/${projectId}/schedules`)} className="inline-flex items-center gap-2 text-sm font-medium px-4 py-3 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 hover:border-slate-300 dark:hover:border-slate-600 transition-all shadow-sm">
            <svg className="w-4 h-4 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            Scheduled Retraining
          </button>
        </div>
      </div>
    </div>
  )
}
