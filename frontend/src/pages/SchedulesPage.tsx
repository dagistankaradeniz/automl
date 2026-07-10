import { useState, useEffect, useMemo, useRef } from 'react'
import { useParams } from 'react-router-dom'
import cronstrue from 'cronstrue'
import { api, datasets } from '../api'
import Dialog from '../components/Dialog'

const defaultForm = {
  dataset_id: '',
  cron_expression: '0 0 * * *',
  target_column: '',
  problem_type: '',
  time_limit: 3600,
  presets: 'medium_quality',
}

export default function SchedulesPage() {
  const { projectId } = useParams()
  const [schedules, setSchedules] = useState<any[]>([])
  const [dsList, setDsList] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [showCreate, setShowCreate] = useState(false)
  const [creating, setCreating] = useState(false)
  const [editingId, setEditingId] = useState<string | null>(null)
  const [form, setForm] = useState(defaultForm)
  // openEdit() pre-fills target_column from the saved schedule; the dataset-
  // change effect below would otherwise immediately overwrite that with the
  // dataset's own last-used target as soon as dataset_id changes to load the
  // edited schedule's value — skip exactly that one auto-fill.
  const skipAutoFillRef = useRef(false)

  const loadAll = async () => {
    if (!projectId) return
    setLoading(true)
    const [schedData, dsData] = await Promise.all([
      api.listSchedules(projectId),
      datasets.list(projectId),
    ])
    setSchedules(schedData as any[])
    setDsList(dsData as any[])
    setLoading(false)
  }

  useEffect(() => { loadAll() }, [projectId])

  const selectedDataset = dsList.find(d => d.id === form.dataset_id)

  // Pre-fill the target column from the dataset's last-used target (if any)
  // whenever the selected dataset changes, so the common case needs no typing.
  useEffect(() => {
    if (!selectedDataset) return
    if (skipAutoFillRef.current) { skipAutoFillRef.current = false; return }
    setForm(f => ({ ...f, target_column: selectedDataset.target_column || '' }))
  }, [form.dataset_id])

  const cronDescription = useMemo(() => {
    if (!form.cron_expression.trim()) return null
    try {
      return { text: cronstrue.toString(form.cron_expression, { verbose: false }), valid: true }
    } catch {
      return { text: 'Invalid cron expression', valid: false }
    }
  }, [form.cron_expression])

  const handleSave = async () => {
    if (!projectId || !form.dataset_id) return
    setCreating(true)
    try {
      if (editingId) {
        await api.updateSchedule(editingId, form)
      } else {
        await api.createSchedule(projectId, form)
      }
      closeDialog()
      await loadAll()
    } catch {
      alert(editingId ? 'Failed to update schedule' : 'Failed to create schedule')
    }
    setCreating(false)
  }

  const openCreate = () => {
    setForm(defaultForm)
    setEditingId(null)
    setShowCreate(true)
  }

  const openEdit = (s: any) => {
    skipAutoFillRef.current = true
    setForm({
      dataset_id: s.dataset_id,
      cron_expression: s.cron_expression,
      target_column: s.target_column || '',
      problem_type: s.problem_type || '',
      time_limit: s.time_limit,
      presets: s.presets,
    })
    setEditingId(s.id)
    setShowCreate(true)
  }

  const closeDialog = () => {
    setShowCreate(false)
    setEditingId(null)
  }

  const handleDelete = async (schedId: string) => {
    if (!confirm('Delete this schedule?')) return
    try {
      await api.deleteSchedule(schedId)
      await loadAll()
    } catch {
      alert('Failed to delete schedule')
    }
  }

  const handleToggle = async (schedId: string) => {
    try {
      await api.toggleSchedule(schedId)
      await loadAll()
    } catch {
      alert('Failed to toggle schedule')
    }
  }

  if (loading) {
    return (
      <div className="animate-pulse space-y-3">
        {[1,2,3].map(i => <div key={i} className="h-16 bg-slate-200 dark:bg-slate-700 rounded-xl" />)}
      </div>
    )
  }

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">Scheduled Retraining</h1>
        <button onClick={openCreate} className="text-sm font-medium bg-gradient-to-r from-brand-600 to-cyan-600 hover:from-brand-700 hover:to-cyan-700 text-white px-4 py-2 rounded-lg transition-all shadow-sm">
          Add Schedule
        </button>
      </div>

      {schedules.length === 0 ? (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-8 text-center">
          <p className="text-slate-500 dark:text-slate-400">No schedules configured.</p>
          <p className="text-slate-400 dark:text-slate-500 text-sm mt-1">Schedule automatic retraining of models on a cron schedule.</p>
        </div>
      ) : (
        <div className="space-y-3">
          {schedules.map((s: any) => (
            <div key={s.id} className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-5 flex items-center justify-between">
              <div className="flex-1">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm font-medium text-slate-900 dark:text-slate-100">{s.cron_expression}</span>
                  <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-0.5 rounded-full ${
                    s.active ? 'bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300' : 'bg-slate-100 dark:bg-slate-600 text-slate-600 dark:text-slate-300'
                  }`}>
                    {s.active ? 'Active' : 'Inactive'}
                  </span>
                </div>
                <div className="flex items-center gap-3 mt-1 text-xs text-slate-500 dark:text-slate-400">
                  <span>Preset: {s.presets}</span>
                  <span>Time limit: {s.time_limit}s</span>
                  {s.last_run_at && <span>Last run: {new Date(s.last_run_at).toLocaleString()}</span>}
                  {s.next_run_at && <span>Next run: {new Date(s.next_run_at).toLocaleString()}</span>}
                </div>
              </div>
              <div className="flex gap-1.5">
                <button onClick={() => openEdit(s)} className="text-xs font-medium px-2.5 py-1.5 rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-600 transition-all">
                  Edit
                </button>
                <button onClick={() => handleToggle(s.id)} className="text-xs font-medium px-2.5 py-1.5 rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-600 transition-all">
                  {s.active ? 'Pause' : 'Resume'}
                </button>
                <button onClick={() => handleDelete(s.id)} className="text-xs font-medium px-2.5 py-1.5 rounded-lg bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border border-red-200 dark:border-red-800 hover:bg-red-100 dark:hover:bg-red-800/50 transition-all">
                  Delete
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      <Dialog
        open={showCreate}
        onClose={closeDialog}
        title={editingId ? 'Edit Schedule' : 'New Schedule'}
        footer={<>
          <button onClick={closeDialog} className="px-4 py-2 text-sm font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-700 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-600 transition-colors">Cancel</button>
          <button onClick={handleSave} disabled={creating || !form.dataset_id} className="px-4 py-2 text-sm font-medium text-white bg-gradient-to-r from-brand-600 to-cyan-600 rounded-lg hover:from-brand-700 hover:to-cyan-700 disabled:opacity-40 transition-all">
            {creating ? 'Saving...' : editingId ? 'Save' : 'Create'}
          </button>
        </>}
      >
            <div className="space-y-3">
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Dataset</label>
                <select value={form.dataset_id} onChange={e => setForm(f => ({...f, dataset_id: e.target.value}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm">
                  <option value="">Select...</option>
                  {dsList.filter(d => d.status !== 'processing').map(ds => (
                    <option key={ds.id} value={ds.id}>{ds.filename}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Cron Expression</label>
                <input value={form.cron_expression} onChange={e => setForm(f => ({...f, cron_expression: e.target.value}))} placeholder="0 0 * * *" className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm font-mono" />
                {cronDescription && (
                  <p className={`text-xs mt-1.5 flex items-center gap-1.5 ${cronDescription.valid ? 'text-brand-600 dark:text-brand-400' : 'text-red-500 dark:text-red-400'}`}>
                    <svg className="w-3.5 h-3.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
                      {cronDescription.valid
                        ? <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
                        : <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />}
                    </svg>
                    {cronDescription.text}
                  </p>
                )}
                <p className="text-xs text-slate-400 mt-1">Format: minute hour day month weekday</p>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Target Column</label>
                  <select
                    value={form.target_column}
                    onChange={e => setForm(f => ({...f, target_column: e.target.value}))}
                    disabled={!selectedDataset}
                    className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm disabled:opacity-50"
                  >
                    <option value="">{selectedDataset ? 'Select...' : 'Select a dataset first'}</option>
                    {Object.keys(selectedDataset?.columns_meta || {}).map((col: string) => (
                      <option key={col} value={col}>{col}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Problem Type</label>
                  <select value={form.problem_type} onChange={e => setForm(f => ({...f, problem_type: e.target.value}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm">
                    <option value="">Auto</option>
                    <option value="classification">Classification</option>
                    <option value="regression">Regression</option>
                  </select>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Time Limit (s)</label>
                  <input type="number" value={form.time_limit} onChange={e => setForm(f => ({...f, time_limit: Number(e.target.value)}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm" />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Presets</label>
                  <select value={form.presets} onChange={e => setForm(f => ({...f, presets: e.target.value}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm">
                    <option value="medium_quality">Medium</option>
                    <option value="good_quality">Good</option>
                    <option value="high_quality">High</option>
                    <option value="best_quality">Best</option>
                    <option value="optimize_for_deployment">Deploy</option>
                  </select>
                </div>
              </div>
            </div>
      </Dialog>
    </div>
  )
}
