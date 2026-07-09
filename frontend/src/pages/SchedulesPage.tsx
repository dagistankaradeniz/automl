import { useState, useEffect } from 'react'
import { useParams } from 'react-router-dom'
import { api, datasets } from '../api'
import Dialog from '../components/Dialog'

export default function SchedulesPage() {
  const { projectId } = useParams()
  const [schedules, setSchedules] = useState<any[]>([])
  const [dsList, setDsList] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [showCreate, setShowCreate] = useState(false)
  const [creating, setCreating] = useState(false)
  const [form, setForm] = useState({
    dataset_id: '',
    cron_expression: '0 0 * * *',
    target_column: '',
    problem_type: '',
    time_limit: 3600,
    presets: 'medium_quality',
  })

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

  const handleCreate = async () => {
    if (!projectId || !form.dataset_id) return
    setCreating(true)
    try {
      await api.createSchedule(projectId, form)
      setShowCreate(false)
      await loadAll()
    } catch {
      alert('Failed to create schedule')
    }
    setCreating(false)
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
        <button onClick={() => setShowCreate(true)} className="text-sm font-medium bg-gradient-to-r from-brand-600 to-purple-600 hover:from-brand-700 hover:to-purple-700 text-white px-4 py-2 rounded-lg transition-all shadow-sm">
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
        onClose={() => setShowCreate(false)}
        title="New Schedule"
        footer={<>
          <button onClick={() => setShowCreate(false)} className="px-4 py-2 text-sm font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-700 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-600 transition-colors">Cancel</button>
          <button onClick={handleCreate} disabled={creating || !form.dataset_id} className="px-4 py-2 text-sm font-medium text-white bg-gradient-to-r from-brand-600 to-purple-600 rounded-lg hover:from-brand-700 hover:to-purple-700 disabled:opacity-40 transition-all">
            {creating ? 'Creating...' : 'Create'}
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
                <p className="text-xs text-slate-400 mt-1">Format: minute hour day month weekday</p>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Target Column</label>
                  <input value={form.target_column} onChange={e => setForm(f => ({...f, target_column: e.target.value}))} className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm" />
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
