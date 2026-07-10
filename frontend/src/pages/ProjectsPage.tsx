import { useState, useEffect, useRef } from 'react'
import { projects } from '../api'
import { useNavigate } from 'react-router-dom'
import Header from '../components/Header'
import Footer from '../components/Footer'
import Dialog from '../components/Dialog'
import LibraryBadge from '../components/LibraryBadge'

type ViewMode = 'card' | 'list'
const VIEW_STORAGE_KEY = 'projectsViewMode'

export default function ProjectsPage() {
  const [list, setList] = useState<any[]>([])
  const [name, setName] = useState('')
  const [desc, setDesc] = useState('')
  const [library, setLibrary] = useState('autogluon')
  const [libraries, setLibraries] = useState<any[]>([])
  const [showNewForm, setShowNewForm] = useState(false)
  const [editing, setEditing] = useState<any>(null)
  const [editName, setEditName] = useState('')
  const [editDesc, setEditDesc] = useState('')
  const [deleting, setDeleting] = useState<any>(null)
  const [view, setView] = useState<ViewMode>(
    () => (sessionStorage.getItem(VIEW_STORAGE_KEY) as ViewMode) || 'card'
  )
  const nameRef = useRef<HTMLInputElement>(null)
  const navigate = useNavigate()

  useEffect(() => { sessionStorage.setItem(VIEW_STORAGE_KEY, view) }, [view])

  const load = async () => setList(await projects.list())
  useEffect(() => { load() }, [])

  // Load the AutoML library catalog once for the create-project picker.
  useEffect(() => {
    projects.automlLibraries().then((libs: any[]) => setLibraries(libs)).catch(() => {})
  }, [])

  useEffect(() => {
    if (showNewForm && nameRef.current) nameRef.current.focus()
  }, [showNewForm])

  const create = async () => {
    if (!name.trim()) return
    const p = await projects.create({ name, description: desc, automl_library: library })
    setName('')
    setDesc('')
    setLibrary('autogluon')
    setShowNewForm(false)
    navigate(`/projects/${p.id}`)
  }

  const openEdit = (p: any) => {
    p.stopPropagation?.()
    setEditing(p)
    setEditName(p.name)
    setEditDesc(p.description || '')
  }

  const saveEdit = async () => {
    if (!editName.trim() || !editing) return
    await projects.update(editing.id, { name: editName, description: editDesc })
    setEditing(null)
    load()
  }

  const confirmDelete = async () => {
    if (!deleting) return
    await projects.deleteOne(deleting.id)
    setDeleting(null)
    load()
  }

  const inputClass = "input"
  const btnClass = "px-4 py-2.5 rounded-xl text-sm font-semibold transition-all duration-150 focus:outline-none focus:ring-2 focus:ring-offset-2 dark:focus:ring-offset-slate-950"

  return (
    <div className="h-screen flex flex-col bg-slate-50 dark:bg-slate-950">
      <Header />
      <main className="flex-1 overflow-y-auto flex flex-col">
      <div className="max-w-6xl mx-auto px-6 py-8 w-full flex-1">
      <div className="flex items-end justify-between mb-8">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 dark:text-slate-100">Projects</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">Organize your datasets, models, and deployments.</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-700 p-0.5 bg-slate-50 dark:bg-slate-800">
            <button
              onClick={() => setView('card')}
              title="Card view"
              aria-pressed={view === 'card'}
              className={`p-1.5 rounded-lg transition-all ${
                view === 'card' ? 'bg-white dark:bg-slate-700 text-brand-600 dark:text-brand-400 shadow-sm' : 'text-slate-400 hover:text-slate-600 dark:hover:text-slate-300'
              }`}
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 6A2.25 2.25 0 016 3.75h2.25A2.25 2.25 0 0110.5 6v2.25a2.25 2.25 0 01-2.25 2.25H6a2.25 2.25 0 01-2.25-2.25V6zM3.75 15.75A2.25 2.25 0 016 13.5h2.25a2.25 2.25 0 012.25 2.25V18a2.25 2.25 0 01-2.25 2.25H6A2.25 2.25 0 013.75 18v-2.25zM13.5 6a2.25 2.25 0 012.25-2.25H18A2.25 2.25 0 0120.25 6v2.25A2.25 2.25 0 0118 10.5h-2.25a2.25 2.25 0 01-2.25-2.25V6zM13.5 15.75a2.25 2.25 0 012.25-2.25H18a2.25 2.25 0 012.25 2.25V18A2.25 2.25 0 0118 20.25h-2.25A2.25 2.25 0 0113.5 18v-2.25z" />
              </svg>
            </button>
            <button
              onClick={() => setView('list')}
              title="List view"
              aria-pressed={view === 'list'}
              className={`p-1.5 rounded-lg transition-all ${
                view === 'list' ? 'bg-white dark:bg-slate-700 text-brand-600 dark:text-brand-400 shadow-sm' : 'text-slate-400 hover:text-slate-600 dark:hover:text-slate-300'
              }`}
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M8.25 6.75h12M8.25 12h12m-12 5.25h12M3.75 6.75h.007v.008H3.75V6.75zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0zM3.75 12h.007v.008H3.75V12zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0zm-.375 5.25h.007v.008H3.75v-.008zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0z" />
              </svg>
            </button>
          </div>
          <button
            onClick={() => setShowNewForm(true)}
            className={`${btnClass} bg-brand-600 text-white hover:bg-brand-700 focus:ring-brand-500 inline-flex items-center gap-2 shadow-sm shadow-brand-600/20`}
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
            </svg>
            New Project
          </button>
        </div>
      </div>

      <Dialog
        open={showNewForm}
        onClose={() => { setName(''); setDesc(''); setLibrary('autogluon'); setShowNewForm(false) }}
        title="Create New Project"
        subtitle="Name it and pick the AutoML engine — the engine can't be changed later."
        size="lg"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
          </svg>
        }
        footer={<>
          <button
            onClick={() => { setName(''); setDesc(''); setShowNewForm(false) }}
            className={`${btnClass} text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 focus:ring-slate-400`}
          >
            Cancel
          </button>
          <button
            onClick={create}
            disabled={!name.trim()}
            className={`${btnClass} bg-brand-600 text-white hover:bg-brand-700 focus:ring-brand-500 disabled:opacity-50 disabled:cursor-not-allowed`}
          >
            Create
          </button>
        </>}
      >
        <div className="space-y-4">
          <div className="space-y-1">
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300">Project name</label>
            <input
              ref={nameRef}
              value={name}
              onChange={e => setName(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && !e.shiftKey && create()}
              className={inputClass}
              placeholder="e.g. Customer Churn Prediction"
            />
          </div>
          <div className="space-y-1">
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300">Description</label>
            <input
              value={desc}
              onChange={e => setDesc(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && !e.shiftKey && create()}
              className={inputClass}
              placeholder="Optional description"
            />
          </div>
          <div className="space-y-1.5">
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300">
              AutoML engine <span className="text-slate-400 font-normal">— fixed after creation</span>
            </label>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {libraries.map((lib: any) => {
                const selected = library === lib.id
                const disabled = !lib.available
                return (
                  <button
                    key={lib.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => setLibrary(lib.id)}
                    className={`relative text-left rounded-lg border px-3 py-2.5 transition-all ${
                      selected
                        ? 'border-brand-500 bg-brand-50 dark:bg-brand-900/20 ring-2 ring-brand-500/30'
                        : disabled
                          ? 'border-slate-200 dark:border-slate-700 opacity-50 cursor-not-allowed'
                          : 'border-slate-200 dark:border-slate-600 bg-white dark:bg-slate-700 hover:border-slate-300 dark:hover:border-slate-500'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className={`text-sm font-medium ${selected ? 'text-brand-700 dark:text-brand-300' : 'text-slate-800 dark:text-slate-200'}`}>
                        {lib.display_name}
                      </span>
                      <span className="text-[11px] text-slate-400">v{lib.version}</span>
                      {!lib.available && (
                        <span className="ml-auto text-[10px] font-medium uppercase tracking-wide text-slate-400 bg-slate-100 dark:bg-slate-600 px-1.5 py-0.5 rounded">Soon</span>
                      )}
                    </div>
                    <p className="text-xs text-slate-400 dark:text-slate-500 mt-0.5 line-clamp-2">{lib.description}</p>
                    <div className="flex flex-wrap gap-1 mt-1.5">
                      {lib.supports_timeseries && <span className="text-[10px] text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-600 px-1.5 py-0.5 rounded">time-series</span>}
                      {lib.supports_onnx && <span className="text-[10px] text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-600 px-1.5 py-0.5 rounded">ONNX</span>}
                      {lib.supports_shap && <span className="text-[10px] text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-600 px-1.5 py-0.5 rounded">SHAP</span>}
                    </div>
                  </button>
                )
              })}
            </div>
          </div>
        </div>
      </Dialog>

      {list.length === 0 && !showNewForm && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-16 text-center transition-colors">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-slate-100 dark:bg-slate-700 flex items-center justify-center">
            <svg className="w-8 h-8 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 9.776c.112-.017.227-.026.344-.026h15.812c.117 0 .232.009.344.026m-16.5 0a2.25 2.25 0 00-1.883 2.542l.857 6a2.25 2.25 0 002.227 1.932H19.05a2.25 2.25 0 002.227-1.932l.857-6a2.25 2.25 0 00-1.883-2.542m-16.5 0V6A2.25 2.25 0 016 3.75h3.879a1.5 1.5 0 011.06.44l2.122 2.12a1.5 1.5 0 001.06.44H18A2.25 2.25 0 0120.25 9v.776" />
            </svg>
          </div>
          <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-1">No projects yet</h3>
          <p className="text-slate-500 dark:text-slate-400 mb-4">Create your first project to get started.</p>
          <button
            onClick={() => setShowNewForm(true)}
            className="bg-brand-600 text-white px-5 py-2.5 rounded-lg text-sm font-medium hover:bg-brand-700 transition-colors focus:outline-none focus:ring-2 focus:ring-brand-500 focus:ring-offset-2 dark:focus:ring-offset-slate-900"
          >
            Create Project
          </button>
        </div>
      )}

      {view === 'card' ? (
        <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
          {list.map((p: any) => (
            <div
              key={p.id}
              onClick={() => navigate(`/projects/${p.id}`)}
              className="group bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-6 cursor-pointer hover:shadow-md hover:border-slate-300 dark:hover:border-slate-600 transition-all duration-200 relative"
            >
              <div className="absolute top-3 right-3 flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity duration-150">
                <button
                  onClick={e => openEdit({ ...p, stopPropagation: () => e.stopPropagation() })}
                  title="Edit"
                  className="p-1.5 rounded-lg text-slate-400 hover:text-brand-600 hover:bg-brand-50 dark:hover:text-brand-400 dark:hover:bg-brand-900/30 transition-colors"
                >
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
                  </svg>
                </button>
                <button
                  onClick={e => { e.stopPropagation(); setDeleting(p) }}
                  title="Delete"
                  className="p-1.5 rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 dark:hover:text-red-400 dark:hover:bg-red-900/30 transition-colors"
                >
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                  </svg>
                </button>
              </div>
              <div className="flex items-center gap-3 mb-3">
                <div className="w-10 h-10 rounded-lg bg-brand-50 dark:bg-brand-900/30 flex items-center justify-center flex-shrink-0">
                  <svg className="w-5 h-5 text-brand-600 dark:text-brand-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 9.776c.112-.017.227-.026.344-.026h15.812c.117 0 .232.009.344.026m-16.5 0a2.25 2.25 0 00-1.883 2.542l.857 6a2.25 2.25 0 002.227 1.932H19.05a2.25 2.25 0 002.227-1.932l.857-6a2.25 2.25 0 00-1.883-2.542m-16.5 0V6A2.25 2.25 0 016 3.75h3.879a1.5 1.5 0 011.06.44l2.122 2.12a1.5 1.5 0 001.06.44H18A2.25 2.25 0 0120.25 9v.776" />
                  </svg>
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <h3 className="font-semibold text-slate-900 dark:text-slate-100 truncate">{p.name}</h3>
                    {p.training_in_progress && (
                      <span className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/30 px-1.5 py-0.5 rounded-full border border-blue-200 dark:border-blue-800 flex-shrink-0">
                        <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" />
                        Training
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 mt-1">
                    <LibraryBadge library={p.automl_library} version={p.automl_library_version} />
                    <p className="text-xs text-slate-400 dark:text-slate-500">{new Date(p.created_at).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })}</p>
                  </div>
                </div>
              </div>
              {p.description && <p className="text-sm text-slate-500 dark:text-slate-400 line-clamp-2">{p.description}</p>}
            </div>
          ))}
        </div>
      ) : list.length > 0 && (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden">
          <table className="min-w-full text-sm">
            <thead>
              <tr className="bg-slate-50 dark:bg-slate-700/50">
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Name</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Description</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Created</th>
                <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase tracking-wider">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
              {list.map((p: any) => (
                <tr
                  key={p.id}
                  onClick={() => navigate(`/projects/${p.id}`)}
                  className="group hover:bg-slate-50 dark:hover:bg-slate-700/50 cursor-pointer transition-colors"
                >
                  <td className="px-6 py-3">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="font-medium text-slate-900 dark:text-slate-100 truncate">{p.name}</span>
                      <LibraryBadge library={p.automl_library} version={p.automl_library_version} />
                      {p.training_in_progress && (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 bg-blue-50 dark:bg-blue-900/30 px-1.5 py-0.5 rounded-full border border-blue-200 dark:border-blue-800 flex-shrink-0">
                          <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" />
                          Training
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="px-6 py-3 text-slate-500 dark:text-slate-400 max-w-xs truncate">{p.description || '—'}</td>
                  <td className="px-6 py-3 text-slate-500 dark:text-slate-400 text-xs whitespace-nowrap">
                    {new Date(p.created_at).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' })}
                  </td>
                  <td className="px-6 py-3 text-right">
                    <div className="inline-flex gap-1.5 opacity-0 group-hover:opacity-100 transition-opacity">
                      <button
                        onClick={e => openEdit({ ...p, stopPropagation: () => e.stopPropagation() })}
                        title="Edit"
                        className="p-1.5 rounded-lg text-slate-400 hover:text-brand-600 hover:bg-brand-50 dark:hover:text-brand-400 dark:hover:bg-brand-900/30 transition-colors"
                      >
                        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
                        </svg>
                      </button>
                      <button
                        onClick={e => { e.stopPropagation(); setDeleting(p) }}
                        title="Delete"
                        className="p-1.5 rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 dark:hover:text-red-400 dark:hover:bg-red-900/30 transition-colors"
                      >
                        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                        </svg>
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <Dialog
        open={!!editing}
        onClose={() => setEditing(null)}
        title="Edit Project"
        icon={
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
          </svg>
        }
        footer={<>
          <button onClick={() => setEditing(null)} className={`${btnClass} text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 focus:ring-slate-400`}>
            Cancel
          </button>
          <button onClick={saveEdit} className={`${btnClass} bg-brand-600 text-white hover:bg-brand-700 focus:ring-brand-500`}>
            Save Changes
          </button>
        </>}
      >
        <div className="space-y-4">
          <div className="space-y-1">
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300">Project name</label>
            <input
              value={editName}
              onChange={e => setEditName(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && !e.shiftKey && saveEdit()}
              autoFocus
              className={inputClass}
            />
          </div>
          <div className="space-y-1">
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300">Description</label>
            <input
              value={editDesc}
              onChange={e => setEditDesc(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && !e.shiftKey && saveEdit()}
              className={inputClass}
            />
          </div>
        </div>
      </Dialog>

      <Dialog
        open={!!deleting}
        onClose={() => setDeleting(null)}
        title="Delete Project"
        size="sm"
        icon={
          <svg className="w-4 h-4 text-red-600 dark:text-red-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L4.082 16.5c-.77.833.192 2.5 1.732 2.5z" />
          </svg>
        }
        footer={<>
          <button onClick={() => setDeleting(null)} className={`${btnClass} text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 focus:ring-slate-400`}>
            Cancel
          </button>
          <button onClick={confirmDelete} className={`${btnClass} bg-red-600 text-white hover:bg-red-700 focus:ring-red-500 inline-flex items-center gap-2`}>
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
            </svg>
            Delete
          </button>
        </>}
      >
        {deleting && (
          <p className="text-sm text-slate-500 dark:text-slate-400 leading-relaxed">
            Are you sure you want to delete <strong className="text-slate-700 dark:text-slate-200">{deleting.name}</strong>? This will permanently remove the project and all its data.
          </p>
        )}
      </Dialog>
      </div>
      <Footer />
      </main>
    </div>
  )
}
