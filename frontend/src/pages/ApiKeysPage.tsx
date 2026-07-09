import { useState, useEffect } from 'react'
import { useParams } from 'react-router-dom'
import { api } from '../api'
import Dialog from '../components/Dialog'

export default function ApiKeysPage() {
  const { projectId } = useParams()
  const [keys, setKeys] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [showCreate, setShowCreate] = useState(false)
  const [keyName, setKeyName] = useState('')
  const [createdKey, setCreatedKey] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)

  const loadKeys = async () => {
    if (!projectId) return
    setLoading(true)
    const data = await api.listApiKeys(projectId)
    setKeys(data as any[])
    setLoading(false)
  }

  useEffect(() => { loadKeys() }, [projectId])

  const handleCreate = async () => {
    if (!projectId || !keyName.trim()) return
    setCreating(true)
    try {
      const res = await api.createApiKey(projectId, keyName.trim())
      setCreatedKey(res.raw_key)
      setKeyName('')
      await loadKeys()
    } catch {
      alert('Failed to create API key')
    }
    setCreating(false)
  }

  const handleDelete = async (keyId: string) => {
    if (!confirm('Delete this API key? This action cannot be undone.')) return
    try {
      await api.deleteApiKey(keyId)
      await loadKeys()
    } catch {
      alert('Failed to delete API key')
    }
  }

  const handleToggle = async (keyId: string) => {
    try {
      await api.toggleApiKey(keyId)
      await loadKeys()
    } catch {
      alert('Failed to toggle API key')
    }
  }

  const apiBase = `${window.location.protocol}//${window.location.hostname}:8000`
  const curlExample = `curl -X POST ${apiBase}/api/predictions/external/champion \\
  -H "X-API-Key: YOUR_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"data": [{"feature1": 1, "feature2": "a"}]}'`

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">API Keys</h1>
        <button onClick={() => { setShowCreate(true); setCreatedKey(null) }} className="text-sm font-medium bg-gradient-to-r from-brand-600 to-cyan-600 hover:from-brand-700 hover:to-cyan-700 text-white px-4 py-2 rounded-lg transition-all shadow-sm">
          Create Key
        </button>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-5 mb-6">
        <div className="flex items-center gap-2.5 mb-2">
          <div className="w-8 h-8 rounded-lg bg-brand-50 dark:bg-brand-900/30 flex items-center justify-center flex-shrink-0">
            <svg className="w-4 h-4 text-brand-600 dark:text-brand-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 18.75h-9m9 0a3 3 0 013 3h-15a3 3 0 013-3m9 0v-3.375c0-.621-.503-1.125-1.125-1.125h-.871M7.5 18.75v-3.375c0-.621.504-1.125 1.125-1.125h.872m5.007 0H9.497m5.007 0a7.454 7.454 0 01-.982-3.172M9.497 14.25a7.454 7.454 0 00.981-3.172M5.25 4.236c-.982.143-1.954.317-2.916.52A6.003 6.003 0 007.73 9.728M5.25 4.236V4.5c0 2.108.966 3.99 2.48 5.228M5.25 4.236V2.721C7.456 2.41 9.71 2.25 12 2.25c2.291 0 4.545.16 6.75.47v1.516M18.75 4.236c.982.143 1.954.317 2.916.52A6.003 6.003 0 0016.27 9.728M18.75 4.236V4.5c0 2.108-.966 3.99-2.48 5.228m0 0a6.023 6.023 0 01-2.77.896m0 0a6 6 0 01-3-.001" />
            </svg>
          </div>
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Stable Champion Endpoint</h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">Always scores whichever model is currently champion — no model ID to track or update when you promote a new one.</p>
          </div>
        </div>
        <div className="relative mt-3">
          <pre className="bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-lg p-3 text-xs font-mono text-slate-700 dark:text-slate-300 overflow-x-auto whitespace-pre">{curlExample}</pre>
          <button
            onClick={() => navigator.clipboard.writeText(curlExample)}
            title="Copy"
            className="absolute top-2 right-2 p-1.5 rounded-md text-slate-400 hover:text-slate-600 dark:hover:text-slate-300 hover:bg-white dark:hover:bg-slate-800 transition-colors"
          >
            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 17.25v3.375c0 .621-.504 1.125-1.125 1.125h-9.75a1.125 1.125 0 01-1.125-1.125V7.875c0-.621.504-1.125 1.125-1.125H6.75a9.06 9.06 0 011.5.124m7.5 10.376h3.375c.621 0 1.125-.504 1.125-1.125V11.25c0-4.46-3.243-8.161-7.5-8.876a9.06 9.06 0 00-1.5-.124H9.375c-.621 0-1.125.504-1.125 1.125v3.5m7.5 10.375H9.375a1.125 1.125 0 01-1.125-1.125v-9.25m12 6.625v-1.875a3.375 3.375 0 00-3.375-3.375h-1.5a1.125 1.125 0 01-1.125-1.125v-1.5a3.375 3.375 0 00-3.375-3.375H9.75" />
            </svg>
          </button>
        </div>
        <p className="text-xs text-slate-400 dark:text-slate-500 mt-2">
          No champion selected yet? It falls back to the best-ranked model on the <span className="font-medium text-slate-500 dark:text-slate-400">Leaderboard</span>.
        </p>
      </div>

      {loading ? (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-8 animate-pulse">
          <div className="h-4 w-48 bg-slate-200 dark:bg-slate-700 rounded mb-4" />
          <div className="h-4 w-64 bg-slate-200 dark:bg-slate-700 rounded" />
        </div>
      ) : keys.length === 0 ? (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 p-8 text-center">
          <p className="text-slate-500 dark:text-slate-400">No API keys created yet.</p>
          <p className="text-slate-400 dark:text-slate-500 text-sm mt-1">Create a key to use the prediction API programmatically.</p>
        </div>
      ) : (
        <div className="bg-white dark:bg-slate-800 rounded-xl shadow-sm border border-slate-200 dark:border-slate-700 overflow-hidden">
          <table className="min-w-full text-sm">
            <thead>
              <tr className="bg-slate-50 dark:bg-slate-700">
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase">Name</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase">Key Prefix</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase">Status</th>
                <th className="px-6 py-3 text-left text-xs font-medium text-slate-500 dark:text-slate-300 uppercase">Created</th>
                <th className="px-6 py-3 text-right text-xs font-medium text-slate-500 dark:text-slate-300 uppercase">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-700">
              {keys.map((key: any) => (
                <tr key={key.id} className="hover:bg-slate-50 dark:hover:bg-slate-700/50">
                  <td className="px-6 py-4 font-medium text-slate-900 dark:text-slate-100">{key.name}</td>
                  <td className="px-6 py-4 text-slate-500 dark:text-slate-400 font-mono text-xs">{key.key_prefix}...</td>
                  <td className="px-6 py-4">
                    <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full ${
                      key.active ? 'bg-green-50 dark:bg-green-900/30 text-green-700 dark:text-green-300 border border-green-200 dark:border-green-800' : 'bg-slate-100 dark:bg-slate-600 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-500'
                    }`}>
                      <span className={`w-1.5 h-1.5 rounded-full ${key.active ? 'bg-green-500' : 'bg-slate-400'}`} />
                      {key.active ? 'Active' : 'Inactive'}
                    </span>
                  </td>
                  <td className="px-6 py-4 text-slate-500 dark:text-slate-400 text-xs">{new Date(key.created_at).toLocaleDateString()}</td>
                  <td className="px-6 py-4 text-right">
                    <div className="inline-flex gap-1.5">
                      <button onClick={() => handleToggle(key.id)} className="text-xs font-medium px-2.5 py-1.5 rounded-lg bg-white dark:bg-slate-700 border border-slate-200 dark:border-slate-600 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-600 transition-all">
                        {key.active ? 'Deactivate' : 'Activate'}
                      </button>
                      <button onClick={() => handleDelete(key.id)} className="text-xs font-medium px-2.5 py-1.5 rounded-lg bg-red-50 dark:bg-red-900/30 text-red-700 dark:text-red-300 border border-red-200 dark:border-red-800 hover:bg-red-100 dark:hover:bg-red-800/50 transition-all">
                        Delete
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
        open={showCreate}
        onClose={() => { setShowCreate(false); setCreatedKey(null) }}
        title={createdKey ? undefined : 'Create API Key'}
        size="sm"
        footer={createdKey ? undefined : <>
          <button onClick={() => setShowCreate(false)} className="px-4 py-2 text-sm font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-700 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-600 transition-colors">Cancel</button>
          <button onClick={handleCreate} disabled={creating || !keyName.trim()} className="px-4 py-2 text-sm font-medium text-white bg-gradient-to-r from-brand-600 to-cyan-600 rounded-lg hover:from-brand-700 hover:to-cyan-700 disabled:opacity-40 transition-all">
            {creating ? 'Creating...' : 'Create'}
          </button>
        </>}
      >
        {createdKey ? (
          <>
            <div className="w-14 h-14 rounded-full bg-green-100 dark:bg-green-900/30 flex items-center justify-center mx-auto mb-4">
              <svg className="w-7 h-7 text-green-600 dark:text-green-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
            </div>
            <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100 text-center mb-2">API Key Created</h3>
            <p className="text-sm text-slate-500 dark:text-slate-400 text-center mb-4">Copy this key now. You will not be able to see it again.</p>
            <div className="bg-slate-50 dark:bg-slate-700 rounded-lg p-3 mb-4">
              <code className="text-xs text-slate-800 dark:text-slate-200 break-all font-mono">{createdKey}</code>
            </div>
            <button onClick={() => { navigator.clipboard.writeText(createdKey); alert('Copied!') }} className="w-full text-sm font-medium bg-gradient-to-r from-brand-600 to-cyan-600 text-white px-4 py-2 rounded-lg hover:from-brand-700 hover:to-cyan-700 transition-all mb-2">
              Copy to Clipboard
            </button>
            <button onClick={() => { setShowCreate(false); setCreatedKey(null) }} className="w-full text-sm font-medium text-slate-700 dark:text-slate-300 bg-slate-100 dark:bg-slate-700 px-4 py-2 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-600 transition-all">
              Done
            </button>
          </>
        ) : (
          <div>
            <label className="block text-sm font-medium text-slate-700 dark:text-slate-300 mb-1">Key Name</label>
            <input value={keyName} onChange={e => setKeyName(e.target.value)} placeholder="e.g., Production Key" className="w-full border border-slate-300 dark:border-slate-600 dark:bg-slate-700 dark:text-slate-100 rounded-lg px-3 py-2 text-sm focus:ring-2 focus:ring-brand-500/30 focus:border-brand-500" autoFocus />
          </div>
        )}
      </Dialog>
    </div>
  )
}
