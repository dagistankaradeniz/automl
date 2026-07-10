// Relative base: the Vite dev server proxies /api -> backend (see vite.config.ts,
// which reads VITE_API_URL server-side), and in production the app is served
// same-origin behind a reverse proxy. Keeping this relative avoids leaking the
// internal backend hostname to the browser.
const API = '/api';

async function handleResponse(res: Response) {
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || res.statusText);
  }
  const ct = res.headers.get('content-type') || '';
  if (ct.includes('application/json')) return res.json();
  return res;
}

function get(url: string) { return fetch(url).then(handleResponse); }
function post(url: string, body?: any) {
  return fetch(url, { method: 'POST', headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined }).then(handleResponse);
}
function put(url: string, body: any) {
  return fetch(url, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(handleResponse);
}
function del(url: string) {
  return fetch(url, { method: 'DELETE' }).then(handleResponse);
}

export const projects = {
  list: () => get(`${API}/projects`),
  get: (id: string) => get(`${API}/projects/${id}`),
  create: (body: { name: string; description?: string; automl_library: string }) => post(`${API}/projects`, body),
  update: (id: string, body: any) => put(`${API}/projects/${id}`, body),
  deleteOne: (id: string) => del(`${API}/projects/${id}`),
  automlLibraries: () => get(`${API}/projects/automl-libraries`),
}

export const datasets = {
  list: (projectId: string) => get(`${API}/datasets?project_id=${projectId}`),
  get: (id: string) => get(`${API}/datasets/${id}`),
  deleteOne: (id: string) => del(`${API}/datasets/${id}`),
  upload: (projectId: string, file: File, onProgress?: (pct: number) => void) => {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const fd = new FormData();
      fd.append('project_id', projectId);
      fd.append('file', file);
      xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(Math.round((e.loaded / e.total) * 100)); };
      xhr.onload = () => { resolve(JSON.parse(xhr.responseText)); };
      xhr.onerror = () => reject(new Error('Upload failed'));
      xhr.open('POST', `${API}/datasets/upload`);
      xhr.send(fd);
    });
  },
  preview: (id: string) => get(`${API}/datasets/${id}/preview`),
}

export const eda = {
  run: (datasetId: string) => post(`${API}/eda/run/${datasetId}`),
  get: (datasetId: string) => get(`${API}/eda/results/${datasetId}`),
  updatePreprocessing: (body: any) => post(`${API}/eda/preprocessing`, body),
  saveExcludedFeatures: (datasetId: string, excludedFeatures: string[]) =>
    post(`${API}/eda/excluded-features`, { dataset_id: datasetId, excluded_features: excludedFeatures }),
}

export const training = {
  start: (body: any) => post(`${API}/training/start`, body),
  leaderboard: (projectId: string) => get(`${API}/training/leaderboard/${projectId}`),
  listJobs: (datasetId: string) => get(`${API}/training/jobs/${datasetId}`),
  getPreprocessing: (datasetId: string) => get(`${API}/training/preprocessing/${datasetId}`),
  selectChampion: (body: any) => post(`${API}/training/champion`, body),
  getFeatureImportance: (projectId: string, modelId: string) => get(`${API}/training/leaderboard/${projectId}/feature-importance/${modelId}`),
  getModelVisualizations: (projectId: string, modelId: string) => get(`${API}/training/leaderboard/${projectId}/visualizations/${modelId}`),
  getShapValues: (projectId: string, modelId: string) => get(`${API}/training/leaderboard/${projectId}/shap/${modelId}`),
  getCohortAnalysis: (projectId: string, modelId: string) => get(`${API}/training/leaderboard/${projectId}/cohort-analysis/${modelId}`),
  compare: (body: { challenger_model_id: string; source_dataset_id: string; target_column?: string }) => post(`${API}/training/compare`, body),
  updateModel: (modelId: string, body: any) => put(`${API}/training/models/${modelId}`, body),
  downloadModel: (modelId: string) => fetch(`${API}/training/models/${modelId}/download`).then(handleResponse),
  exportDockerfile: (modelId: string) => fetch(`${API}/training/models/${modelId}/export/dockerfile`).then(handleResponse),
  exportOnnx: (modelId: string) => fetch(`${API}/training/models/${modelId}/export/onnx`).then(handleResponse),
}

export const timeseries = {
  start: (body: any) => post(`${API}/timeseries/start`, body),
  getForecast: (modelId: string) => get(`${API}/timeseries/forecast/${modelId}`),
}

export const predictions = {
  list: (projectId: string) => get(`${API}/predictions/history/${projectId}`),
  listByModel: (modelId: string) => get(`${API}/predictions?model_id=${modelId}`),
  run: (sourceId: string, config: any) => post(`${API}/predictions/predict`, { source_dataset_id: sourceId, ...config }),
  // Batch scoring: create an async job, then poll status and download the CSV.
  runBatch: (sourceId: string, config: any) => post(`${API}/predictions/batch`, { source_dataset_id: sourceId, ...config }),
  batchList: (projectId: string) => get(`${API}/predictions/batch/list/${projectId}`),
  batchStatus: (jobId: string) => get(`${API}/predictions/batch/status/${jobId}`),
  batchDownload: (jobId: string) => fetch(`${API}/predictions/batch/download/${jobId}`).then(async r => r.blob()),
  runWithShap: (body: any) => post(`${API}/predictions/predict`, body),
  getResults: (sourceId: string) => get(`${API}/predictions/detail/${sourceId}`),
  download: async (sourceId: string) => {
    const res = await fetch(`${API}/predictions/download/${sourceId}`);
    return res.blob();
  },
  vote: (body: any) => post(`${API}/predictions/vote`, body),
  deleteOne: (id: string) => del(`${API}/predictions/${id}`),
}

export const drift = {
  run: (modelId: string, opts: { file?: File; productionDatasetId?: string }) => {
    const fd = new FormData();
    fd.append('model_id', modelId);
    if (opts.file) fd.append('file', opts.file);
    if (opts.productionDatasetId) fd.append('production_dataset_id', opts.productionDatasetId);
    return fetch(`${API}/drift/run`, { method: 'POST', body: fd }).then(handleResponse);
  },
  history: (projectId: string) => get(`${API}/drift/history/${projectId}`),
  detail: (reportId: string) => get(`${API}/drift/detail/${reportId}`),
}

export const api = {
  listApiKeys: (projectId: string) => get(`${API}/api-keys/${projectId}`),
  createApiKey: (projectId: string, name: string) => post(`${API}/api-keys/${projectId}`, { name }),
  deleteApiKey: (keyId: string) => del(`${API}/api-keys/${keyId}`),
  toggleApiKey: (keyId: string) => post(`${API}/api-keys/${keyId}/toggle`),
  listSchedules: (projectId: string) => get(`${API}/schedules/${projectId}`),
  createSchedule: (projectId: string, body: any) => post(`${API}/schedules/${projectId}`, body),
  updateSchedule: (scheduleId: string, body: any) => put(`${API}/schedules/${scheduleId}`, body),
  deleteSchedule: (scheduleId: string) => del(`${API}/schedules/${scheduleId}`),
  toggleSchedule: (scheduleId: string) => post(`${API}/schedules/${scheduleId}/toggle`),
  downloadModel: (modelId: string) => fetch(`${API}/training/models/${modelId}/download`).then(handleResponse),
  updateModel: (modelId: string, body: any) => put(`${API}/training/models/${modelId}`, body),
}
