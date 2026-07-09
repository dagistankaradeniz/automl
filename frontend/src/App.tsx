import { Routes, Route } from 'react-router-dom'
import ProjectsPage from './pages/ProjectsPage'
import ProjectDashboardPage from './pages/ProjectDashboardPage'
import DatasetPage from './pages/DatasetPage'
import EDAPage from './pages/EDAPage'
import TrainingPage from './pages/TrainingPage'
import LeaderboardPage from './pages/LeaderboardPage'
import PredictionsPage from './pages/PredictionsPage'
import DriftPage from './pages/DriftPage'
import ApiKeysPage from './pages/ApiKeysPage'
import SchedulesPage from './pages/SchedulesPage'
import ProjectLayout from './components/ProjectLayout'

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<ProjectsPage />} />
      <Route path="/projects/:projectId" element={<ProjectLayout />}>
        <Route index element={<ProjectDashboardPage />} />
        <Route path="datasets/:datasetId" element={<DatasetPage />} />
        <Route path="datasets/:datasetId/eda" element={<EDAPage />} />
        <Route path="datasets/:datasetId/training" element={<TrainingPage />} />
        <Route path="leaderboard" element={<LeaderboardPage />} />
        <Route path="predictions" element={<PredictionsPage />} />
        <Route path="drift" element={<DriftPage />} />
        <Route path="api-keys" element={<ApiKeysPage />} />
        <Route path="schedules" element={<SchedulesPage />} />
      </Route>
    </Routes>
  )
}
