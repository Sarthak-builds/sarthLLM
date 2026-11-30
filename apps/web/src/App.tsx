import { Route, Routes } from 'react-router-dom'
import { AppShell } from '@/components/layout/AppShell'
import HomePage from '@/pages/home/HomePage'
import PipelinePage from '@/pages/architecture/PipelinePage'
import ModelPage from '@/pages/architecture/ModelPage'
import DataPage from '@/pages/data/DataPage'
import TrainingPage from '@/pages/training/TrainingPage'
import EvaluationPage from '@/pages/evaluation/EvaluationPage'
import PlaygroundPage from '@/pages/playground/PlaygroundPage'

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<HomePage />} />
        <Route path="architecture" element={<PipelinePage />} />
        <Route path="architecture/model" element={<ModelPage />} />
        <Route path="data" element={<DataPage />} />
        <Route path="training" element={<TrainingPage />} />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="playground" element={<PlaygroundPage />} />
      </Route>
    </Routes>
  )
}
