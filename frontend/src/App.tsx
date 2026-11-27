import React, { useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { DashboardPage } from './pages/DashboardPage';
import { DatasetsPage } from './pages/DatasetsPage';
import { TemperaturePage } from './pages/TemperaturePage';
import { OperatingHoursPage } from './pages/OperatingHoursPage';
import { AnomalyPage } from './pages/AnomalyPage';
import { DamagePredictionPage } from './pages/DamagePredictionPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { AnalysisHistoryPage } from './pages/AnalysisHistoryPage';
import { ReportsPage } from './pages/ReportsPage';
import { SettingsPage } from './pages/SettingsPage';

export function App() {
  const [currentTab, setCurrentTab] = useState('dashboard');

  return (
    <div className="flex min-h-screen bg-slate-50 font-sans antialiased text-slate-800">
      {/* Sidebar Navigation */}
      <Sidebar currentTab={currentTab} onSelectTab={setCurrentTab} />

      {/* Main Content Area */}
      <main className="flex-1 p-8 overflow-y-auto max-w-7xl">
        {currentTab === 'dashboard' && <DashboardPage />}
        {currentTab === 'datasets' && <DatasetsPage />}
        {currentTab === 'temperature' && <TemperaturePage />}
        {currentTab === 'operating-hours' && <OperatingHoursPage />}
        {currentTab === 'anomaly' && <AnomalyPage />}
        {currentTab === 'damage-prediction' && <DamagePredictionPage />}
        {currentTab === 'model-performance' && <ModelPerformancePage />}
        {currentTab === 'analysis-history' && <AnalysisHistoryPage />}
        {currentTab === 'reports' && <ReportsPage />}
        {currentTab === 'settings' && <SettingsPage />}
      </main>
    </div>
  );
}

export default App;
