import React, { Suspense, lazy, useState, useEffect, useCallback } from "react";
import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import LoginModal from "./components/LoginModal";
import { api, getStoredToken, setStoredToken } from "./services/api";

const Dashboard = lazy(() => import("./pages/Dashboard"));
const DatasetExplorer = lazy(() => import("./pages/DatasetExplorer"));
const ModelComparison = lazy(() => import("./pages/ModelComparison"));
const KMeansAnalysis = lazy(() => import("./pages/KMeansAnalysis"));
const KStarPrediction = lazy(() => import("./pages/KStarPrediction"));
const BatchPrediction = lazy(() => import("./pages/BatchPrediction"));
const WhatIfAnalysis = lazy(() => import("./pages/WhatIfAnalysis"));
const StudentsWorkflow = lazy(() => import("./pages/StudentsWorkflow"));
const AdminMonitoring = lazy(() => import("./pages/AdminMonitoring"));

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [health, setHealth] = useState(null);
  const [summary, setSummary] = useState(null);
  const [clustering, setClustering] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [user, setUser] = useState(null);
  const [loginOpen, setLoginOpen] = useState(false);

  const loadAllData = useCallback(async () => {
    setRefreshing(true);
    try {
      const [healthRes, summaryRes, clusterRes, compRes] = await Promise.all([
        api.getHealth(),
        api.getDatasetSummary(),
        api.getClusteringResults(),
        api.getModelsComparison(),
      ]);

      if (healthRes.status === "healthy" || healthRes.status === "degraded") setHealth(healthRes);
      if (summaryRes.success) setSummary(summaryRes.data);
      if (clusterRes.success) setClustering(clusterRes.data);
      if (compRes.success) setComparison(compRes.data);

      if (getStoredToken()) {
        const meRes = await api.getMe();
        if (meRes.success && meRes.user) {
          setUser(meRes.user);
        } else {
          setStoredToken(null);
          setUser(null);
        }
      }
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([
      api.getHealth(),
      api.getDatasetSummary(),
      api.getClusteringResults(),
      api.getModelsComparison(),
    ]).then(([healthRes, summaryRes, clusterRes, compRes]) => {
      if (!active) return;
      if (healthRes.status === "healthy" || healthRes.status === "degraded") setHealth(healthRes);
      if (summaryRes.success) setSummary(summaryRes.data);
      if (clusterRes.success) setClustering(clusterRes.data);
      if (compRes.success) setComparison(compRes.data);
    });

    if (getStoredToken()) {
      api.getMe().then((meRes) => {
        if (!active) return;
        if (meRes.success && meRes.user) {
          setUser(meRes.user);
        } else {
          setStoredToken(null);
          setUser(null);
        }
      });
    }
    return () => {
      active = false;
    };
  }, []);

  const handleLoginSuccess = (token, userInfo) => {
    setStoredToken(token);
    setUser(userInfo);
  };

  const handleLogout = () => {
    setStoredToken(null);
    setUser(null);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50 font-sans">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} health={health} />

      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <Header
          activeTab={activeTab}
          onRefresh={loadAllData}
          refreshing={refreshing}
          user={user}
          onOpenLogin={() => setLoginOpen(true)}
          onLogout={handleLogout}
        />

        <main className="flex-1 overflow-y-auto p-6 md:p-8">
          <div className="max-w-7xl mx-auto">
            <Suspense
              fallback={
                <div className="bg-white p-10 rounded-xl border border-slate-200 text-center text-xs text-slate-500">
                  Loading module...
                </div>
              }
            >
              {activeTab === "dashboard" && (
                <Dashboard
                  summary={summary}
                  clustering={clustering}
                  comparison={comparison}
                  health={health}
                  setActiveTab={setActiveTab}
                />
              )}

              {activeTab === "dataset" && (
                <DatasetExplorer summary={summary} onDatasetReload={loadAllData} />
              )}

              {activeTab === "comparison" && <ModelComparison />}

              {activeTab === "clustering" && (
                <KMeansAnalysis
                  clustering={clustering}
                  onClusteringUpdate={(newClustering) => setClustering(newClustering)}
                />
              )}

              {activeTab === "prediction" && <KStarPrediction />}

              {activeTab === "batch" && <BatchPrediction />}

              {activeTab === "whatif" && <WhatIfAnalysis />}

              {activeTab === "students" && (
                <StudentsWorkflow user={user} onRequireLogin={() => setLoginOpen(true)} />
              )}

              {activeTab === "admin" && (
                <AdminMonitoring user={user} onRequireLogin={() => setLoginOpen(true)} />
              )}
            </Suspense>
          </div>
        </main>
      </div>

      <LoginModal
        isOpen={loginOpen}
        onClose={() => setLoginOpen(false)}
        onLoginSuccess={handleLoginSuccess}
      />
    </div>
  );
}
