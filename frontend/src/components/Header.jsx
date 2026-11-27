import React from "react";
import { ShieldCheck, RefreshCw, LogIn, LogOut, User } from "lucide-react";

const TITLES = {
  dashboard: "Student Success Intelligence & Early Warning Overview",
  dataset: "Dataset Intelligence, Validation & Data Dictionary",
  comparison: "Model Research Laboratory & Benchmark Diagnostics",
  clustering: "Cohort Analytics (Unsupervised Academic Grouping)",
  prediction: "Multi-Stage Risk Prediction & Explainable AI",
  batch: "Batch Cohort Prediction & Risk Triage",
  whatif: "What-If Scenario Counterfactual Simulator",
  students: "Student Roster & Advisor Intervention Workflows",
  admin: "Model Governance, Thresholds & System Monitoring",
};

const DESCRIPTIONS = {
  dashboard: "Academic trajectory overview, calibrated risk insights, and session prediction activity.",
  dataset: "UCI Repository benchmark (4,424 records, 36 attributes) with isolated exploration uploads.",
  comparison: "Cross-validated benchmarks, ablation studies, probability calibration, and fairness audits.",
  clustering: "K-Means academic cohort segmentation with 2D PCA mapping and stability indices.",
  prediction: "Checkpoint-aware prediction (Admission / Sem 1 / Sem 2) with local XAI attributions.",
  batch: "Validate and score student cohort CSV/XLSX files with per-row error diagnostics.",
  whatif: "Simulate realistic academic and financial variable changes with domain constraint checks.",
  students: "Demonstration cohort roster, advisor risk review, support plans, and HTML reports.",
  admin: "Operational latency telemetry, dataset drift monitoring, and versioned model promotion.",
};

export default function Header({ activeTab, onRefresh, refreshing, user, onOpenLogin, onLogout }) {
  return (
    <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex flex-wrap items-center justify-between gap-3 shadow-sm">
      <div>
        <div className="text-[10px] uppercase font-bold tracking-wider text-slate-500">
          Student Success Intelligence & Early Warning System
        </div>
        <h2 className="text-lg font-bold text-navy-950 mt-0.5 tracking-tight">
          {TITLES[activeTab] || "Academic Analytics"}
        </h2>
        <p className="text-xs text-slate-500 mt-0.5 max-w-2xl">
          {DESCRIPTIONS[activeTab] || ""}
        </p>
      </div>

      <div className="flex items-center space-x-2.5">
        <button
          onClick={onRefresh}
          disabled={refreshing}
          className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors shadow-sm disabled:opacity-50"
          title="Refresh dataset and model status"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? "animate-spin text-navy-600" : ""}`} />
          <span>Refresh</span>
        </button>

        {user ? (
          <div className="flex items-center space-x-2">
            <div className="flex items-center space-x-1.5 px-3 py-1.5 bg-emerald-50 border border-emerald-200 rounded-lg text-xs font-semibold text-emerald-900">
              <User className="w-3.5 h-3.5 text-emerald-700" />
              <span>{user.username}</span>
              <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-emerald-200/70 text-emerald-950">
                {user.role}
              </span>
            </div>
            <button
              onClick={onLogout}
              className="inline-flex items-center space-x-1 px-2.5 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-100"
              title="Sign Out"
            >
              <LogOut className="w-3.5 h-3.5" />
            </button>
          </div>
        ) : (
          <button
            onClick={onOpenLogin}
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold shadow-sm transition-colors"
          >
            <LogIn className="w-3.5 h-3.5" />
            <span>Advisor Sign In</span>
          </button>
        )}

        <div className="hidden md:flex items-center space-x-1.5 px-3 py-1.5 bg-navy-50 border border-navy-100 rounded-lg text-xs font-medium text-navy-800">
          <ShieldCheck className="w-4 h-4 text-navy-600" />
          <span>Decision Support Only</span>
        </div>
      </div>
    </header>
  );
}
