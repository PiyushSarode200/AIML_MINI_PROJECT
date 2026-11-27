import React, { useState, useEffect } from "react";
import { SlidersHorizontal, Play, ArrowRight, AlertCircle, RotateCcw } from "lucide-react";
import { api } from "../services/api";

export default function WhatIfAnalysis() {
  const [samples, setSamples] = useState([]);
  const [checkpoint, setCheckpoint] = useState("semester_2");
  const [model, setModel] = useState("auto");
  const [baseline, setBaseline] = useState({
    "Admission grade": 122.0,
    "Age at enrollment": 22,
    "Tuition fees up to date": 0,
    "Debtor": 1,
    "Scholarship holder": 0,
    "Curricular units 1st sem (enrolled)": 6,
    "Curricular units 1st sem (approved)": 2,
    "Curricular units 1st sem (grade)": 10.5,
    "Curricular units 2nd sem (enrolled)": 6,
    "Curricular units 2nd sem (approved)": 1,
    "Curricular units 2nd sem (grade)": 9.5,
  });
  const [modified, setModified] = useState({
    "Tuition fees up to date": 1,
    "Debtor": 0,
    "Curricular units 2nd sem (approved)": 5,
    "Curricular units 2nd sem (grade)": 13.0,
  });
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let active = true;
    api.getSampleStudents(4).then((res) => {
      if (active && res.success && res.samples) setSamples(res.samples);
    });
    return () => {
      active = false;
    };
  }, []);

  const loadSample = (s) => {
    const clean = { ...s };
    delete clean.Target;
    setBaseline(clean);
    setModified({
      "Tuition fees up to date": 1,
      "Debtor": 0,
      "Curricular units 2nd sem (approved)": Math.min(Number(clean["Curricular units 2nd sem (enrolled)"] || 6), 5),
      "Curricular units 2nd sem (grade)": 13.5,
    });
    setResult(null);
    setError(null);
  };

  const handleSimulate = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    const res = await api.runWhatIf(baseline, modified, checkpoint, model);
    setLoading(false);
    if (res.success) {
      setResult(res);
    } else {
      setError(res.validation_errors?.join(" ") || res.error || "What-If simulation failed validation.");
    }
  };

  const updateMod = (field, val) => {
    setModified((prev) => ({ ...prev, [field]: Number(val) }));
  };

  return (
    <div className="space-y-6">
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h3 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <SlidersHorizontal className="w-5 h-5 text-navy-700" /> Counterfactual What-If Scenario Simulator
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Compare a student's baseline profile against realistic academic or financial support scenarios with domain validation.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs text-slate-500 font-semibold">Load Cohort Case:</span>
            {samples.map((s, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => loadSample(s)}
                className="px-2.5 py-1 rounded bg-slate-100 hover:bg-navy-100 text-[11px] font-semibold text-navy-900 border border-slate-200"
              >
                #{idx + 1} ({s.Target})
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleSimulate} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Checkpoint</label>
              <select
                value={checkpoint}
                onChange={(e) => setCheckpoint(e.target.value)}
                className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
              >
                <option value="admission">Stage A: Admission</option>
                <option value="semester_1">Stage B: End of 1st Semester</option>
                <option value="semester_2">Stage C: End of 2nd Semester</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Prediction Model</label>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
              >
                <option value="auto">Registry Active Model</option>
                <option value="hist_gradient_boosting">HistGradientBoosting</option>
                <option value="random_forest">Random Forest</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 p-4 bg-slate-50 rounded-xl border border-slate-200">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Tuition Up to Date (Base: {baseline["Tuition fees up to date"] ?? 1})
              </label>
              <select
                value={modified["Tuition fees up to date"] ?? baseline["Tuition fees up to date"] ?? 1}
                onChange={(e) => updateMod("Tuition fees up to date", e.target.value)}
                className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
              >
                <option value={1}>1 (Up to Date)</option>
                <option value={0}>0 (Overdue)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Institutional Debtor (Base: {baseline["Debtor"] ?? 0})
              </label>
              <select
                value={modified["Debtor"] ?? baseline["Debtor"] ?? 0}
                onChange={(e) => updateMod("Debtor", e.target.value)}
                className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
              >
                <option value={0}>0 (No Debt)</option>
                <option value={1}>1 (Active Debtor)</option>
              </select>
            </div>

            {checkpoint !== "admission" && (
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  1st Sem Approved (Enrolled: {baseline["Curricular units 1st sem (enrolled)"] ?? 6})
                </label>
                <input
                  type="number"
                  min={0}
                  max={35}
                  value={modified["Curricular units 1st sem (approved)"] ?? baseline["Curricular units 1st sem (approved)"] ?? 0}
                  onChange={(e) => updateMod("Curricular units 1st sem (approved)", e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
                />
              </div>
            )}

            {checkpoint === "semester_2" && (
              <>
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1">
                    2nd Sem Approved (Enrolled: {baseline["Curricular units 2nd sem (enrolled)"] ?? 6})
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={35}
                    value={modified["Curricular units 2nd sem (approved)"] ?? baseline["Curricular units 2nd sem (approved)"] ?? 0}
                    onChange={(e) => updateMod("Curricular units 2nd sem (approved)", e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1">
                    2nd Sem Grade (0-20)
                  </label>
                  <input
                    type="number"
                    step="0.5"
                    min={0}
                    max={20}
                    value={modified["Curricular units 2nd sem (grade)"] ?? baseline["Curricular units 2nd sem (grade)"] ?? 0}
                    onChange={(e) => updateMod("Curricular units 2nd sem (grade)", e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
                  />
                </div>
              </>
            )}
          </div>

          {error && (
            <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setModified({})}
              className="px-3 py-2 bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold rounded-lg inline-flex items-center gap-1"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset Modifications
            </button>
            <button
              type="submit"
              disabled={loading}
              className="px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg inline-flex items-center gap-1.5 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              <span>{loading ? "Simulating..." : "Run Counterfactual Simulation"}</span>
            </button>
          </div>
        </form>
      </div>

      {result && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-center">
            <div className="p-4 rounded-xl border border-slate-200 bg-slate-50">
              <div className="text-[11px] font-bold uppercase text-slate-500">Baseline Profile</div>
              <div className="text-2xl font-black text-navy-950 mt-1">{result.baseline.predicted_class}</div>
              <div className="text-xs text-slate-700 mt-1">
                Dropout Risk: <strong>{result.baseline.dropout_probability}%</strong> ({result.baseline.risk_level})
              </div>
            </div>

            <div className="text-center space-y-1">
              <ArrowRight className="w-6 h-6 text-navy-600 mx-auto" />
              <div
                className={`inline-block px-3 py-1 rounded-full text-xs font-bold ${
                  result.dropout_probability_delta < 0
                    ? "bg-emerald-100 text-emerald-800"
                    : result.dropout_probability_delta > 0
                    ? "bg-rose-100 text-rose-800"
                    : "bg-slate-100 text-slate-700"
                }`}
              >
                {result.dropout_probability_delta > 0 ? "+" : ""}
                {result.dropout_probability_delta}% Dropout Risk Shift
              </div>
            </div>

            <div className="p-4 rounded-xl border border-blue-200 bg-blue-50/40">
              <div className="text-[11px] font-bold uppercase text-blue-700">Modified Scenario</div>
              <div className="text-2xl font-black text-navy-950 mt-1">{result.scenario.predicted_class}</div>
              <div className="text-xs text-slate-700 mt-1">
                Dropout Risk: <strong>{result.scenario.dropout_probability}%</strong> ({result.scenario.risk_level})
              </div>
            </div>
          </div>

          <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900">
            <strong>Methodological Caution:</strong> {result.causal_caution}
          </div>
        </div>
      )}
    </div>
  );
}
